# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for Ascend NPU by the mojo_opset contributors.
"""Fused post-wkv Engram gate for A5: RMS/dot gate plus residual injection.

Ported from vLLM-ascend ``vllm_ascend/ops/triton/engram_gate.py`` (native
A5 checkpoints) and ``engram_gate_a3.py`` (QuaRot-rotated checkpoints), with
three optimizations over the port:

* **In-kernel block32 inverse rotation** (replaces vLLM's separate
  cast + aclnn MatMul): the (HC, BD) hidden tile reshapes to the flat
  block view (M, 32) and one ``tl.dot`` per chunk applies the block-
  diagonal ``R^T`` on the otherwise-idle cube pipe. Verified exactly equal
  to the torch FP32 reference rotation. Only the QuaRot-standard 32x32
  block takes this path; other block sizes keep vLLM's wrapper MatMul
  (16x16 miscompiles and 64x64 overflows the MIX Unified Buffer on this
  build) and load the precomputed FP32 ``original`` instead.
* **Token-grouped tasks with value reuse**: one task owns all ``hc_mult``
  branches of a token, so phase two loads the value row once and
  broadcasts it (vLLM re-read it per branch).
* **Per-chunk packed reductions**: statistics reduce into (hc_mult,)
  accumulators each chunk, eliminating vLLM's persistent (BLOCK,) wide
  accumulator tiles and end-of-task tree reductions.

The gate math keeps the unfused FP32 operation order (the residual FMA is
not contracted).
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_triton_utils import libentry

# Per-chunk element budget (hc_mult * BD), calibrated on 950PR. The v3
# tile structure ((hc, BD) 2D streams + the rotation dot's MIX workspace)
# fits 4096 elements for 2-byte inputs and 2048 for 4-byte; 8192 aborts
# compilation with "ub overflow" both on the AIV and the MIX (dot) path.
_ENGRAM_GATE_BLOCK = {2: 4096, 4: 2048}

# The QuaRot-standard rotation block that takes the in-kernel dot path.
_ENGRAM_GATE_DOT_BLOCK = 32

# Token-count floor for the in-kernel rotation. Measured on 950PR: the fused
# dot kernel wins cold (fewer GM hops) and at prefill sizes, but in the
# mid band (192-432 tokens, L2-warm inputs right after the wkv GEMM) the
# wrapper's aclnn MatMul stays faster, and decode batches gain nothing.
# Below the floor the operator keeps vLLM's cast + MatMul behavior.
_ENGRAM_GATE_FUSE_ROTATION_MIN_TOKENS = 512


def _inverse_rotation(hidden: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Restore the checkpoint's original basis for the gate statistics."""
    return (hidden.float().unflatten(-1, (-1, rotation.shape[0])) @ rotation.float().T).flatten(-2)


def _next_pow2(value: int) -> int:
    return 1 << max(0, (value - 1).bit_length())


@libentry()
@triton.jit
def _engram_gate_kernel(
    hidden_ptr,
    gate_src_ptr,
    kv_ptr,
    q_ptr,
    k_ptr,
    mask_ptr,
    rot_ptr,
    out_ptr,
    rot_stride_r,
    rot_stride_c,
    hidden_stride_t,
    hidden_stride_h,
    gate_src_stride_t,
    gate_src_stride_h,
    kv_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_h,
    k_stride_d,
    mask_stride,
    num_tokens,
    EPS: tl.constexpr,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    HC_P2: tl.constexpr,
    ROTATE: tl.constexpr,
    RBLK: tl.constexpr,
    BD: tl.constexpr,
    BPB: tl.constexpr,
    M: tl.constexpr,
):
    """out[t, m, d] = hidden[t, m, d] + gate[t, m] * value[t, d].

    One task owns one token's full ``hc_mult`` row group. Phase one walks
    (HC, BD) chunks; the gate input is the hidden row itself (rotated
    in-kernel through the flat (M, 32) block view when ROTATE) or the
    precomputed inverse-rotated original. Statistics reduce per chunk into
    (HC,) accumulators. Phase two re-reads the residual rows and injects
    the value row, loaded once per token and broadcast over the branches.
    """
    # original = h_flat @ R^T (torch: unflatten(-1, block) @ rotation.T).
    # r_tile holds the logical R for any storage order (loaded through
    # the tensor's strides); the transpose is explicit at the dot.
    if ROTATE:
        ri = tl.arange(0, RBLK)
        rj = tl.arange(0, RBLK)
        r_tile = tl.load(rot_ptr + ri[:, None] * rot_stride_r + rj[None, :] * rot_stride_c).to(tl.float32)

    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    tasks_per_core = (num_tokens + grid_size - 1) // grid_size
    task_start = pid * tasks_per_core
    task_end = tl.minimum(task_start + tasks_per_core, num_tokens)

    rows = tl.arange(0, HC_P2)
    row_ok = rows < HC
    cols = tl.arange(0, BD)

    for task_id in range(task_start, task_end):
        token = task_id.to(tl.int64)

        # Phase one: RMS statistics and the qk dot product in FP32.
        acc_h = tl.zeros((HC_P2,), tl.float32)
        acc_k = tl.zeros((HC_P2,), tl.float32)
        acc_p = tl.zeros((HC_P2,), tl.float32)
        for offset in range(0, DIM, BD):
            col = offset + cols
            col_ok = col < DIM
            tile_ok = row_ok[:, None] & col_ok[None, :]
            h = tl.load(
                gate_src_ptr + token * gate_src_stride_t + rows[:, None] * gate_src_stride_h + col[None, :],
                tile_ok,
                0,
            ).to(tl.float32)
            if ROTATE:
                # Flat block view (same linear order), dot, view back.
                h = tl.reshape(tl.dot(tl.reshape(h, (M, RBLK)), tl.trans(r_tile)), (HC_P2, BD))
            key = tl.load(
                kv_ptr + token * kv_stride_t + rows[:, None] * DIM + col[None, :],
                tile_ok,
                0,
            ).to(tl.float32)
            qw = tl.load(
                q_ptr + rows[:, None] * q_stride_h + col[None, :] * q_stride_d,
                tile_ok,
                0,
            ).to(tl.float32)
            kw = tl.load(
                k_ptr + rows[:, None] * k_stride_h + col[None, :] * k_stride_d,
                tile_ok,
                0,
            ).to(tl.float32)
            # Match the unfused FP32 operation order; do not contract the residual FMA.
            acc_h += tl.sum(h * h, 1)
            acc_k += tl.sum(key * key, 1)
            acc_p += tl.sum((h * (qw * kw)) * key, 1)

        rstd = tl.rsqrt(acc_h / DIM + EPS)
        rstd *= tl.rsqrt(acc_k / DIM + EPS)
        dot = acc_p * rstd * (DIM**-0.5)
        magnitude = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
        negative = (dot.to(tl.int32, bitcast=True) & -2147483648) != 0
        gate = tl.sigmoid(tl.where(negative, -magnitude, magnitude))
        gate = tl.where(tl.load(mask_ptr + token * mask_stride) != 0, gate, 0.0)

        # Phase two: inject the gated value; the value row loads once.
        for offset in range(0, DIM, BD):
            col = offset + cols
            col_ok = col < DIM
            value = tl.load(kv_ptr + token * kv_stride_t + HC * DIM + col, col_ok, 0).to(tl.float32)
            residual = tl.load(
                hidden_ptr + token * hidden_stride_t + rows[:, None] * hidden_stride_h + col[None, :],
                row_ok[:, None] & col_ok[None, :],
                0,
            ).to(tl.float32)
            tl.store(
                out_ptr + token * HC * DIM + rows[:, None] * DIM + col[None, :],
                residual + gate[:, None] * value[None, :],
                row_ok[:, None] & col_ok[None, :],
            )


def fused_engram_gate_impl(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor,
    eps: float,
    rotation: Optional[torch.Tensor],
) -> torch.Tensor:
    num_tokens, hc_mult, hidden_size = hidden.shape
    # The kernel indexes hidden/key/value channels with unit stride; q/k
    # carry full strides. Strided token rows stay supported, as in vLLM.
    if hidden.stride(-1) != 1 or kv.stride(-1) != 1:
        raise ValueError("fused_engram_gate requires unit-stride hidden and kv channels")

    hc_p2 = _next_pow2(hc_mult)
    rotate_in_kernel = (
        rotation is not None
        and rotation.shape[0] == _ENGRAM_GATE_DOT_BLOCK
        and num_tokens >= _ENGRAM_GATE_FUSE_ROTATION_MIN_TOKENS
    )
    if rotation is None or rotate_in_kernel:
        gate_src = hidden
    else:
        # Non-32 rotation blocks keep vLLM's wrapper MatMul path.
        gate_src = _inverse_rotation(hidden, rotation)

    out = torch.empty(num_tokens, hc_mult, hidden_size, dtype=hidden.dtype, device=hidden.device)
    if num_tokens == 0:
        return out

    block = min(_ENGRAM_GATE_BLOCK[hidden.element_size()], _next_pow2(hidden_size))
    chunk = max(32, min(block // hc_p2, _next_pow2(hidden_size)))
    if rotate_in_kernel:
        # tl.dot needs M = HC_P2 * BPB >= 16.
        chunk = max(chunk, 32 * _next_pow2(max(1, -(-16 // hc_p2))))

    grid = (min(get_num_cores("vector"), num_tokens),)
    # r_tile reads the logical R through the tensor's strides (any layout view).
    rot_stride_r, rot_stride_c = rotation.stride() if rotation is not None else (0, 0)
    _engram_gate_kernel[grid](
        hidden,
        gate_src,
        kv,
        q_weight,
        k_weight,
        token_mask,
        rotation if rotation is not None else hidden,
        out,
        rot_stride_r,
        rot_stride_c,
        hidden.stride(0),
        hidden.stride(1),
        gate_src.stride(0),
        gate_src.stride(1),
        kv.stride(0),
        q_weight.stride(0),
        q_weight.stride(1),
        k_weight.stride(0),
        k_weight.stride(1),
        token_mask.stride(0),
        num_tokens,
        EPS=eps,
        DIM=hidden_size,
        HC=hc_mult,
        HC_P2=hc_p2,
        ROTATE=rotate_in_kernel,
        RBLK=_ENGRAM_GATE_DOT_BLOCK,
        BD=chunk,
        BPB=chunk // 32,
        M=hc_p2 * (chunk // 32),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("mojo_npu_triton_a5::fused_engram_gate_fwd", mutates_args=())
def fused_engram_gate_fwd(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor,
    eps: float,
    rotation: Optional[torch.Tensor],
) -> torch.Tensor:
    return fused_engram_gate_impl(hidden, kv, q_weight, k_weight, token_mask, eps, rotation)


@fused_engram_gate_fwd.register_fake
def _fused_engram_gate_fwd_fake(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor,
    eps: float,
    rotation: Optional[torch.Tensor],
) -> torch.Tensor:
    del kv, q_weight, k_weight, token_mask, eps, rotation
    return torch.empty(hidden.shape, dtype=hidden.dtype, device=hidden.device)
