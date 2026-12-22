"""QK RMSNorm + half-split RoPE fusion (Ascend Triton).

Port of vLLM-Omni ``_rms_norm_rope_kernel``
(``vllm_omni/diffusion/layers/fused_qk_norm_rope.py``, main@717f8a3, lines 123-182), the
MiniMax-H3 contract: ``head_dim=128``, ``rotary_dim=96``, BF16, ``[tokens, heads, head_dim]``.

Numerical contract
------------------
1. RMSNorm statistics are computed **once per head** and reused by both elements of every
   rotary pair, so ``(d, d + rotary_half)`` share one ``inv_rms``.
2. The normalized value is rounded to **BF16** before the rotation; the rotation runs in
   FP32. Store uses the activation dtype (no second BF16 cast of the rotated values).
3. The scale is applied left to right: ``x * inv_rms * weight``.
4. Dimensions ``>= rotary_dim`` pass through as the BF16-rounded norm value.

Ascend paths
------------
* Default H3 half-split: persist (``grid≈num_vectorcore`` + ``tl.range``) with
  Ascend ``extract_slice`` / ``insert_slice``, looping over head tiles when
  ``num_heads > heads_per_program``.
* Interleaved / non-PoT ``head_dim`` use the general multi-head tile kernel.
* Strided activations are addressed through explicit strides (including dim stride).
"""

import os
from typing import Tuple

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_triton_utils import libentry

__all__ = ["qk_norm_rope_fwd", "qk_norm_rope_infer_fwd"]


@libentry()
@triton.jit
def _qk_norm_rope_tile_kernel(
    x_ptr,
    weight_ptr,
    rope_table_ptr,
    out_ptr,
    num_tokens,
    x_stride_t,
    x_stride_h,
    x_stride_d,
    rope_stride_t,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_half: tl.constexpr,
    d_pad: tl.constexpr,
    eps: tl.constexpr,
    interleaved: tl.constexpr,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
):
    """One ``(HEADS, head_dim)`` tile per token with explicit dim strides."""
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    h0 = pid_h * HEADS

    dims = tl.arange(0, d_pad)
    dim_mask = dims < head_dim
    rotary_dim: tl.constexpr = rotary_half * 2
    rotary_mask = dims < rotary_dim
    if interleaved:
        first_lane = rotary_mask & ((dims & 1) == 0)
        second_lane = rotary_mask & ((dims & 1) == 1)
        pair_dims = tl.where(rotary_mask, dims ^ 1, dims)
    else:
        first_lane = dims < rotary_half
        second_lane = (dims >= rotary_half) & rotary_mask
        pair_dims = tl.where(
            first_lane, dims + rotary_half, tl.where(second_lane, dims - rotary_half, dims)
        )

    weight = tl.load(weight_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32)
    pair_weight = tl.load(weight_ptr + pair_dims, mask=dim_mask, other=0.0).to(tl.float32)

    heads = h0 + tl.arange(0, HEADS)
    head_mask = heads < num_heads

    for i in range(ROWS):
        token = pid_t * ROWS + i
        t_valid = token < num_tokens
        table_off = token.to(tl.int64) * rope_stride_t
        table_mask = dim_mask & t_valid
        if interleaved:
            pair_ci = dims >> 1
            cos = tl.load(
                rope_table_ptr + table_off + pair_ci, mask=table_mask & rotary_mask, other=0.0
            ).to(tl.float32)
            sin = tl.load(
                rope_table_ptr + table_off + rotary_half + pair_ci,
                mask=table_mask & rotary_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            tab = tl.load(
                rope_table_ptr + table_off + dims, mask=table_mask & rotary_mask, other=0.0
            ).to(tl.float32)
            tab_hi = tl.load(
                rope_table_ptr + table_off + rotary_half + dims,
                mask=table_mask & first_lane,
                other=0.0,
            ).to(tl.float32)
            tab_lo = tl.load(
                rope_table_ptr + table_off - rotary_half + dims,
                mask=table_mask & second_lane,
                other=0.0,
            ).to(tl.float32)
            cos = tl.where(first_lane, tab, tab_lo)
            sin = tl.where(first_lane, tab_hi, tab)

        row_in = token.to(tl.int64) * x_stride_t + heads[:, None].to(tl.int64) * x_stride_h
        row_out = token.to(tl.int64) * out_stride_t + heads[:, None].to(tl.int64) * out_stride_h
        mask = head_mask[:, None] & dim_mask[None, :] & t_valid
        col = dims[None, :].to(tl.int64) * x_stride_d
        col_out = dims[None, :].to(tl.int64) * out_stride_d

        x = tl.load(x_ptr + row_in + col, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / head_dim + eps)
        scale = inv_rms[:, None]
        normalized = (x * scale * weight[None, :]).to(tl.bfloat16)

        if interleaved:
            pair_col = pair_dims[None, :].to(tl.int64) * x_stride_d
            pair_raw = tl.load(
                x_ptr + row_in + pair_col,
                mask=mask & rotary_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            shift = rotary_half * x_stride_d
            pair_a = tl.load(
                x_ptr + row_in + shift + col,
                mask=mask & first_lane[None, :],
                other=0.0,
            ).to(tl.float32)
            pair_b = tl.load(
                x_ptr + row_in - shift + col,
                mask=mask & second_lane[None, :],
                other=0.0,
            ).to(tl.float32)
            pair_raw = tl.where(first_lane[None, :], pair_a, pair_b)
        pair_normalized = (pair_raw * scale * pair_weight[None, :]).to(tl.bfloat16)

        normalized_f = normalized.to(tl.float32)
        pair_f = pair_normalized.to(tl.float32)
        first = normalized_f * cos[None, :] - pair_f * sin[None, :]
        second = normalized_f * cos[None, :] + pair_f * sin[None, :]
        output = tl.where(
            rotary_mask[None, :], tl.where(first_lane[None, :], first, second), normalized_f
        )
        tl.store(out_ptr + row_out + col_out, output, mask=mask)


def _pick_tile_tuning(num_tokens: int, num_heads: int, cores: int):
    """One tile spans heads of a token; capped at 64 heads for UB fit."""
    heads = int(os.getenv("MOJO_T1_HEADS", "0")) or min(num_heads, 64)
    heads = min(heads, num_heads)
    grid_h = (num_heads + heads - 1) // heads
    target = max((cores * int(os.getenv("MOJO_T1_WAVES", "16"))) // max(grid_h, 1), 1)
    rows = max(1, min(-(-num_tokens // target), int(os.getenv("MOJO_T1_ROWS", "64")), num_tokens))
    return rows, heads, (num_tokens + rows - 1) // rows, grid_h


def _pick_heads_per_program(num_heads: int) -> int:
    """HPP for persist tile width.

    Cover all heads in one tile when they fit the same UB class as H3 (≤64), so
    the 4096×57 tail case does not pay a second extract/insert round. Above 64,
    keep hpp=56 and loop head tiles.
    """
    if num_heads <= 8:
        return max(1, num_heads)
    if num_heads <= 16:
        return 16
    if num_heads <= 28:
        return 28
    # 56/57 H3: one program per token covers all heads (57 fits same UB class as 56).
    return max(56, num_heads) if num_heads <= 64 else 56


@triton.jit
def _rms_norm_rope_tile_classic(
    x_ptr,
    weight,
    cos,
    sin,
    out_ptr,
    token,
    head_offs,
    dim_offs,
    mask,
    x_stride_t,
    x_stride_h,
    x_stride_d,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    head_dim: tl.constexpr,
    rotary_half: tl.constexpr,
    eps: tl.constexpr,
    heads_per_program: tl.constexpr,
):
    """Half-split RoPE via Ascend extract/insert.

    BF16 round once before rotation; rotation stays FP32; store without a second BF16 cast.
    """
    token_i64 = token.to(tl.int64)
    x_offs = (
        token_i64 * x_stride_t
        + head_offs[:, None].to(tl.int64) * x_stride_h
        + dim_offs[None, :].to(tl.int64) * x_stride_d
    )
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0).to(tl.float32)

    inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / head_dim + eps)
    normalized_bf16 = (x * inv_rms[:, None] * weight[None, :]).to(tl.bfloat16)
    normalized = normalized_bf16.to(tl.float32)

    x1 = tl.extra.cann.extension.extract_slice(
        normalized, [0, 0], [heads_per_program, rotary_half], [1, 1]
    )
    x2 = tl.extra.cann.extension.extract_slice(
        normalized, [0, rotary_half], [heads_per_program, rotary_half], [1, 1]
    )

    y1 = x1 * cos[None, :] - x2 * sin[None, :]
    y2 = x2 * cos[None, :] + x1 * sin[None, :]

    out = normalized
    out = tl.extra.cann.extension.insert_slice(
        out, y1, [0, 0], [heads_per_program, rotary_half], [1, 1]
    )
    out = tl.extra.cann.extension.insert_slice(
        out, y2, [0, rotary_half], [heads_per_program, rotary_half], [1, 1]
    )

    out_offs = (
        token_i64 * out_stride_t
        + head_offs[:, None].to(tl.int64) * out_stride_h
        + dim_offs[None, :].to(tl.int64) * out_stride_d
    )
    tl.store(out_ptr + out_offs, out, mask=mask)


@libentry()
@triton.jit
def _qk_norm_rope_persist_kernel(
    x_ptr,
    weight_ptr,
    rope_table_ptr,
    out_ptr,
    num_tokens,
    num_heads,
    x_stride_t,
    x_stride_h,
    x_stride_d,
    rope_stride_t,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    head_dim: tl.constexpr,
    rotary_half: tl.constexpr,
    eps: tl.constexpr,
    heads_per_program: tl.constexpr,
):
    """Persist schedule: stride tokens with tl.range; loop head tiles when needed."""
    core_id = tl.program_id(0)
    n_cores = tl.num_programs(0)
    dim_offs = tl.arange(0, head_dim)
    weight = tl.load(weight_ptr + dim_offs).to(tl.float32)
    freq_offs = tl.arange(0, rotary_half)
    head_tile = tl.arange(0, heads_per_program)

    for token in tl.range(core_id, num_tokens, n_cores):
        token_i64 = token.to(tl.int64)
        cos = tl.load(rope_table_ptr + token_i64 * rope_stride_t + freq_offs).to(tl.float32)
        sin = tl.load(
            rope_table_ptr + token_i64 * rope_stride_t + rotary_half + freq_offs
        ).to(tl.float32)
        for head_start in tl.range(0, num_heads, heads_per_program):
            head_offs = head_start + head_tile
            mask = (head_offs < num_heads)[:, None]
            _rms_norm_rope_tile_classic(
                x_ptr,
                weight,
                cos,
                sin,
                out_ptr,
                token,
                head_offs,
                dim_offs,
                mask,
                x_stride_t,
                x_stride_h,
                x_stride_d,
                out_stride_t,
                out_stride_h,
                out_stride_d,
                head_dim,
                rotary_half,
                eps,
                heads_per_program,
            )


def _use_persist_extract(head_dim: int, rotary_half: int, interleaved: bool) -> bool:
    """Prefer extract/insert persist on H3-like half-split power-of-two head_dim."""
    if interleaved:
        return False
    if os.getenv("MOJO_T1_TILE", "0") == "1":
        return False
    if head_dim & (head_dim - 1) or head_dim == 0 or head_dim > 128:
        return False
    if rotary_half <= 0 or rotary_half * 2 > head_dim:
        return False
    return True


def _launch_tile(
    x: torch.Tensor,
    weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    interleaved: bool,
    out: torch.Tensor,
    rows: int,
    heads: int,
    grid_t: int,
    grid_h: int,
) -> None:
    num_tokens, num_heads, head_dim = x.shape
    rotary_half = rope_table.shape[-1] // 2
    _qk_norm_rope_tile_kernel[(grid_t, grid_h)](
        x,
        weight,
        rope_table,
        out,
        num_tokens,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        rope_table.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_heads=num_heads,
        head_dim=head_dim,
        rotary_half=rotary_half,
        d_pad=triton.next_power_of_2(head_dim),
        eps=eps,
        interleaved=interleaved,
        ROWS=rows,
        HEADS=heads,
    )


def _launch_persist(
    x: torch.Tensor,
    weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    out: torch.Tensor,
) -> None:
    num_tokens, num_heads, head_dim = x.shape
    rotary_half = rope_table.shape[-1] // 2
    hpp = _pick_heads_per_program(num_heads)
    cores = max(get_num_cores("vector"), 1)
    grid = (min(cores, max(num_tokens, 1)),)
    _qk_norm_rope_persist_kernel[grid](
        x,
        weight,
        rope_table,
        out,
        num_tokens,
        num_heads,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        rope_table.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        head_dim=head_dim,
        rotary_half=rotary_half,
        eps=eps,
        heads_per_program=hpp,
    )


def _norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    interleaved: bool,
) -> torch.Tensor:
    num_tokens, num_heads, head_dim = x.shape
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if num_tokens == 0 or num_heads == 0:
        return out
    rotary_half = rope_table.shape[-1] // 2
    if _use_persist_extract(head_dim, rotary_half, interleaved):
        _launch_persist(x, weight, rope_table, eps, out)
        return out
    cores = get_num_cores("vector")
    rows, heads, grid_t, grid_h = _pick_tile_tuning(num_tokens, num_heads, cores)
    _launch_tile(x, weight, rope_table, eps, interleaved, out, rows, heads, grid_t, grid_h)
    return out


@torch.library.custom_op("mojo_npu_triton_a2::qk_norm_rope_infer", mutates_args=())
def qk_norm_rope_infer_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    interleaved: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Q and K each get one launch, matching the upstream kernel-count contract."""
    with torch.npu.device(q.device):
        return (
            _norm_rope(q, q_weight, rope_table, eps, interleaved),
            _norm_rope(k, k_weight, rope_table, eps, interleaved),
        )


@qk_norm_rope_infer_fwd.register_fake
def _qk_norm_rope_infer_fake(q, k, q_weight, k_weight, rope_table, eps, interleaved=False):
    del q_weight, k_weight, rope_table, eps, interleaved
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
    )


qk_norm_rope_fwd = qk_norm_rope_infer_fwd
