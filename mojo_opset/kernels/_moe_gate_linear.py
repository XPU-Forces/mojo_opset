# SPDX-License-Identifier: Apache-2.0
"""Shared NPU Triton router GEMM: ``logits = hidden @ weight.T``.

Used by both the A2 and A5 ``fused_moe_gate`` providers.  It runs on 910B
(192 KB UB) and 950 (216 KB UB): the fixed tile keeps the hidden and weight
tiles plus the fp32 accumulator inside the smaller budget.

Standard tiled cube GEMM with an fp32 accumulator, storing fp32 logits. The
16-bit operands are exact in fp32, so this reproduces
``F.linear(hidden.float(), weight.float())`` without materialising fp32 operand
copies.

``HIDDEN_DIM`` is a runtime argument so bisheng does not unroll the K loop and
blow UB at ``hidden_size=2048``.

``weight`` stays in its ``[experts, hidden]`` layout: each tile is loaded as
``[BLOCK_N, BLOCK_K]`` (512-byte contiguous expert rows) and transposed in UB,
which reads longer contiguous runs than a host-side ``[hidden, experts]`` copy.

The K loop starts at ``BLOCK_K`` with the first block handled before it. This
peel is load-bearing: with the loop starting at 0 the launch is a MIX_AIC task
whose paired vector core spins from start to finish (``aiv_scalar`` ~0.98).
With the peel the task is a pure cube ``AI_CORE`` task and that pipe stays at 0.
The peel does not change the kernel time: the limit is the ``aic_mte2`` pipe.

The launch is persistent: at most six programs per cube core, each walking a
strided slice of the tile space, so the next tile's DMA overlaps the current
tile's dot. A flat launch (one program per tile) cannot overlap across tile
boundaries and measures 734 us against 566 us for the same tiling at
32768x2048x896.

The tile is fixed rather than autotuned: ``(128, 128, 256)`` measured best on
both A2 and A5 for the Kimi-K3 gate, and a per-shape autotune adds a one-off
multi-second compile to the first call and can flip between picks on a shared
NPU.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from ._npu_triton_utils import get_num_cores

_BLOCK_M = 128
_BLOCK_N = 128
_BLOCK_K = 256
_PERSISTENT_BLOCKS_PER_CORE = 6
_FALLBACK_CUBE_CORES = 28


@triton.jit
def _load_k_block(h_ptrs, w_ptrs, hidden_mask, weight_mask):
    """Load one masked K block and transpose the weight tile for the dot."""
    hidden = tl.load(h_ptrs, mask=hidden_mask, other=0.0)
    weight_tile = tl.load(w_ptrs, mask=weight_mask, other=0.0)
    return hidden, tl.trans(weight_tile)


@triton.jit
def _moe_gate_linear_kernel(
    HIDDEN,
    WEIGHT,
    LOGITS,
    NUM_TOKENS,
    HIDDEN_DIM,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Persistent scheduling: the grid is capped (see ``_grid_cap``) and each
    # program walks a strided slice of the tile space. A flat launch of all
    # ``num_tiles`` programs leaves ~90 blocks per cube core at 32768 tokens
    # and measured 734 us, while 6 resident blocks per core measure 566 us:
    # the runtime keeps the next block's DMA in flight against the current
    # block's dot, which a one-tile-per-program launch cannot do.
    num_n = tl.cdiv(NUM_EXPERTS, BLOCK_N)
    num_tiles = tl.cdiv(NUM_TOKENS, BLOCK_M) * num_n
    step = tl.num_programs(axis=0)
    rk = tl.arange(0, BLOCK_K)[None, :]

    for tile in range(tl.program_id(0), num_tiles, step):
        pid_m = tile // num_n
        pid_n = tile % num_n
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = (rows < NUM_TOKENS)[:, None]
        in_cols = cols < NUM_EXPERTS

        # Pointers advance by BLOCK_K instead of recomputing the full offset
        # product for every K block.
        h_ptrs = HIDDEN + rows[:, None] * HIDDEN_DIM + rk
        w_ptrs = WEIGHT + cols[:, None] * HIDDEN_DIM + rk

        # The first K block is peeled out of the loop. When the loop starts at
        # 0 the binary runs as a MIX_AIC task and the paired vector core spins
        # for the whole launch (``aiv_scalar`` ~0.98) while the cube core does
        # all the work. Masking and the accumulator's zero fill do not affect
        # the task type.
        k_mask = rk < HIDDEN_DIM
        hidden, weight_tile = _load_k_block(
            h_ptrs, w_ptrs, row_mask & k_mask, in_cols[:, None] & k_mask
        )
        acc = tl.dot(
            hidden,
            weight_tile,
            tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32),
            allow_tf32=False,
        )
        h_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

        for k0 in range(BLOCK_K, HIDDEN_DIM, BLOCK_K):
            k_mask = (k0 + rk) < HIDDEN_DIM
            hidden, weight_tile = _load_k_block(
                h_ptrs, w_ptrs, row_mask & k_mask, in_cols[:, None] & k_mask
            )
            acc = tl.dot(hidden, weight_tile, acc, allow_tf32=False)
            h_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

        out_ptrs = LOGITS + rows[:, None] * NUM_EXPERTS + cols[None, :]
        tl.store(out_ptrs, acc, mask=row_mask & in_cols[None, :])


def _grid_cap() -> int:
    """Resident programs for the persistent launch: 6 per cube core.

    Measured on 32768x2048x896: 5 blocks per core 586 us, 6 blocks 566 us, 8
    blocks 600 us, flat launch (89.6 per core) 734 us. The cap only binds when
    there are more tiles than that; smaller shapes keep one program per tile.
    """
    try:
        cube_cores = get_num_cores("cube")
    except Exception:  # no NPU visible at import time
        cube_cores = _FALLBACK_CUBE_CORES
    return _PERSISTENT_BLOCKS_PER_CORE * cube_cores


_GRID_CAP = _grid_cap()


def moe_gate_linear(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute fp32 router logits ``hidden @ weight.T``.

    Args:
        hidden: ``[..., hidden_dim]`` bf16/fp16 activation tensor.
        weight: ``[num_experts, hidden_dim]`` gate weight, same dtype.
        out: optional fp32 ``[..., num_experts]`` destination (contiguous).

    Returns:
        ``[..., num_experts]`` fp32 logits tensor.
    """
    if hidden.dtype not in (torch.bfloat16, torch.float16):
        raise NotImplementedError(
            "the CV GEMM needs a 16-bit dot operand; cast or use the reference"
        )
    if weight.dtype != hidden.dtype:
        raise NotImplementedError(
            "hidden and weight must share a dtype for the CV GEMM"
        )

    orig_shape = hidden.shape
    hidden_dim = orig_shape[-1]
    num_experts = weight.shape[0]
    hidden2d = hidden.reshape(-1, hidden_dim)
    if not hidden2d.is_contiguous():
        hidden2d = hidden2d.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    num_tokens = hidden2d.shape[0]
    if out is None:
        out = torch.empty(
            orig_shape[:-1] + (num_experts,),
            dtype=torch.float32,
            device=hidden.device,
        )
    elif out.dtype != torch.float32 or out.numel() != num_tokens * num_experts or not out.is_contiguous():
        raise ValueError(
            "out must be a contiguous fp32 [num_tokens, num_experts] buffer"
        )
    if num_tokens == 0:
        return out

    def grid(meta):
        num_tiles = triton.cdiv(num_tokens, meta["BLOCK_M"]) * triton.cdiv(
            num_experts, meta["BLOCK_N"]
        )
        return (min(num_tiles, _GRID_CAP),)

    _moe_gate_linear_kernel[grid](
        hidden2d,
        weight,
        out.view(-1),
        num_tokens,
        hidden_dim,
        NUM_EXPERTS=num_experts,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
    )
    return out
