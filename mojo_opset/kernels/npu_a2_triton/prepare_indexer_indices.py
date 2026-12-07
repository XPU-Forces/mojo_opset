"""A2 (910B) indexer index post-processing (prepare_indexer_indices).

One merged launch: filter, encode, sort and decode in the same kernel, with
clamped loads. Launch geometry follows the column width. Wide tiles
(``next_pow2(top_k) >= 1024``) take row tiles from the 128 KiB sort-scratch
budget (two rows at ``top_k = 2048``, scratch inside the 192 KiB UB) with 8
warps; narrow tiles take one row per tile with 1 warp (the extension sorts
the rows of a tile in sequence, so merged rows only serialise the sort calls).
"""

import math

import torch
import triton
import triton.language as tl
from mojo_opset.kernels._npu_triton_utils import libentry

_SENTINEL = 2147483647  # INT32_MAX; orders last among finite FP32 sort keys.
_SORT_KEY_SHIFT = 1 << 23
_NEGATIVE_KEY_BASE = 0x81800000 - (1 << 32)
# The invalid-pick key: INT32_MAX - 2**23 bit-cast to FP32 is FLT_MAX, which sorts
# after every encoded real pick and decodes back to -1.
_INFINITY_KEY = _SENTINEL - _SORT_KEY_SHIFT


@libentry()
@triton.jit(do_not_specialize=["num_rows", "blocks_per_core"])
def _prepare_indexer_indices_kernel(
    selected_ptr,
    positions_ptr,
    output_ptr,
    lengths_ptr,
    num_rows,
    blocks_per_core,
    TOPK: tl.constexpr,
    SELECTED_STRIDE_ROW: tl.constexpr,
    POSITIONS_STRIDE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    SENTINEL: tl.constexpr,
    SORT_KEY_SHIFT: tl.constexpr,
    NEGATIVE_KEY_BASE: tl.constexpr,
    INFINITY_KEY: tl.constexpr,
    WRITE_LENGTHS: tl.constexpr,
):
    first_block = tl.program_id(0) * blocks_per_core
    last_block = tl.minimum(first_block + blocks_per_core, tl.cdiv(num_rows, BLOCK_ROWS))
    columns = tl.arange(0, BLOCK_COLS)
    # Clamped loads: no lane reads past the allocation, padding is restored at
    # value level by ``lane_ok`` and the ``where``s below. The clamp is skipped when
    # the tile is exactly ``top_k`` wide: there is no padding to read, and the
    # min() would cost up to 30% of the kernel.
    if BLOCK_COLS == TOPK:
        load_columns = columns
    else:
        load_columns = tl.minimum(columns, TOPK - 1)
    for block in range(first_block, last_block):
        rows = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        rows = tl.minimum(rows, num_rows - 1)
        row_ok = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS) < num_rows
        offsets = rows[:, None] * SELECTED_STRIDE_ROW + load_columns[None, :]
        picked = tl.load(selected_ptr + offsets)
        lane_ok = row_ok[:, None] & (columns[None, :] < TOPK)
        visible = (tl.load(positions_ptr + rows * POSITIONS_STRIDE) + 1) // COMPRESS_RATIO
        valid = lane_ok & (picked >= 0) & (picked < visible[:, None])
        picked = tl.where(valid, picked, SENTINEL)
        if WRITE_LENGTHS:
            valid_lengths = tl.sum(valid.to(tl.int32), axis=1)
            tl.store(lengths_ptr + rows, valid_lengths, mask=row_ok)
        # Encode ordered, normal FP32 bit patterns: [0, 2**24) negative keys,
        # larger picks positive keys.
        key_bits = tl.where(picked < 2 * SORT_KEY_SHIFT, NEGATIVE_KEY_BASE - picked, picked - SORT_KEY_SHIFT)
        key_bits = tl.where(lane_ok, key_bits, INFINITY_KEY)
        sort_keys = tl.extra.cann.extension.sort(key_bits.to(tl.float32, bitcast=True), dim=1, descending=False)
        key_bits = sort_keys.to(tl.int32, bitcast=True)
        picked = tl.where(key_bits < 0, NEGATIVE_KEY_BASE - key_bits, key_bits + SORT_KEY_SHIFT)
        picked = tl.where(picked == SENTINEL, -1, picked)
        tl.store(output_ptr + rows[:, None] * TOPK + load_columns[None, :], picked, mask=lane_ok)


def _prepare_indexer_indices_impl(
    selected: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    output: torch.Tensor,
    lengths: torch.Tensor,
    write_lengths: bool,
) -> None:
    num_rows, topk = selected.shape
    if num_rows == 0:
        return
    num_cores = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())["num_vectorcore"]
    block_cols = max(triton.next_power_of_2(topk), 32)
    if block_cols >= 1024:
        block_rows = min(128 * 1024 // (block_cols * 4 * 8), triton.next_power_of_2(triton.cdiv(num_rows, num_cores)))
        num_warps = 8
    else:
        block_rows = 1
        num_warps = 1
    num_blocks = triton.cdiv(num_rows, block_rows)
    aligned_blocks = triton.cdiv(8 // math.gcd(topk, 8), block_rows)
    num_programs = min(triton.cdiv(num_blocks, aligned_blocks), num_cores)
    blocks_per_core = triton.cdiv(triton.cdiv(num_blocks, num_programs), aligned_blocks) * aligned_blocks
    _prepare_indexer_indices_kernel[(num_programs,)](
        selected,
        positions,
        output,
        lengths,
        num_rows,
        blocks_per_core,
        SELECTED_STRIDE_ROW=selected.stride(0),
        POSITIONS_STRIDE=positions.stride(0),
        TOPK=topk,
        COMPRESS_RATIO=compress_ratio,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
        SENTINEL=_SENTINEL,
        SORT_KEY_SHIFT=_SORT_KEY_SHIFT,
        NEGATIVE_KEY_BASE=_NEGATIVE_KEY_BASE,
        INFINITY_KEY=_INFINITY_KEY,
        WRITE_LENGTHS=write_lengths,
        num_warps=num_warps,
    )


@torch.library.custom_op(
    "mojo_npu_triton_a2::prepare_indexer_indices_fwd",
    mutates_args=("output", "lengths"),
)
def prepare_indexer_indices_fwd(
    selected: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    output: torch.Tensor,
    lengths: torch.Tensor,
    write_lengths: bool,
) -> None:
    _prepare_indexer_indices_impl(
        selected,
        positions,
        compress_ratio,
        output,
        lengths,
        write_lengths,
    )


@prepare_indexer_indices_fwd.register_fake
def _prepare_indexer_indices_fake(
    selected: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    output: torch.Tensor,
    lengths: torch.Tensor,
    write_lengths: bool,
) -> None:
    return None
