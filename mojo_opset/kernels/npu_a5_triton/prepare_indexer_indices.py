"""Ascend A5 (950) Triton indexer index post-processing.

Semantics (vllm DeepSeek V4.1 indexer ``prepare_indexer_indices``)::

    visible = (positions[r] + 1) // compress_ratio
    picks   = sorted({v for v in selected[r] if 0 <= v < visible})
    out[r]  = picks + [-1] * (top_k - len(picks))

Pure integer arithmetic plus a bit-exact ordered sort, so the result matches
the torch reference bit for bit. The INT32 picks are encoded as ordered normal
FP32 bit patterns before the vector sort: ``[0, 2**24)`` maps to negative keys
and larger picks to positive keys, so integer ordering survives the FP32 sort
without any numeric conversion. Sorting INT32 directly is not an option on this
stack: the extension frontend accepts the dtype, but its lowering mishandles
magnitudes above 2**24.

The work is split into two launches. Loading the ``[rows, padded_top_k]`` picks
with a mask over padded columns (``top_k`` below the padded width) miscompiles
on this stack: some padded lanes read past the mask into neighbouring rows,
which inflated the lengths output. Both kernels therefore read every lane
through in-bounds clamped offsets and apply the row/column padding at value
level with ``tl.where``; the row offsets are additionally clamped so partial
tiles stay in bounds. Kernel one derives the valid counts and writes the
encoded keys; kernel two sorts the keys in place and decodes them.

Merged-row tiles follow the original 128 KiB sort-scratch budget (eight
buffers): ``BLOCK_ROWS = min(128 KiB / (BLOCK_COLS * 4 * 8),
next_pow2(ceil(num_rows / cores)))`` — for ``top_k = 2048`` that is two rows.
"""

import math

import torch
import triton
import triton.language as tl

_SENTINEL = 2147483647  # INT32_MAX; orders last among finite FP32 sort keys.
_SORT_KEY_SHIFT = 1 << 23
_NEGATIVE_KEY_BASE = 0x81800000 - (1 << 32)
# The invalid-pick key: INT32_MAX - 2**23 bit-cast to FP32 is +inf, which sorts
# after every encoded real pick and decodes back to -1.
_INFINITY_KEY = _SENTINEL - _SORT_KEY_SHIFT


@triton.jit(do_not_specialize=["num_rows", "blocks_per_core"])
def _prepare_indexer_indices_filter_kernel(
    selected_ptr,
    positions_ptr,
    output_ptr,
    lengths_ptr,
    num_rows,
    blocks_per_core,
    TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    SENTINEL: tl.constexpr,
    SORT_KEY_SHIFT: tl.constexpr,
    NEGATIVE_KEY_BASE: tl.constexpr,
    WRITE_LENGTHS: tl.constexpr,
):
    first_block = tl.program_id(0) * blocks_per_core
    last_block = tl.minimum(first_block + blocks_per_core, tl.cdiv(num_rows, BLOCK_ROWS))
    columns = tl.arange(0, BLOCK_COLS)
    for block in range(first_block, last_block):
        rows = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        # Clamp the row index so partial tiles stay in bounds; the value-level
        # ``where`` below restores the padding for out-of-range rows.
        rows = tl.minimum(rows, num_rows - 1)
        row_ok = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS) < num_rows
        offsets = rows[:, None] * TOPK + columns[None, :]
        picked = tl.load(selected_ptr + offsets)
        lane_ok = row_ok[:, None] & (columns[None, :] < TOPK)
        visible = (tl.load(positions_ptr + rows, mask=row_ok, other=-1) + 1) // COMPRESS_RATIO
        valid = lane_ok & (picked >= 0) & (picked < visible[:, None])
        picked = tl.where(valid, picked, SENTINEL)
        if WRITE_LENGTHS:
            valid_lengths = tl.sum(valid.to(tl.int32), axis=1)
            tl.store(lengths_ptr + rows, valid_lengths, mask=row_ok)
        # Encode ordered, normal FP32 bit patterns without numeric conversion:
        # [0, 2**24) uses negative keys; larger picks use positive keys.
        key_bits = tl.where(picked < 2 * SORT_KEY_SHIFT, NEGATIVE_KEY_BASE - picked, picked - SORT_KEY_SHIFT)
        tl.store(output_ptr + offsets, key_bits, mask=lane_ok)


@triton.jit(do_not_specialize=["num_rows", "blocks_per_core"])
def _prepare_indexer_indices_sort_kernel(
    output_ptr,
    num_rows,
    blocks_per_core,
    TOPK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    SORT_KEY_SHIFT: tl.constexpr,
    NEGATIVE_KEY_BASE: tl.constexpr,
    SENTINEL: tl.constexpr,
    INFINITY_KEY: tl.constexpr,
):
    first_block = tl.program_id(0) * blocks_per_core
    last_block = tl.minimum(first_block + blocks_per_core, tl.cdiv(num_rows, BLOCK_ROWS))
    columns = tl.arange(0, BLOCK_COLS)
    for block in range(first_block, last_block):
        rows = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        rows = tl.minimum(rows, num_rows - 1)
        row_ok = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS) < num_rows
        offsets = rows[:, None] * TOPK + columns[None, :]
        lane_ok = row_ok[:, None] & (columns[None, :] < TOPK)
        key_bits = tl.load(output_ptr + offsets)
        key_bits = tl.where(lane_ok, key_bits, INFINITY_KEY)
        sort_keys = key_bits.to(tl.float32, bitcast=True)
        sort_keys = tl.extra.cann.extension.sort(sort_keys, dim=1, descending=False)
        key_bits = sort_keys.to(tl.int32, bitcast=True)
        picked = tl.where(key_bits < 0, NEGATIVE_KEY_BASE - key_bits, key_bits + SORT_KEY_SHIFT)
        picked = tl.where(picked == SENTINEL, -1, picked)
        tl.store(output_ptr + offsets, picked, mask=lane_ok)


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
    block_rows = min(128 * 1024 // (block_cols * 4 * 8), triton.next_power_of_2(triton.cdiv(num_rows, num_cores)))
    num_blocks = triton.cdiv(num_rows, block_rows)
    aligned_blocks = triton.cdiv(8 // math.gcd(topk, 8), block_rows)
    num_programs = min(triton.cdiv(num_blocks, aligned_blocks), num_cores)
    blocks_per_core = triton.cdiv(triton.cdiv(num_blocks, num_programs), aligned_blocks) * aligned_blocks
    _prepare_indexer_indices_filter_kernel[(num_programs,)](
        selected,
        positions,
        output,
        lengths,
        num_rows,
        blocks_per_core,
        TOPK=topk,
        COMPRESS_RATIO=compress_ratio,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
        SENTINEL=_SENTINEL,
        SORT_KEY_SHIFT=_SORT_KEY_SHIFT,
        NEGATIVE_KEY_BASE=_NEGATIVE_KEY_BASE,
        WRITE_LENGTHS=write_lengths,
    )
    _prepare_indexer_indices_sort_kernel[(num_programs,)](
        output,
        num_rows,
        blocks_per_core,
        TOPK=topk,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
        SORT_KEY_SHIFT=_SORT_KEY_SHIFT,
        NEGATIVE_KEY_BASE=_NEGATIVE_KEY_BASE,
        SENTINEL=_SENTINEL,
        INFINITY_KEY=_INFINITY_KEY,
    )


@torch.library.custom_op(
    "mojo_npu_triton_a5::prepare_indexer_indices_fwd",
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
        selected.contiguous(),
        positions.contiguous(),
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
