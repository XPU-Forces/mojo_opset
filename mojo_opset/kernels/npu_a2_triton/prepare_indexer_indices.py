"""A2 (910B) indexer index post-processing (prepare_indexer_indices): round-2 candidate.

One merged launch (filter + encode + sort + decode, clamped loads). Round two
tunes the launch geometry per column width on this arch:

- wide tiles (``next_pow2(top_k) >= 1024``): row tiles from the 128 KiB
  sort-scratch budget (two rows at ``top_k = 2048``), 8 warps — the big tile
  keeps the sort's scratch inside the 192 KiB UB and measures fastest.
- narrow tiles (``next_pow2(top_k) < 1024``): one row per tile with 1 warp —
  one row per sort call measures 20-25% faster than merged-row tiles here
  (r=256 k=128: 38.7 -> 29.0 us; r=897 k=128: 84.2 -> 66.4 us).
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
def _prepare_indexer_indices_kernel(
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
    INFINITY_KEY: tl.constexpr,
    WRITE_LENGTHS: tl.constexpr,
):
    first_block = tl.program_id(0) * blocks_per_core
    last_block = tl.minimum(first_block + blocks_per_core, tl.cdiv(num_rows, BLOCK_ROWS))
    columns = tl.arange(0, BLOCK_COLS)
    # Clamp the column index so no lane reads past the row's allocation when
    # ``BLOCK_COLS`` exceeds ``TOPK``; the value-level ``where`` below restores
    # the padding for those lanes.
    load_columns = tl.minimum(columns, TOPK - 1)
    for block in range(first_block, last_block):
        rows = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        # Clamp the row index so partial tiles stay in bounds; the value-level
        # ``where`` below restores the padding for out-of-range rows.
        rows = tl.minimum(rows, num_rows - 1)
        row_ok = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS) < num_rows
        offsets = rows[:, None] * TOPK + columns[None, :]
        picked = tl.load(selected_ptr + rows[:, None] * TOPK + load_columns[None, :])
        lane_ok = row_ok[:, None] & (columns[None, :] < TOPK)
        # The row index is clamped above, so the load is in bounds without a
        # mask; out-of-range rows are dropped by ``lane_ok`` below.
        visible = (tl.load(positions_ptr + rows) + 1) // COMPRESS_RATIO
        valid = lane_ok & (picked >= 0) & (picked < visible[:, None])
        picked = tl.where(valid, picked, SENTINEL)
        if WRITE_LENGTHS:
            valid_lengths = tl.sum(valid.to(tl.int32), axis=1)
            tl.store(lengths_ptr + rows, valid_lengths, mask=row_ok)
        # Encode ordered, normal FP32 bit patterns without numeric conversion:
        # [0, 2**24) uses negative keys; larger picks use positive keys.
        key_bits = tl.where(picked < 2 * SORT_KEY_SHIFT, NEGATIVE_KEY_BASE - picked, picked - SORT_KEY_SHIFT)
        # Padded lanes carry the +inf key, which sorts after every real pick.
        key_bits = tl.where(lane_ok, key_bits, INFINITY_KEY)
        sort_keys = tl.extra.cann.extension.sort(key_bits.to(tl.float32, bitcast=True), dim=1, descending=False)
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
    if block_cols >= 1024:
        # Wide tile: two rows at top_k = 2048 keep the sort scratch inside the
        # UB; one row per tile measures the same or slower here.
        block_rows = min(128 * 1024 // (block_cols * 4 * 8), triton.next_power_of_2(triton.cdiv(num_rows, num_cores)))
        num_warps = 8
    else:
        # Narrow tile: one row per sort call; merged-row tiles measure 20-25%
        # slower (the extension sorts each row of the tile in sequence).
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


def prepare_indexer_indices_triton(selected, positions, compress_ratio, output=None, lengths=None, write_lengths=True):
    """Public entry for the workspace: allocates ``output`` when not given."""
    if output is None:
        output = torch.empty_like(selected)
    _prepare_indexer_indices_impl(selected, positions, compress_ratio, output, lengths, write_lengths)
    return output
