"""GPU-equivalent indexed scale/shift with an A2 row-window schedule."""
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.runtime import driver


@triton.jit
def _apply_affine(x, row, col, mask, bias, gain, SX: tl.constexpr, WIDE: tl.constexpr):
    if WIDE:
        row = row.to(tl.int64)
    ptr = x + row[:, None] * SX + col[None, :]
    value = tl.load(ptr, mask, other=0).to(tl.float32)
    tl.store(ptr, value * gain + bias, mask)


@triton.jit
def _load_index(indices, row, row_mask, SI: tl.constexpr,
                WIDE: tl.constexpr, WIDE_INDEX: tl.constexpr):
    if WIDE:
        row = row.to(tl.int64)
    ids = tl.load(indices + row * SI, row_mask, other=0)
    if not WIDE_INDEX:
        ids = ids.to(tl.int32)
    return ids


@triton.jit
def _apply_indirect(x, shift, scale, indices, begin, end, col, valid_col,
                    SX: tl.constexpr, SS: tl.constexpr, SC: tl.constexpr, SI: tl.constexpr,
                    BM: tl.constexpr, WIDE: tl.constexpr, WIDE_INDEX: tl.constexpr):
    row_lane = tl.arange(0, BM)
    for start in range(begin, end, BM):
        row = start + row_lane
        valid_row = row < end
        valid = valid_row[:, None] & valid_col[None, :]
        ids = _load_index(indices, row, valid_row, SI, WIDE, WIDE_INDEX)
        if WIDE:
            ids = ids.to(tl.int64)
        bias = tl.load(shift + ids[:, None] * SS + col[None, :], valid, other=0).to(tl.float32)
        gain = tl.load(scale + ids[:, None] * SC + col[None, :], valid, other=0).to(tl.float32) + 1.0
        _apply_affine(x, row, col, valid, bias, gain, SX, WIDE)


@triton.jit
def _indexed_scale_shift_kernel(
    x, shift, scale, indices, rows, jobs, table_rows, row_span,
    H: tl.constexpr, SX: tl.constexpr, SS: tl.constexpr, SC: tl.constexpr, SI: tl.constexpr,
    BM: tl.constexpr, BM_AFFINE: tl.constexpr, BN: tl.constexpr, COLUMN_WIDTH: tl.constexpr, WINDOW: tl.constexpr,
    CACHE_ROWS: tl.constexpr, COL_TILES: tl.constexpr, WIDE: tl.constexpr, WIDE_INDEX: tl.constexpr,
):
    col_lane = tl.arange(0, BN)
    row_lane = tl.arange(0, BM)
    affine_row_lane = tl.arange(0, BM_AFFINE)
    window_lane = tl.arange(0, WINDOW)
    for job in range(tl.program_id(0), jobs, tl.num_programs(0)):
        col = job % COL_TILES * COLUMN_WIDTH + col_lane
        valid_col = (col_lane < COLUMN_WIDTH) & (col < H)
        begin = job // COL_TILES * row_span
        end = tl.minimum(begin + row_span, rows)
        for first_row in range(begin, end, WINDOW):
            stop = tl.minimum(first_row + WINDOW, end)
            if WIDE_INDEX:
                _apply_indirect(x, shift, scale, indices, first_row, stop, col, valid_col,
                                SX, SS, SC, SI, BM, WIDE, WIDE_INDEX)
            else:
                window_rows = first_row + window_lane
                valid_window = window_rows < stop
                condition = _load_index(indices, window_rows, valid_window, SI, WIDE, False)
                first = tl.min(tl.where(valid_window, condition, 0x7fffffff), axis=0)
                last = tl.max(tl.where(valid_window, condition, -1), axis=0)
                if first == last:
                    table_index = first
                    if WIDE:
                        table_index = table_index.to(tl.int64)
                    bias = tl.load(shift + table_index * SS + col, valid_col, other=0).to(tl.float32)
                    gain = tl.load(scale + table_index * SC + col, valid_col, other=0).to(tl.float32) + 1.0
                    # Queue four disjoint row tiles before the first write-back.
                    step = 4 * BM_AFFINE
                    grouped_end = first_row + (stop - first_row) // step * step
                    for start in range(first_row, grouped_end, step):
                        row = start + affine_row_lane
                        if WIDE:
                            row = row.to(tl.int64)
                        ptr0 = x + row[:, None] * SX + col[None, :]
                        ptr1 = ptr0 + BM_AFFINE * SX
                        ptr2 = ptr0 + 2 * BM_AFFINE * SX
                        ptr3 = ptr0 + 3 * BM_AFFINE * SX
                        mask = valid_col[None, :]
                        value0 = tl.load(ptr0, mask, other=0)
                        value1 = tl.load(ptr1, mask, other=0)
                        value2 = tl.load(ptr2, mask, other=0)
                        value3 = tl.load(ptr3, mask, other=0)
                        tl.store(ptr0, value0.to(tl.float32) * gain[None, :] + bias[None, :], mask)
                        tl.store(ptr1, value1.to(tl.float32) * gain[None, :] + bias[None, :], mask)
                        tl.store(ptr2, value2.to(tl.float32) * gain[None, :] + bias[None, :], mask)
                        tl.store(ptr3, value3.to(tl.float32) * gain[None, :] + bias[None, :], mask)
                    for start in range(grouped_end, stop, BM_AFFINE):
                        row = start + affine_row_lane
                        valid = (row[:, None] < stop) & valid_col[None, :]
                        _apply_affine(x, row, col, valid, bias[None, :], gain[None, :], SX, WIDE)
                elif last - first < CACHE_ROWS:
                    table_lane = tl.arange(0, CACHE_ROWS)
                    offset = first + table_lane
                    cache_mask = ((table_lane[:, None] <= last - first)
                                  & (offset[:, None] < table_rows) & valid_col[None, :])
                    if WIDE:
                        offset = offset.to(tl.int64)
                    bt = tl.load(shift + offset[:, None] * SS + col[None, :], cache_mask, other=0)
                    gt = tl.load(scale + offset[:, None] * SC + col[None, :], cache_mask, other=0)
                    flat_b = tl.reshape(bt, (CACHE_ROWS * BN,))
                    flat_g = tl.reshape(gt, (CACHE_ROWS * BN,))
                    for start in range(first_row, stop, BM):
                        row = start + row_lane
                        row_mask = row < stop
                        valid = row_mask[:, None] & valid_col[None, :]
                        ids = _load_index(indices, row, row_mask, SI, WIDE, False)
                        relative = tl.where(row_mask, ids - first, 0)
                        lookup = tl.reshape(relative[:, None] * BN + col_lane[None, :], (BM * BN,))
                        bias = tl.reshape(tl.gather(flat_b, lookup, 0), (BM, BN)).to(tl.float32)
                        gain = tl.reshape(tl.gather(flat_g, lookup, 0), (BM, BN)).to(tl.float32) + 1.0
                        _apply_affine(x, row, col, valid, bias, gain, SX, WIDE)
                else:
                    _apply_indirect(x, shift, scale, indices, first_row, stop, col, valid_col,
                                    SX, SS, SC, SI, BM, WIDE, False)


@lru_cache(maxsize=None)
def _vector_cores(device_index):
    return driver.active.utils.get_device_properties(device_index)["num_vectorcore"]


def _launch_config(x, shift, scale, indices, rows, hidden):
    # Evenly split the column domain, then align the segment for A2 DMA.
    # The same formula applies to narrow, model-sized, and arbitrary widths.
    cores = _vector_cores(x.device.index)
    alignment = min(128, triton.next_power_of_2(hidden))
    splits = triton.cdiv(hidden, 2048)
    column_width = triton.cdiv(triton.cdiv(hidden, splits), alignment) * alignment
    column_tiles = triton.cdiv(hidden, column_width)
    block_cols = triton.next_power_of_2(column_width)
    # Irregular lookup keeps address and gather temporaries live. Budget
    # fewer elements there than for a broadcast from one coefficient row.
    block_rows = min(128, 4096 // block_cols)
    affine_rows = min(128, 8192 // block_cols)
    window = max(32, affine_rows)
    groups = min(triton.cdiv(rows, window), max(1, cores // column_tiles))
    row_span = triton.cdiv(rows, groups)
    jobs = triton.cdiv(rows, row_span) * column_tiles
    table_rows = min(shift.shape[0], scale.shape[0])
    wide = max(rows * x.stride(0), rows * indices.stride(0),
               shift.shape[0] * shift.stride(0), scale.shape[0] * scale.stride(0)) >= 2**31
    grid = (min(jobs, cores),)
    args = (
        rows, jobs, table_rows, row_span, hidden,
        x.stride(0), shift.stride(0), scale.stride(0), indices.stride(0),
        block_rows, affine_rows, block_cols, column_width, window,
        min(8, 8192 // block_cols), column_tiles, wide, table_rows >= 2**31,
    )
    return grid, args


@torch.library.custom_op("mojo_npu_triton_a2::indexed_scale_shift__fwd", mutates_args=("x",))
def indexed_scale_shift__fwd(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, indices: torch.Tensor
) -> None:
    rows, hidden = x.shape
    if not rows or not hidden:
        return

    grid, args = _launch_config(x, shift, scale, indices, rows, hidden)
    _indexed_scale_shift_kernel[grid](x, shift, scale, indices, *args, enable_fp_fusion=False)


@indexed_scale_shift__fwd.register_fake
def _indexed_scale_shift_fake(x, shift, scale, indices):
    return None
