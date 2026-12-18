"""Shape-agnostic in-place indexed affine for Ascend 950."""

import torch
import triton
import triton.language as tl


@triton.jit
def _indexed_scale_shift_kernel(
    x, shift, scale, indices, rows,
    H: tl.constexpr, SX: tl.constexpr, SS: tl.constexpr, SC: tl.constexpr, SI: tl.constexpr,
    ROW_TILE: tl.constexpr, COL_TILE: tl.constexpr,
    WIDE_OFFSET: tl.constexpr,
):
    row_lane = tl.arange(0, ROW_TILE)
    col_lane = tl.arange(0, COL_TILE)
    row = tl.program_id(1) * ROW_TILE + row_lane
    col = tl.program_id(0) * COL_TILE + col_lane
    if WIDE_OFFSET:
        row = row.to(tl.int64)
    selected = tl.load(indices + row * SI, row < rows, other=0)
    if not WIDE_OFFSET:
        selected = selected.to(tl.int32)
    active = (row[:, None] < rows) & (col[None, :] < H)
    xp = x + row[:, None] * SX + col[None, :]
    value = tl.load(xp, active, other=0).to(tl.float32)
    sh = tl.load(shift + selected[:, None] * SS + col[None, :], active, other=0).to(tl.float32)
    sc = tl.load(scale + selected[:, None] * SC + col[None, :], active, other=0).to(tl.float32)
    tl.store(xp, value * (1.0 + sc) + sh, active)


@torch.library.custom_op("mojo_npu_triton_a5::indexed_scale_shift__fwd", mutates_args=("x",))
def indexed_scale_shift__fwd(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, indices: torch.Tensor
) -> None:
    rows, hidden = x.shape
    if rows == 0 or hidden == 0:
        return
    col_tile = min(triton.next_power_of_2(hidden), 256)
    row_tile = 1024 // col_tile
    columns = triton.cdiv(hidden, col_tile)
    wide_offset = max(rows * x.stride(0), rows * indices.stride(0),
                      shift.shape[0] * shift.stride(0), scale.shape[0] * scale.stride(0)) >= 2**31
    grid = (columns, triton.cdiv(rows, row_tile))
    _indexed_scale_shift_kernel[grid](
        x, shift, scale, indices, rows, hidden,
        x.stride(0), shift.stride(0), scale.stride(0), indices.stride(0),
        row_tile, col_tile, wide_offset,
        compile_mode="simt_only", num_warps=8, disable_fma=True, enable_fp_fusion=False,
    )


@indexed_scale_shift__fwd.register_fake
def _indexed_scale_shift_fake(x, shift, scale, indices):
    return None
