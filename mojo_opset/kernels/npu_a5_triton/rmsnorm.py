import os
from typing import Optional
from typing import Tuple

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import VEC_ALIGN_BYTES
from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_triton_utils import libentry
from mojo_opset.kernels._triton_utils import align
from mojo_opset.kernels._triton_utils import ceil_div
from mojo_opset.kernels._triton_utils import torch_to_triton_dtype

COL_BLOCKING_THRESHOLD = 10240
COL_BLOCKING_BWD_THRESHOLD = 4096
_STRIDED_MAX_D = 4096


def _use_rmsnorm_fma_nr() -> bool:
    return os.environ.get("MOJO_RMSNORM_FMA_NR", "0") == "1"


def _extract_outer_strided_thd(x: torch.Tensor) -> Optional[Tuple[int, int, int, int, int]]:
    """Detect outer-strided views reducible to (T, H, D) with contiguous (H, D) inner slices.

    Covers fused QKV slices such as (B, T, H, D) where stride(-1) == 1,
    stride(-2) == D, and only a single outer batch/token axis carries a non-contiguous stride.
    """
    if x.is_contiguous() or x.ndim < 2:
        return None
    D = x.shape[-1]
    if D <= 0 or D > _STRIDED_MAX_D or x.stride(-1) != 1:
        return None
    if x.ndim == 2:
        T = x.shape[0]
        return (T, 1, D, x.stride(0), D)
    H = x.shape[-2]
    if H <= 0 or x.stride(-2) != D:
        return None
    if x.ndim == 3:
        return (x.shape[0], H, D, x.stride(0), x.stride(1))
    outer_shape = x.shape[:-2]
    outer_strides = x.stride()[:-2]
    non_unit = [(s, st) for s, st in zip(outer_shape, outer_strides) if s > 1]
    if len(non_unit) == 0:
        return (1, H, D, H * D, D)
    if len(non_unit) == 1:
        T, st_t = non_unit[0]
        return (T, H, D, st_t, D)
    # Multiple outer dims > 1: check whether they form a single contiguous outer axis.
    T = non_unit[-1][0]
    base_st = non_unit[-1][1]
    expected_st = base_st * T
    for s, st in reversed(non_unit[:-1]):
        if st != expected_st:
            return None
        T *= s
        expected_st *= s
    return (T, H, D, base_st, D)

_CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
_CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
_CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)

# Retained for group_rmsnorm.py UB budget compatibility.
TOKEN_BLOCK_SIZE_TABLE = {
    10240: 2,
    8192: 2,
    4096: 6,
    2048: 8,
    1024: 10,
    512: 18,
    256: 24,
    128: 48,
}


def rms_norm_fwd_heuristics(args):
    hidden_dim = args["n_cols"]
    if hidden_dim <= COL_BLOCKING_THRESHOLD:
        if hidden_dim in TOKEN_BLOCK_SIZE_TABLE:
            return TOKEN_BLOCK_SIZE_TABLE[hidden_dim]

        for dim_thresh, block_size in sorted(TOKEN_BLOCK_SIZE_TABLE.items()):
            if hidden_dim <= dim_thresh:
                return block_size
        return 1
    return 1


@torch._dynamo.assume_constant_result
def _rmsnorm_vectorcores() -> int:
    # Hardware metadata is a capture-time constant, never probed by fake kernels.
    return int(get_num_cores("vector"))


def _single_pass_fwd_max_cols(elem_bytes: int) -> int:
    del elem_bytes
    # 25000 cols * 8B <= 200 KB UB budget with BM=1, multibuffer=False on A5 (256 KB UB).
    return 25000


def _select_rms_fwd_config(n_rows: int, n_cols: int, elem_bytes: int) -> Tuple[int, bool, bool]:
    """Return (BLOCK_SIZE_M, multibuffer, enable_vf_fusion) for A5 single-pass forward."""
    if elem_bytes <= 2:
        if n_cols <= 128:
            bm, mb, ef = (128 if n_rows >= 16384 else 64), True, True
        elif n_cols <= 256:
            bm, mb, ef = 32, True, False
        elif n_cols <= 512:
            bm, mb, ef = (16 if n_rows <= 2048 else 32), True, True
        elif n_cols <= 1024:
            bm, mb, ef = 16, True, True
        elif n_cols <= 2048:
            bm, mb, ef = 8, True, True
        elif n_cols <= 3072:
            bm, mb, ef = 8, False, True
        elif n_cols <= 4096:
            bm, mb, ef = 4, True, True
        elif n_cols <= 10240:
            bm, mb, ef = 1, True, True
        else:
            bm, mb, ef = 1, False, True
    else:
        if n_cols <= 128:
            bm, mb, ef = 32, True, True
        elif n_cols <= 256:
            bm, mb, ef = 16, True, True
        elif n_cols <= 512:
            bm, mb, ef = 16, False, True
        elif n_cols <= 1024:
            bm, mb, ef = 8, True, True
        elif n_cols <= 2048:
            bm, mb, ef = 4, True, True
        elif n_cols <= 4096:
            bm, mb, ef = 2, True, True
        elif n_cols <= 10240:
            bm, mb, ef = 1, True, False
        else:
            bm, mb, ef = 1, False, True

    if 0 < n_rows and bm > 1:
        bm = min(bm, max(1, triton.next_power_of_2(ceil_div(n_rows, 12))))
    return bm, mb, ef


def _select_rms_bwd_config(n_rows: int, n_cols: int, elem_bytes: int) -> Tuple[int, bool, bool]:
    """Return (BLOCK_SIZE_M, multibuffer, enable_vf_fusion) for A5 single-pass backward."""
    if elem_bytes <= 2:
        if n_cols <= 128:
            bm = 32 if (4096 < n_rows <= 16384) else 64
            mb, ef = True, True
        elif n_cols <= 256:
            if n_rows <= 4096:
                bm, mb, ef = 8, True, True
            else:
                bm, mb, ef = 16, False, True
        elif n_cols <= 512:
            bm, mb, ef = 8, True, True
        elif n_cols <= 1536:
            bm, mb, ef = 4, True, False
        elif n_cols <= 2048:
            bm, mb, ef = 3, True, False
        elif n_cols <= 3072:
            bm, mb, ef = 2, True, True
        else:
            if n_rows <= 16384:
                bm, mb, ef = 2, False, True
            else:
                bm, mb, ef = 1, True, False
    else:
        if n_cols <= 128:
            bm, mb, ef = 32, True, True
        elif n_cols <= 256:
            bm, mb, ef = 8, True, True
        elif n_cols <= 512:
            bm, mb, ef = 4, True, True
        elif n_cols <= 1536:
            bm, mb, ef = 2, True, False
        else:
            bm, mb, ef = 1, False, True

    if 0 < n_rows < bm:
        bm = max(1, min(bm, triton.next_power_of_2(n_rows)))
    return bm, mb, ef


def rms_norm_bwd_heuristics(args):
    bm, _, _ = _select_rms_bwd_config(args["n_rows"], args["n_cols"], 2)
    return bm


@libentry()
@triton.jit
def _rmsnorm_single_pass_fwd_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols,
    eps,
    offset,
    casting_mode_int: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    UNMASK_COLS: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    WEIGHT_BF16: tl.constexpr = False,
    USE_FMA_NR: tl.constexpr = False,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    cols_off = tl.arange(0, BLOCK_SIZE_N)
    if UNMASK_COLS:
        w = tl.load(W_ptr + cols_off)
    else:
        cols_mask = cols_off < n_cols
        w = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
    if WEIGHT_BF16:
        w = w.to(tl.bfloat16)
    if casting_mode_int == _CASTING_MODE_GEMMA:
        w = w.to(tl.float32)
    w_eff = w + offset

    inv_cols = 1.0 / n_cols
    X_dtype = X_ptr.dtype.element_ty
    Y_dtype = Y_ptr.dtype.element_ty

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        rows_off = block_start_row + tl.arange(0, BLOCK_SIZE_M)
        rows_mask = rows_off < n_rows
        block_mask = rows_mask[:, None] if UNMASK_COLS else (rows_mask[:, None] & (cols_off[None, :] < n_cols))

        x_raw = tl.load(X_ptr + rows_off[:, None] * X_row_stride + cols_off[None, :], mask=block_mask, other=0.0)
        x_f32 = x_raw.to(tl.float32)

        var = tl.sum(x_f32 * x_f32, axis=1) * inv_cols
        _v = var + eps
        rstd_vec = tl.rsqrt(_v)
        if USE_FMA_NR:
            rstd_vec = rstd_vec * tl.fma(-0.5 * _v, rstd_vec * rstd_vec, 1.5)
        if STORE_RSTD:
            tl.store(RSTD_ptr + rows_off * RSTD_row_stride, rstd_vec, mask=rows_mask)
        else:
            rstd_vec = tl.where(rows_mask, rstd_vec, 0.0)

        if casting_mode_int == _CASTING_MODE_LLAMA:
            normed = (x_f32 * rstd_vec[:, None]).to(X_dtype)
            y = normed * w_eff[None, :]
        elif casting_mode_int == _CASTING_MODE_GEMMA:
            y = (x_f32 * rstd_vec[:, None]) * w_eff[None, :]
        else:
            y = (x_raw * rstd_vec[:, None]) * w_eff[None, :]

        tl.store(Y_ptr + rows_off[:, None] * Y_row_stride + cols_off[None, :], y.to(Y_dtype), mask=block_mask)


@libentry()
@triton.heuristics({"BLOCK_SIZE_M": rms_norm_fwd_heuristics})
@triton.jit
def _rmsnorm_infer_kernel(
    X_ptr,
    Y_ptr,
    W_ptr,
    stride_x_row,
    stride_y_row,
    n_rows,
    n_cols,
    eps,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    WEIGHT_BF16: tl.constexpr = False,
    USE_FMA_NR: tl.constexpr = False,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        current_row_offsets = block_start_row + tl.arange(0, BLOCK_SIZE_M)
        row_mask = current_row_offsets < n_rows
        ss_acc = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)

        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            col_offsets = col_offset + tl.arange(0, BLOCK_SIZE_N)
            col_mask = col_offsets < n_cols
            x_ptrs = X_ptr + (current_row_offsets[:, None] * stride_x_row + col_offsets[None, :])
            x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0).to(tl.float32)
            ss_acc += tl.sum(x * x, axis=1)

        ss_acc = tl.where(row_mask, ss_acc, 0.0)
        _v = ss_acc / n_cols + eps
        rrms = tl.rsqrt(_v)
        if USE_FMA_NR:
            rrms = rrms * tl.fma(-0.5 * _v, rrms * rrms, 1.5)
        rrms = tl.where(row_mask, rrms, 0.0)

        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            col_offsets = col_offset + tl.arange(0, BLOCK_SIZE_N)
            col_mask = col_offsets < n_cols
            x_ptrs = X_ptr + (current_row_offsets[:, None] * stride_x_row + col_offsets[None, :])
            w_ptrs = W_ptr + col_offsets
            y_ptrs = Y_ptr + (current_row_offsets[:, None] * stride_y_row + col_offsets[None, :])

            x_f32 = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0).to(tl.float32)
            w = tl.load(w_ptrs, mask=col_mask, other=0.0)
            if WEIGHT_BF16:
                w = w.to(tl.bfloat16)
            w_f32 = w.to(tl.float32)

            y = (x_f32 * rrms[:, None]) * w_f32[None, :]
            tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=row_mask[:, None] & col_mask[None, :])


def rmsnorm_infer_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    weight_bf16: bool = False,
) -> torch.Tensor:
    assert x.size(-1) == w.size(-1)
    shape = x.shape
    dim = shape[-1]
    X_2d = x.reshape(-1, dim)
    n_rows, n_cols = X_2d.shape
    use_w_bf16 = bool(weight_bf16 and w.dtype != torch.bfloat16)

    y = torch.empty_like(X_2d)
    if n_rows == 0:
        return y.reshape(*shape)

    num_programs = _rmsnorm_vectorcores()
    max_single = _single_pass_fwd_max_cols(X_2d.element_size())
    use_fma_nr = _use_rmsnorm_fma_nr()

    if n_cols <= max_single:
        block_m, mb, ef = _select_rms_fwd_config(n_rows, n_cols, X_2d.element_size())
        block_n = align(X_2d, n_cols, VEC_ALIGN_BYTES)
        grid = (max(1, min(num_programs, ceil_div(n_rows, block_m))),)
        _rmsnorm_single_pass_fwd_kernel[grid](
            y,
            y.stride(0),
            X_2d,
            X_2d.stride(0),
            w,
            y,
            1,
            n_rows=n_rows,
            n_cols=n_cols,
            eps=eps,
            offset=0.0,
            casting_mode_int=1,
            STORE_RSTD=False,
            UNMASK_COLS=(block_n == n_cols),
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_M=block_m,
            WEIGHT_BF16=use_w_bf16,
            USE_FMA_NR=use_fma_nr,
            multibuffer=mb,
            enable_vf_fusion=ef,
        )
    else:
        grid = (max(1, min(num_programs, n_rows)),)
        _rmsnorm_infer_kernel[grid](
            X_2d,
            y,
            w,
            X_2d.stride(0),
            y.stride(0),
            n_rows=n_rows,
            n_cols=n_cols,
            eps=eps,
            BLOCK_SIZE_N=COL_BLOCKING_THRESHOLD,
            WEIGHT_BF16=use_w_bf16,
            USE_FMA_NR=use_fma_nr,
        )

    return y.reshape(*shape)


@libentry()
@triton.heuristics({"BLOCK_SIZE_M": rms_norm_fwd_heuristics})
@triton.jit
def _rmsnorm_fwd_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols,
    eps,
    offset,
    casting_mode_int: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    WEIGHT_BF16: tl.constexpr = False,
    USE_FMA_NR: tl.constexpr = False,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        rows_off = block_start_row + tl.arange(0, BLOCK_SIZE_M)
        rows_mask = rows_off < n_rows

        X_ptr_row_block = X_ptr + rows_off[:, None] * X_row_stride
        X_dtype = X_ptr.dtype.element_ty

        var_acc = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            cols_off = col_offset + tl.arange(0, BLOCK_SIZE_N)
            cols_mask = cols_off < n_cols
            block_mask = rows_mask[:, None] & cols_mask[None, :]

            X_chunk = tl.load(X_ptr_row_block + cols_off[None, :], mask=block_mask, other=0.0).to(tl.float32)
            var_acc += tl.sum(X_chunk * X_chunk, axis=1)

        var = var_acc / n_cols
        _v = var + eps
        rstd_vec = tl.rsqrt(_v)
        if USE_FMA_NR:
            rstd_vec = rstd_vec * tl.fma(-0.5 * _v, rstd_vec * rstd_vec, 1.5)
        tl.store(RSTD_ptr + rows_off * RSTD_row_stride, rstd_vec, mask=rows_mask)

        Y_ptr_row_block = Y_ptr + rows_off[:, None] * Y_row_stride
        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            cols_off = col_offset + tl.arange(0, BLOCK_SIZE_N)
            cols_mask = cols_off < n_cols
            block_mask = rows_mask[:, None] & cols_mask[None, :]

            X_chunk = tl.load(X_ptr_row_block + cols_off[None, :], mask=block_mask, other=0.0)
            W_chunk = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
            if WEIGHT_BF16:
                W_chunk = W_chunk.to(tl.bfloat16)

            if casting_mode_int == _CASTING_MODE_GEMMA:
                X_chunk = X_chunk.to(tl.float32)
                W_chunk = W_chunk.to(tl.float32)
            elif casting_mode_int == _CASTING_MODE_LLAMA:
                X_chunk = X_chunk.to(tl.float32)

            if casting_mode_int == _CASTING_MODE_LLAMA:
                normed_X_chunk = (X_chunk * rstd_vec[:, None]).to(X_dtype)
            else:
                normed_X_chunk = X_chunk * rstd_vec[:, None]

            Y_chunk = normed_X_chunk * (W_chunk[None, :] + offset)
            if casting_mode_int == _CASTING_MODE_GEMMA:
                Y_chunk = Y_chunk.to(X_dtype)

            tl.store(Y_ptr_row_block + cols_off[None, :], Y_chunk, mask=block_mask)


@libentry()
@triton.jit
def _rmsnorm_bwd_kernel(
    dY_ptr,
    dY_row_stride,
    dX_ptr,
    dX_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    dW_ptr,
    dW_row_stride,
    n_rows,
    n_cols,
    offset,
    casting_mode_int: tl.constexpr,
    X_dtype: tl.constexpr,
    UNMASK_COLS: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    WEIGHT_BF16: tl.constexpr = False,
    USE_FMA_NR: tl.constexpr = False,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    dW_acc = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    cols_off = tl.arange(0, BLOCK_SIZE_N)
    if UNMASK_COLS:
        W_row = tl.load(W_ptr + cols_off)
    else:
        cols_mask = cols_off < n_cols
        W_row = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
    if WEIGHT_BF16:
        W_row = W_row.to(tl.bfloat16)
    W_row_offset = W_row + offset
    if casting_mode_int == _CASTING_MODE_GEMMA:
        W_row_offset = W_row_offset.to(tl.float32)

    inv_cols = 1.0 / n_cols

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        rows_off = block_start_row + tl.arange(0, BLOCK_SIZE_M)
        rows_mask = rows_off < n_rows
        block_mask = rows_mask[:, None] if UNMASK_COLS else (rows_mask[:, None] & (cols_off[None, :] < n_cols))

        dY_block = tl.load(dY_ptr + rows_off[:, None] * dY_row_stride + cols_off[None, :], mask=block_mask, other=0.0)
        X_block = tl.load(X_ptr + rows_off[:, None] * X_row_stride + cols_off[None, :], mask=block_mask, other=0.0)
        rstd_vec = tl.load(RSTD_ptr + rows_off * RSTD_row_stride, mask=rows_mask, other=0.0)

        X_block_f32 = X_block.to(tl.float32)
        normed_X_block = X_block_f32 * rstd_vec[:, None]

        if casting_mode_int == _CASTING_MODE_LLAMA:
            m_block = (dY_block * W_row_offset[None, :]).to(tl.float32)
            dW_acc += tl.sum(dY_block * normed_X_block.to(tl.float32), axis=0)
        elif casting_mode_int == _CASTING_MODE_GEMMA:
            dY_block_f32 = dY_block.to(tl.float32)
            m_block = dY_block_f32 * W_row_offset[None, :]
            dW_acc += tl.sum(dY_block_f32 * normed_X_block, axis=0)
        else:
            m_block = dY_block * W_row_offset[None, :]
            dW_acc += tl.sum(dY_block * normed_X_block, axis=0)

        dot_product_vec = tl.sum(m_block * X_block_f32, axis=1)
        c2 = (-inv_cols) * (rstd_vec * rstd_vec * rstd_vec * dot_product_vec)
        dX_block = rstd_vec[:, None] * m_block + c2[:, None] * X_block_f32

        tl.store(dX_ptr + rows_off[:, None] * dX_row_stride + cols_off[None, :], dX_block.to(X_dtype), mask=block_mask)

    dW_ptr_prog = dW_ptr + pid * dW_row_stride + cols_off
    out_dw = dW_acc.to(dW_ptr.dtype.element_ty)
    if UNMASK_COLS:
        tl.store(dW_ptr_prog, out_dw)
    else:
        tl.store(dW_ptr_prog, out_dw, mask=cols_off < n_cols)


@libentry()
@triton.jit
def _rmsnorm_bwd_large_cols_kernel(
    dY_ptr,
    dY_row_stride,
    dX_ptr,
    dX_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    dW_ptr,
    dW_row_stride,
    n_rows,
    n_cols,
    offset,
    casting_mode_int: tl.constexpr,
    X_dtype: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    WEIGHT_BF16: tl.constexpr = False,
    USE_FMA_NR: tl.constexpr = False,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        rows_off = block_start_row + tl.arange(0, BLOCK_SIZE_M)
        rows_mask = rows_off < n_rows

        rstd_vec = tl.load(RSTD_ptr + rows_off * RSTD_row_stride, mask=rows_mask, other=0.0)

        dot_product_acc = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            cols_off = col_offset + tl.arange(0, BLOCK_SIZE_N)
            cols_mask = cols_off < n_cols
            block_mask = rows_mask[:, None] & cols_mask[None, :]

            dY_chunk = tl.load(
                dY_ptr + rows_off[:, None] * dY_row_stride + cols_off[None, :], mask=block_mask, other=0.0
            )
            X_chunk = tl.load(
                X_ptr + rows_off[:, None] * X_row_stride + cols_off[None, :], mask=block_mask, other=0.0
            ).to(tl.float32)
            W_chunk = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
            if WEIGHT_BF16:
                W_chunk = W_chunk.to(tl.bfloat16)

            W_chunk_offset = W_chunk + offset
            if casting_mode_int == _CASTING_MODE_GEMMA:
                m_chunk = dY_chunk.to(tl.float32) * W_chunk_offset.to(tl.float32)[None, :]
            else:
                m_chunk = dY_chunk * W_chunk_offset[None, :]
            if casting_mode_int == _CASTING_MODE_LLAMA:
                m_chunk = m_chunk.to(tl.float32)

            dot_product_acc += tl.sum(m_chunk * X_chunk, axis=1)

        rstd_vec_sq = rstd_vec * rstd_vec
        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            cols_off = col_offset + tl.arange(0, BLOCK_SIZE_N)
            cols_mask = cols_off < n_cols
            block_mask = rows_mask[:, None] & cols_mask[None, :]

            dY_chunk = tl.load(
                dY_ptr + rows_off[:, None] * dY_row_stride + cols_off[None, :], mask=block_mask, other=0.0
            )
            X_chunk = tl.load(X_ptr + rows_off[:, None] * X_row_stride + cols_off[None, :], mask=block_mask, other=0.0)
            W_chunk = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
            if WEIGHT_BF16:
                W_chunk = W_chunk.to(tl.bfloat16)

            W_chunk_offset = W_chunk + offset
            X_chunk_f32 = X_chunk.to(tl.float32)
            normed_X_chunk = X_chunk_f32 * rstd_vec[:, None]

            if casting_mode_int == _CASTING_MODE_LLAMA:
                m_chunk = (dY_chunk * W_chunk_offset[None, :]).to(tl.float32)
                dW_chunk_sum = tl.sum(dY_chunk.to(tl.float32) * normed_X_chunk, axis=0)
            elif casting_mode_int == _CASTING_MODE_GEMMA:
                dY_chunk_f32 = dY_chunk.to(tl.float32)
                W_chunk_offset = W_chunk_offset.to(tl.float32)
                m_chunk = dY_chunk_f32 * W_chunk_offset[None, :]
                dW_chunk_sum = tl.sum(dY_chunk_f32 * normed_X_chunk, axis=0)
            else:
                m_chunk = dY_chunk * W_chunk_offset[None, :]
                dW_chunk_sum = tl.sum(dY_chunk * normed_X_chunk, axis=0)

            term1 = rstd_vec[:, None] * m_chunk
            term2 = -(1 / n_cols) * rstd_vec_sq[:, None] * rstd_vec[:, None] * dot_product_acc[:, None] * X_chunk_f32
            dX_chunk = term1 + term2

            tl.store(
                dX_ptr + rows_off[:, None] * dX_row_stride + cols_off[None, :], dX_chunk.to(X_dtype), mask=block_mask
            )

            partial_ptr = dW_ptr + pid * dW_row_stride + cols_off
            dW_existing = tl.load(partial_ptr, mask=cols_mask & (row_task_id != pid), other=0.0)
            tl.store(partial_ptr, dW_existing + dW_chunk_sum, mask=cols_mask)


@libentry()
@triton.jit
def _rmsnorm_reduce_dw_kernel(
    partial_ptr,
    dW_ptr,
    n_cols,
    num_partials: tl.constexpr,
    BLOCK_PARTIALS: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    cols = tl.program_id(0) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    partials = tl.arange(0, BLOCK_PARTIALS)
    values = tl.load(
        partial_ptr + partials[:, None] * n_cols + cols[None, :],
        mask=(partials[:, None] < num_partials) & (cols[None, :] < n_cols),
        other=0.0,
    )
    # One fixed reduction tree per column; no cross-program floating atomics.
    tl.store(dW_ptr + cols, tl.sum(values, axis=0), mask=cols < n_cols)


@libentry()
@triton.jit(do_not_specialize=["T", "H", "D", "stride_xt", "stride_xh"])
def _strided_rmsnorm_fwd_kernel(
    Y_ptr,
    X_ptr,
    W_ptr,
    RSTD_ptr,
    T,
    H,
    D,
    stride_xt,
    stride_xh,
    eps,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    STORE_RSTD: tl.constexpr = True,
    WEIGHT_BF16: tl.constexpr = False,
    USE_FMA_NR: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    t_i64 = T.to(tl.int64)
    h_i64 = H.to(tl.int64)
    d_i64 = D.to(tl.int64)
    sxt = stride_xt.to(tl.int64)
    sxh = stride_xh.to(tl.int64)

    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    col_mask = cols < d_i64
    w = tl.load(W_ptr + cols, mask=col_mask, other=0.0)
    if WEIGHT_BF16:
        w = w.to(tl.bfloat16)
    w_f32 = w.to(tl.float32)

    for t in range(pid, t_i64, num_progs):
        x_base = X_ptr + t * sxt
        y_base = Y_ptr + t * h_i64 * d_i64
        r_base = RSTD_ptr + t * h_i64
        for h0 in range(0, H, BLOCK_M):
            h_off = h0 + tl.arange(0, BLOCK_M).to(tl.int64)
            h_mask = h_off < h_i64
            mask = h_mask[:, None] & col_mask[None, :]

            x_f32 = tl.load(x_base + h_off[:, None] * sxh + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            var = tl.sum(x_f32 * x_f32, axis=1) / D
            _v = var + eps
            rstd = tl.rsqrt(_v)
            if USE_FMA_NR:
                rstd = rstd * tl.fma(-0.5 * _v, rstd * rstd, 1.5)
            if STORE_RSTD:
                tl.store(r_base + h_off, rstd, mask=h_mask)

            y = (x_f32 * rstd[:, None]) * w_f32[None, :]
            tl.store(y_base + h_off[:, None] * d_i64 + cols[None, :], y.to(Y_ptr.dtype.element_ty), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["T", "H", "D", "stride_xt", "stride_xh", "stride_dyt", "stride_dyh"])
def _strided_rmsnorm_bwd_kernel(
    dY_ptr,
    dX_ptr,
    X_ptr,
    W_ptr,
    RSTD_ptr,
    dW_part_ptr,
    T,
    H,
    D,
    stride_xt,
    stride_xh,
    stride_dyt,
    stride_dyh,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    WEIGHT_BF16: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    t_i64 = T.to(tl.int64)
    h_i64 = H.to(tl.int64)
    d_i64 = D.to(tl.int64)
    sxt = stride_xt.to(tl.int64)
    sxh = stride_xh.to(tl.int64)
    sdyt = stride_dyt.to(tl.int64)
    sdyh = stride_dyh.to(tl.int64)

    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    col_mask = cols < d_i64
    w = tl.load(W_ptr + cols, mask=col_mask, other=0.0)
    if WEIGHT_BF16:
        w = w.to(tl.bfloat16)
    w_f32 = w.to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    inv_d = 1.0 / D

    for t in range(pid, t_i64, num_progs):
        x_base = X_ptr + t * sxt
        dy_base = dY_ptr + t * sdyt
        dx_base = dX_ptr + t * h_i64 * d_i64
        r_base = RSTD_ptr + t * h_i64
        for h0 in range(0, H, BLOCK_M):
            h_off = h0 + tl.arange(0, BLOCK_M).to(tl.int64)
            h_mask = h_off < h_i64
            mask = h_mask[:, None] & col_mask[None, :]

            x_f32 = tl.load(x_base + h_off[:, None] * sxh + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dy_f32 = tl.load(dy_base + h_off[:, None] * sdyh + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(r_base + h_off, mask=h_mask, other=0.0)

            x_hat = x_f32 * rstd[:, None]
            dw_acc += tl.sum(dy_f32 * x_hat, axis=0)

            m = dy_f32 * w_f32[None, :]
            c = tl.sum(m * x_f32, axis=1) * (rstd * rstd * inv_d)
            dx = (m - x_f32 * c[:, None]) * rstd[:, None]
            tl.store(dx_base + h_off[:, None] * d_i64 + cols[None, :], dx.to(dX_ptr.dtype.element_ty), mask=mask)

    tl.store(dW_part_ptr + pid * d_i64 + cols, dw_acc, mask=col_mask)


def _strided_block_m(D: int) -> int:
    if D <= 256:
        return 32
    if D <= 512:
        return 16
    if D <= 1024:
        return 8
    if D <= 2048:
        return 4
    return 2


def _strided_block_m_bwd(D: int) -> int:
    if D <= 128:
        return 32
    if D <= 256:
        return 16
    if D <= 512:
        return 8
    if D <= 1024:
        return 4
    if D <= 2048:
        return 2
    return 1


def _launch_strided_rmsnorm_fwd(
    X: torch.Tensor,
    W: torch.Tensor,
    eps: float,
    thd: Tuple[int, int, int, int, int],
    *,
    store_rstd: bool,
    weight_bf16: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    T, H, D, stride_xt, stride_xh = thd
    W = W.contiguous()
    use_w_bf16 = bool(weight_bf16 and W.dtype != torch.bfloat16)
    use_fma_nr = _use_rmsnorm_fma_nr()
    n_rows = T * H
    Y = torch.empty(X.shape, dtype=X.dtype, device=X.device)
    RSTD = torch.empty(n_rows, dtype=torch.float32, device=X.device) if store_rstd else torch.empty(1, dtype=torch.float32, device=X.device)
    if n_rows > 0:
        num_programs = _rmsnorm_vectorcores()
        block_d = triton.next_power_of_2(D)
        block_m = _strided_block_m(block_d)
        _strided_rmsnorm_fwd_kernel[(num_programs,)](
            Y,
            X,
            W,
            RSTD,
            T,
            H,
            D,
            stride_xt,
            stride_xh,
            eps,
            BLOCK_D=block_d,
            BLOCK_M=block_m,
            STORE_RSTD=store_rstd,
            WEIGHT_BF16=use_w_bf16,
            USE_FMA_NR=use_fma_nr,
        )
    return Y, (RSTD if store_rstd else None)


def rmsnorm_fwd_impl(
    X: torch.Tensor,
    W: torch.Tensor,
    eps: float,
    offset: float,
    casting_mode_int: int,
    weight_bf16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if offset == 0.0 and casting_mode_int == 1 and not X.is_contiguous():
        thd = _extract_outer_strided_thd(X)
        if thd is not None:
            Y, RSTD = _launch_strided_rmsnorm_fwd(X, W, eps, thd, store_rstd=True, weight_bf16=weight_bf16)
            return Y, RSTD

    shape = X.shape
    dim = shape[-1]
    X_2d = X.reshape(-1, dim).contiguous()
    W = W.contiguous()
    n_rows, n_cols = X_2d.shape
    use_w_bf16 = bool(weight_bf16 and W.dtype != torch.bfloat16)
    use_fma_nr = _use_rmsnorm_fma_nr()

    Y = torch.empty_like(X_2d)
    rstd_dtype = torch.float32 if casting_mode_int in (0, 1) else X.dtype
    RSTD = torch.empty(n_rows, dtype=rstd_dtype, device=X.device)
    if n_rows == 0:
        return Y.reshape(*shape), RSTD

    num_programs = _rmsnorm_vectorcores()
    max_single = _single_pass_fwd_max_cols(X_2d.element_size())

    if n_cols <= max_single:
        block_m, mb, ef = _select_rms_fwd_config(n_rows, n_cols, X_2d.element_size())
        block_n = align(X_2d, n_cols, VEC_ALIGN_BYTES)
        grid = (max(1, min(num_programs, ceil_div(n_rows, block_m))),)
        _rmsnorm_single_pass_fwd_kernel[grid](
            Y,
            Y.stride(0),
            X_2d,
            X_2d.stride(0),
            W,
            RSTD,
            RSTD.stride(0),
            n_rows,
            n_cols,
            eps,
            offset,
            casting_mode_int=casting_mode_int,
            STORE_RSTD=True,
            UNMASK_COLS=(block_n == n_cols),
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_M=block_m,
            WEIGHT_BF16=use_w_bf16,
            USE_FMA_NR=use_fma_nr,
            multibuffer=mb,
            enable_vf_fusion=ef,
        )
    else:
        block_n = COL_BLOCKING_THRESHOLD if n_cols > COL_BLOCKING_THRESHOLD else align(X_2d, n_cols, VEC_ALIGN_BYTES)
        grid = (max(1, min(num_programs, n_rows)),)
        _rmsnorm_fwd_kernel[grid](
            Y,
            Y.stride(0),
            X_2d,
            X_2d.stride(0),
            W,
            RSTD,
            RSTD.stride(0),
            n_rows,
            n_cols,
            eps,
            offset,
            casting_mode_int=casting_mode_int,
            BLOCK_SIZE_N=block_n,
            WEIGHT_BF16=use_w_bf16,
            USE_FMA_NR=use_fma_nr,
        )

    return Y.reshape(*shape), RSTD


def rmsnorm_bwd_impl(
    dY: torch.Tensor,
    X: torch.Tensor,
    W: torch.Tensor,
    RSTD: torch.Tensor,
    offset: float,
    casting_mode_int: int,
    X_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if dY.shape != X.shape:
        raise ValueError(f"RMSNorm grad_output shape {dY.shape} must match input shape {X.shape}.")
    shape = X.shape
    dim = shape[-1]
    dY_2d = dY.reshape(-1, dim).contiguous()
    X_2d = X.reshape(-1, dim).contiguous()
    W = W.contiguous()
    RSTD = RSTD.reshape(-1).contiguous()
    n_rows, n_cols = dY_2d.shape
    if n_rows == 0:
        return torch.empty_like(X_2d).reshape(*shape), torch.zeros_like(W)

    num_cores = _rmsnorm_vectorcores()
    X_dtype_triton = torch_to_triton_dtype[X_dtype]
    dX_2d = torch.empty_like(X_2d)

    if n_cols <= COL_BLOCKING_BWD_THRESHOLD:
        block_n = align(X_2d, n_cols, VEC_ALIGN_BYTES)
        block_m, mb, ef = _select_rms_bwd_config(n_rows, n_cols, X_2d.element_size())
        num_partials = max(1, min(num_cores, ceil_div(n_rows, block_m)))
        _dW = torch.empty((num_partials, n_cols), dtype=torch.float32, device=W.device)
        _rmsnorm_bwd_kernel[(num_partials,)](
            dY_2d,
            dY_2d.stride(0),
            dX_2d,
            dX_2d.stride(0),
            X_2d,
            X_2d.stride(0),
            W,
            RSTD,
            RSTD.stride(0),
            _dW,
            _dW.stride(0),
            n_rows,
            n_cols,
            offset,
            casting_mode_int,
            X_dtype_triton,
            UNMASK_COLS=(block_n == n_cols),
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_M=block_m,
            multibuffer=mb,
            enable_vf_fusion=ef,
        )
    else:
        num_partials = max(1, min(num_cores, ceil_div(n_rows, 2)))
        _dW = torch.empty((num_partials, n_cols), dtype=torch.float32, device=W.device)
        _rmsnorm_bwd_large_cols_kernel[(num_partials,)](
            dY_2d,
            dY_2d.stride(0),
            dX_2d,
            dX_2d.stride(0),
            X_2d,
            X_2d.stride(0),
            W,
            RSTD,
            RSTD.stride(0),
            _dW,
            _dW.stride(0),
            n_rows,
            n_cols,
            offset,
            casting_mode_int,
            X_dtype_triton,
            BLOCK_SIZE_N=2048,
            BLOCK_SIZE_M=2,
        )

    dW = _launch_rmsnorm_dw_reduce(_dW, W.dtype)
    return dX_2d.reshape(*shape), dW


def rmsnorm_train_fwd_impl(
    X: torch.Tensor,
    W: torch.Tensor,
    eps: float,
    weight_bf16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return rmsnorm_fwd_impl(X, W, eps, offset=0.0, casting_mode_int=1, weight_bf16=weight_bf16)


def rmsnorm_train_bwd_impl(
    dY: torch.Tensor,
    X: torch.Tensor,
    W: torch.Tensor,
    RSTD: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return rmsnorm_bwd_impl(
        dY,
        X,
        W,
        RSTD,
        offset=0.0,
        casting_mode_int=1,
        X_dtype=X.dtype,
    )


@torch.library.custom_op("mojo_npu_triton_a5::rms_norm_fwd", mutates_args=())
def rms_norm_fwd(
    x: torch.Tensor, weight: torch.Tensor, eps: float, weight_bf16: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    return rmsnorm_train_fwd_impl(x, weight, eps, weight_bf16=weight_bf16)


@rms_norm_fwd.register_fake
def _rms_norm_fwd_fake(
    x: torch.Tensor, weight: torch.Tensor, eps: float, weight_bf16: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    del weight, eps, weight_bf16
    rows = x.numel() // x.shape[-1]
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty(rows, dtype=torch.float32, device=x.device),
    )


rms_norm_fwd.supports_weight_bf16 = True


def _launch_rmsnorm_bwd_kernel(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    grad_x: torch.Tensor,
    dw_out: torch.Tensor,
    dw_stride: int,
    num_programs: int,
    weight_bf16: bool,
) -> None:
    rows, cols = x.shape
    use_w_bf16 = bool(weight_bf16 and weight.dtype != torch.bfloat16)
    args = (
        grad_output,
        grad_output.stride(0),
        grad_x,
        grad_x.stride(0),
        x,
        x.stride(0),
        weight,
        rstd,
        rstd.stride(0),
        dw_out,
        dw_stride,
        rows,
        cols,
        0.0,
        1,
        torch_to_triton_dtype[x.dtype],
    )
    if cols <= COL_BLOCKING_BWD_THRESHOLD:
        block_n = align(x, cols, VEC_ALIGN_BYTES)
        block_m, mb, ef = _select_rms_bwd_config(rows, cols, x.element_size())
        if num_programs > 1 and rows > 0 and block_m > 1:
            block_m = min(block_m, max(1, triton.next_power_of_2(ceil_div(rows, 16))))
        _rmsnorm_bwd_kernel[(num_programs,)](
            *args,
            UNMASK_COLS=(block_n == cols),
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_M=block_m,
            WEIGHT_BF16=use_w_bf16,
            multibuffer=mb,
            enable_vf_fusion=ef,
        )
    else:
        _rmsnorm_bwd_large_cols_kernel[(num_programs,)](
            *args,
            BLOCK_SIZE_N=2048,
            BLOCK_SIZE_M=2,
            WEIGHT_BF16=use_w_bf16,
        )


def _launch_rmsnorm_dw_reduce(partial: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
    num_partials, cols = partial.shape
    if num_partials == 1:
        return partial[0].clone() if partial.dtype == output_dtype else partial[0].to(output_dtype)
    grad_weight = torch.empty(cols, dtype=output_dtype, device=partial.device)
    block_n = min(128, max(16, triton.next_power_of_2(cols)))
    _rmsnorm_reduce_dw_kernel[(triton.cdiv(cols, block_n),)](
        partial,
        grad_weight,
        cols,
        num_partials,
        BLOCK_PARTIALS=triton.next_power_of_2(num_partials),
        BLOCK_SIZE_N=block_n,
    )
    return grad_weight



@torch.library.custom_op("mojo_npu_triton_a5::rms_norm_bwd_op", mutates_args=())
def rms_norm_bwd_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    num_programs: int,
    weight_bf16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cols = x.shape[1]
    grad_x = torch.empty_like(x)
    single_prog = cols <= COL_BLOCKING_BWD_THRESHOLD and num_programs == 1
    if single_prog:
        grad_weight = torch.empty(cols, dtype=weight.dtype, device=weight.device)
        _launch_rmsnorm_bwd_kernel(grad_output, x, weight, rstd, grad_x, grad_weight, cols, 1, weight_bf16)
        return grad_x, grad_weight
    partial = torch.empty((num_programs, cols), dtype=torch.float32, device=weight.device)
    _launch_rmsnorm_bwd_kernel(grad_output, x, weight, rstd, grad_x, partial, partial.stride(0), num_programs, weight_bf16)
    return grad_x, _launch_rmsnorm_dw_reduce(partial, weight.dtype)


@rms_norm_bwd_op.register_fake
def _rms_norm_bwd_op_fake(grad_output, x, weight, rstd, num_programs, weight_bf16=False):
    del grad_output, rstd, num_programs, weight_bf16
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty(x.shape[1], dtype=weight.dtype, device=weight.device),
    )


@torch.library.custom_op("mojo_npu_triton_a5::strided_rms_norm_bwd_op", mutates_args=())
def strided_rms_norm_bwd_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    T: int,
    H: int,
    D: int,
    stride_xt: int,
    stride_xh: int,
    stride_dyt: int,
    stride_dyh: int,
    num_programs: int,
    weight_bf16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    grad_x = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    partial = torch.empty((num_programs, D), dtype=torch.float32, device=weight.device)
    use_w_bf16 = bool(weight_bf16 and weight.dtype != torch.bfloat16)
    block_d = triton.next_power_of_2(D)
    block_m = _strided_block_m_bwd(block_d)
    _strided_rmsnorm_bwd_kernel[(num_programs,)](
        grad_output,
        grad_x,
        x,
        weight,
        rstd,
        partial,
        T,
        H,
        D,
        stride_xt,
        stride_xh,
        stride_dyt,
        stride_dyh,
        BLOCK_D=block_d,
        BLOCK_M=block_m,
        WEIGHT_BF16=use_w_bf16,
    )
    return grad_x, _launch_rmsnorm_dw_reduce(partial, weight.dtype)


@strided_rms_norm_bwd_op.register_fake
def _strided_rms_norm_bwd_op_fake(
    grad_output, x, weight, rstd, T, H, D, stride_xt, stride_xh, stride_dyt, stride_dyh, num_programs, weight_bf16=False
):
    del grad_output, rstd, T, H, stride_xt, stride_xh, stride_dyt, stride_dyh, num_programs, weight_bf16
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(D, dtype=weight.dtype, device=weight.device),
    )


def rms_norm_bwd(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    weight_bf16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if grad_output.shape != x.shape:
        raise ValueError(f"RMSNorm grad_output shape {grad_output.shape} must match input shape {x.shape}.")
    cols = x.shape[-1]
    rows = x.numel() // cols if cols > 0 else 0
    weight = weight.contiguous()
    if rows == 0:
        return torch.empty(x.shape, dtype=x.dtype, device=x.device), torch.zeros_like(weight)
    rstd = rstd.reshape(-1).contiguous()
    num_cores = _rmsnorm_vectorcores()

    if not x.is_contiguous():
        thd = _extract_outer_strided_thd(x)
        if thd is not None:
            T, H, D, stride_xt, stride_xh = thd
            if grad_output.is_contiguous():
                dy_in, stride_dyt, stride_dyh = grad_output, H * D, D
            else:
                dy_thd = _extract_outer_strided_thd(grad_output)
                if dy_thd is not None and dy_thd[:3] == (T, H, D):
                    dy_in, stride_dyt, stride_dyh = grad_output, dy_thd[3], dy_thd[4]
                else:
                    dy_in, stride_dyt, stride_dyh = grad_output.contiguous(), H * D, D
            num_strided_progs = max(1, min(num_cores, T))
            return strided_rms_norm_bwd_op(
                dy_in,
                x,
                weight,
                rstd,
                T,
                H,
                D,
                stride_xt,
                stride_xh,
                stride_dyt,
                stride_dyh,
                num_strided_progs,
                weight_bf16,
            )

    x_2d = x.reshape(-1, cols).contiguous()
    grad_2d = grad_output.reshape(-1, cols).contiguous()
    if cols <= COL_BLOCKING_BWD_THRESHOLD:
        if rows <= 32 and rows * cols <= 32768:
            num_programs = 1
        else:
            block_m, _, _ = _select_rms_bwd_config(rows, cols, x_2d.element_size())
            if rows > 0 and block_m > 1:
                block_m = min(block_m, max(1, triton.next_power_of_2(ceil_div(rows, 16))))
            num_programs = max(1, min(num_cores, ceil_div(rows, block_m)))
    else:
        num_programs = max(1, min(num_cores, (rows + 1) // 2))

    grad_x, grad_weight = rms_norm_bwd_op(grad_2d, x_2d, weight, rstd, num_programs, weight_bf16)
    return grad_x.reshape(x.shape), grad_weight


@torch.library.custom_op("mojo_npu_triton_a5::rms_norm_infer", mutates_args=())
def rms_norm_infer_fwd(
    x: torch.Tensor, weight: torch.Tensor, eps: float, weight_bf16: bool = False
) -> torch.Tensor:
    if not x.is_contiguous():
        thd = _extract_outer_strided_thd(x)
        if thd is not None:
            y, _ = _launch_strided_rmsnorm_fwd(x, weight, eps, thd, store_rstd=False, weight_bf16=weight_bf16)
            return y
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    return rmsnorm_infer_impl(x_c, w_c, eps, weight_bf16=weight_bf16)


@rms_norm_infer_fwd.register_fake
def _rms_norm_infer_fake(x, weight, eps, weight_bf16=False):
    del weight, eps, weight_bf16
    return torch.empty_like(x, memory_format=torch.contiguous_format)


rms_norm_bwd.supports_strided_grad = True
rms_norm_infer_fwd.supports_weight_bf16 = True
