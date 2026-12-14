from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import VEC_ALIGN_BYTES, get_num_cores, libentry
from mojo_opset.kernels._triton_utils import align, ceil_div, torch_to_triton_dtype

COL_BLOCKING_THRESHOLD = 4096
COL_BLOCKING_TRAIN_FWD_THRESHOLD = 4096
COL_BLOCKING_BWD_THRESHOLD = 4096

_CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
_CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
_CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)


def _align_mixed_cols(n_cols: int) -> int:
    # 16 elements is >= 32 bytes for both 2-byte (fp16/bf16) and 4-byte (fp32) tensors.
    return ceil_div(n_cols, 16) * 16


def _num_vectorcores() -> int:
    return get_num_cores("vector")


@torch._dynamo.assume_constant_result
def _rmsnorm_vectorcores() -> int:
    return int(get_num_cores("vector"))


def _select_add_fwd_config(n_rows: int, n_cols: int, res_bytes: int) -> Tuple[int, bool, bool]:
    """Return (BLOCK_SIZE_M, multibuffer, enable_vf_fusion) for A5 single-pass Add+RMSNorm forward."""
    if res_bytes <= 2:
        if n_cols <= 128:
            bm, mb, ef = (32 if (0 < n_rows <= 1024) else 64), True, True
        elif n_cols <= 256:
            bm, mb, ef = (16, True, True) if n_rows <= 2048 else (32, True, True)
        elif n_cols <= 512:
            bm, mb, ef = (16, True, True) if n_rows <= 8192 else (32, False, True)
        elif n_cols <= 1024:
            bm, mb, ef = 8, True, True
        elif n_cols <= 2048:
            bm, mb, ef = 4, True, True
        else:
            bm, mb, ef = (2, True, True) if n_rows <= 2048 else (4, False, True)
    else:
        if n_cols <= 128:
            bm, mb, ef = (32 if (0 < n_rows <= 1024) else 64), True, True
        elif n_cols <= 256:
            bm, mb, ef = 32, True, True
        elif n_cols <= 512:
            bm, mb, ef = 16, True, True
        elif n_cols <= 1024:
            bm, mb, ef = 8, True, True
        elif n_cols <= 2048:
            bm, mb, ef = 4, True, True
        else:
            bm, mb, ef = 2, True, True

    if 0 < n_rows and bm > 1:
        bm = min(bm, max(1, triton.next_power_of_2(ceil_div(n_rows, 12))))
    return bm, mb, ef


def _select_add_bwd_config(n_rows: int, n_cols: int, res_bytes: int) -> Tuple[int, bool, bool]:
    """Return (BLOCK_SIZE_M, multibuffer, enable_vf_fusion) for A5 single-pass Add+RMSNorm backward."""
    if res_bytes <= 2:
        if n_cols <= 128:
            if n_rows <= 4096:
                bm, mb, ef = 64, False, True
            elif n_rows <= 16384:
                bm, mb, ef = 32, False, True
            else:
                bm, mb, ef = 16, True, False
        elif n_cols <= 256:
            if n_rows <= 4096:
                bm, mb, ef = 8, True, True
            elif n_rows <= 16384:
                bm, mb, ef = 16, False, True
            else:
                bm, mb, ef = 24, False, True
        elif n_cols <= 512:
            bm, mb, ef = (8, False, True) if n_rows <= 16384 else (4, True, False)
        elif n_cols <= 1024:
            bm, mb, ef = 4, True, False
        elif n_cols <= 2048:
            bm, mb, ef = (2, False, True) if n_rows <= 4096 else (2, True, False)
        else:
            bm, mb, ef = (1, True, True) if n_rows <= 4096 else (2, False, True)
    else:
        if n_cols <= 128:
            bm, mb, ef = (64, False, True) if n_rows <= 4096 else (32, True, True)
        elif n_cols <= 256:
            bm, mb, ef = (16, True, True) if n_rows <= 4096 else (24, True, False)
        elif n_cols <= 512:
            bm, mb, ef = (8, True, False) if n_rows <= 8192 else (12, True, True)
        elif n_cols <= 1024:
            bm, mb, ef = 4, True, True
        elif n_cols <= 2048:
            bm, mb, ef = (2, True, True) if n_rows <= 8192 else (4, True, True)
        else:
            bm, mb, ef = (1, True, True) if (n_rows <= 4096 and n_cols <= 3072) else (2, False, True)

    if 0 < n_rows < bm:
        bm = max(1, min(bm, triton.next_power_of_2(n_rows)))
    return bm, mb, ef


def rms_norm_fwd_heuristics(args):
    hidden_dim = args["n_cols"]
    n_rows = args["n_rows"] if "n_rows" in args else 0
    if hidden_dim > 4096:
        return 1 if hidden_dim >= 8192 else 2
    bm, _, _ = _select_add_fwd_config(n_rows, hidden_dim, 2)
    return bm


# -----------------------------------------------------------------------------
# Legacy inference kernels (norm_pos='pre'/'post', llama casting)
# -----------------------------------------------------------------------------


@libentry()
@triton.heuristics({"BLOCK_SIZE_M": rms_norm_fwd_heuristics})
@triton.jit
def _fused_add_rmsnorm_fwd_kernel(
    Y_ptr,
    Y_row_stride,
    S_ptr,
    S_row_stride,
    X_ptr,
    X_row_stride,
    R_ptr,
    R_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,
    STORE_S: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    DROP_COLS_MASK: tl.constexpr,
    DROP_ROWS_MASK: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        rows_off = block_start_row + tl.arange(0, BLOCK_SIZE_M)

        X_ptr_row_block = X_ptr + rows_off[:, None] * X_row_stride
        R_ptr_row_block = R_ptr + rows_off[:, None] * R_row_stride
        S_ptr_row_block = S_ptr + rows_off[:, None] * S_row_stride
        Y_ptr_row_block = Y_ptr + rows_off[:, None] * Y_row_stride

        if not DROP_ROWS_MASK:
            rows_mask = rows_off < n_rows

        var_acc = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            cols_off = col_offset + tl.arange(0, BLOCK_SIZE_N)

            if DROP_ROWS_MASK:
                if DROP_COLS_MASK:
                    X_chunk = tl.load(X_ptr_row_block + cols_off[None, :])
                    R_chunk = tl.load(R_ptr_row_block + cols_off[None, :])
                else:
                    cols_mask = cols_off < n_cols
                    X_chunk = tl.load(
                        X_ptr_row_block + cols_off[None, :],
                        mask=cols_mask[None, :],
                        other=0.0,
                    )
                    R_chunk = tl.load(
                        R_ptr_row_block + cols_off[None, :],
                        mask=cols_mask[None, :],
                        other=0.0,
                    )
            else:
                if DROP_COLS_MASK:
                    block_mask = rows_mask[:, None]
                else:
                    block_mask = rows_mask[:, None] & (cols_off[None, :] < n_cols)
                X_chunk = tl.load(
                    X_ptr_row_block + cols_off[None, :], mask=block_mask, other=0.0
                )
                R_chunk = tl.load(
                    R_ptr_row_block + cols_off[None, :], mask=block_mask, other=0.0
                )

            S_chunk = X_chunk + R_chunk
            if STORE_S:
                if DROP_ROWS_MASK:
                    if DROP_COLS_MASK:
                        tl.store(S_ptr_row_block + cols_off[None, :], S_chunk)
                    else:
                        tl.store(
                            S_ptr_row_block + cols_off[None, :],
                            S_chunk,
                            mask=cols_mask[None, :],
                        )
                else:
                    tl.store(
                        S_ptr_row_block + cols_off[None, :], S_chunk, mask=block_mask
                    )

            S_chunk_f32 = S_chunk.to(tl.float32)
            var_acc += tl.sum(S_chunk_f32 * S_chunk_f32, axis=1)

        var = var_acc / n_cols
        rstd_vec = tl.rsqrt(var + eps)
        if STORE_RSTD:
            if DROP_ROWS_MASK:
                tl.store(RSTD_ptr + rows_off * RSTD_row_stride, rstd_vec)
            else:
                tl.store(
                    RSTD_ptr + rows_off * RSTD_row_stride, rstd_vec, mask=rows_mask
                )

        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            cols_off = col_offset + tl.arange(0, BLOCK_SIZE_N)

            if DROP_ROWS_MASK:
                if DROP_COLS_MASK:
                    W_chunk = tl.load(W_ptr + cols_off)
                    if STORE_S:
                        S_chunk = tl.load(S_ptr_row_block + cols_off[None, :])
                    else:
                        X_chunk = tl.load(X_ptr_row_block + cols_off[None, :])
                        R_chunk = tl.load(R_ptr_row_block + cols_off[None, :])
                        S_chunk = X_chunk + R_chunk
                else:
                    cols_mask = cols_off < n_cols
                    W_chunk = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
                    if STORE_S:
                        S_chunk = tl.load(
                            S_ptr_row_block + cols_off[None, :],
                            mask=cols_mask[None, :],
                            other=0.0,
                        )
                    else:
                        X_chunk = tl.load(
                            X_ptr_row_block + cols_off[None, :],
                            mask=cols_mask[None, :],
                            other=0.0,
                        )
                        R_chunk = tl.load(
                            R_ptr_row_block + cols_off[None, :],
                            mask=cols_mask[None, :],
                            other=0.0,
                        )
                        S_chunk = X_chunk + R_chunk
            else:
                if DROP_COLS_MASK:
                    block_mask = rows_mask[:, None]
                    W_chunk = tl.load(W_ptr + cols_off)
                else:
                    cols_mask = cols_off < n_cols
                    block_mask = rows_mask[:, None] & cols_mask[None, :]
                    W_chunk = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)

                if STORE_S:
                    S_chunk = tl.load(
                        S_ptr_row_block + cols_off[None, :], mask=block_mask, other=0.0
                    )
                else:
                    X_chunk = tl.load(
                        X_ptr_row_block + cols_off[None, :], mask=block_mask, other=0.0
                    )
                    R_chunk = tl.load(
                        R_ptr_row_block + cols_off[None, :], mask=block_mask, other=0.0
                    )
                    S_chunk = X_chunk + R_chunk

            if casting_mode == _CASTING_MODE_GEMMA:
                S_chunk = S_chunk.to(tl.float32)
                W_chunk = W_chunk.to(tl.float32)
            elif casting_mode == _CASTING_MODE_LLAMA:
                S_chunk = S_chunk.to(tl.float32)

            if casting_mode == _CASTING_MODE_LLAMA:
                if STORE_S:
                    normed_S_chunk = (S_chunk * rstd_vec[:, None]).to(
                        S_ptr.dtype.element_ty
                    )
                else:
                    normed_S_chunk = (S_chunk * rstd_vec[:, None]).to(
                        Y_ptr.dtype.element_ty
                    )
            else:
                normed_S_chunk = S_chunk * rstd_vec[:, None]

            Y_chunk = normed_S_chunk * (W_chunk[None, :] + offset)

            if casting_mode == _CASTING_MODE_GEMMA:
                if STORE_S:
                    Y_chunk = Y_chunk.to(S_ptr.dtype.element_ty)
                else:
                    Y_chunk = Y_chunk.to(Y_ptr.dtype.element_ty)

            if DROP_ROWS_MASK:
                if DROP_COLS_MASK:
                    tl.store(Y_ptr_row_block + cols_off[None, :], Y_chunk)
                else:
                    tl.store(
                        Y_ptr_row_block + cols_off[None, :],
                        Y_chunk,
                        mask=cols_mask[None, :],
                    )
            else:
                tl.store(Y_ptr_row_block + cols_off[None, :], Y_chunk, mask=block_mask)


@libentry()
@triton.jit
def _fused_add_rmsnorm_fwd_single_pass_kernel(
    Y_ptr,
    Y_row_stride,
    S_ptr,
    S_row_stride,
    X_ptr,
    X_row_stride,
    R_ptr,
    R_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,
    STORE_S: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    DROP_COLS_MASK: tl.constexpr,
    DROP_ROWS_MASK: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    cols_off = tl.arange(0, BLOCK_SIZE_N)
    if DROP_COLS_MASK:
        W_chunk = tl.load(W_ptr + cols_off)
    else:
        cols_mask = cols_off < n_cols
        W_chunk = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
    if casting_mode == _CASTING_MODE_GEMMA:
        W_chunk = W_chunk.to(tl.float32)
    W_eff = W_chunk + offset
    inv_cols = 1.0 / n_cols

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        rows_off = block_start_row + tl.arange(0, BLOCK_SIZE_M)

        X_ptr_row_block = X_ptr + rows_off[:, None] * X_row_stride
        R_ptr_row_block = R_ptr + rows_off[:, None] * R_row_stride
        S_ptr_row_block = S_ptr + rows_off[:, None] * S_row_stride
        Y_ptr_row_block = Y_ptr + rows_off[:, None] * Y_row_stride

        if DROP_ROWS_MASK:
            if DROP_COLS_MASK:
                X_chunk = tl.load(X_ptr_row_block + cols_off[None, :])
                R_chunk = tl.load(R_ptr_row_block + cols_off[None, :])
            else:
                cols_mask = cols_off < n_cols
                X_chunk = tl.load(
                    X_ptr_row_block + cols_off[None, :],
                    mask=cols_mask[None, :],
                    other=0.0,
                )
                R_chunk = tl.load(
                    R_ptr_row_block + cols_off[None, :],
                    mask=cols_mask[None, :],
                    other=0.0,
                )
        else:
            rows_mask = rows_off < n_rows
            if DROP_COLS_MASK:
                block_mask = rows_mask[:, None]
            else:
                cols_mask = cols_off < n_cols
                block_mask = rows_mask[:, None] & cols_mask[None, :]
            X_chunk = tl.load(
                X_ptr_row_block + cols_off[None, :], mask=block_mask, other=0.0
            )
            R_chunk = tl.load(
                R_ptr_row_block + cols_off[None, :], mask=block_mask, other=0.0
            )

        S_chunk = X_chunk + R_chunk

        if STORE_S:
            if DROP_ROWS_MASK:
                if DROP_COLS_MASK:
                    tl.store(S_ptr_row_block + cols_off[None, :], S_chunk)
                else:
                    tl.store(
                        S_ptr_row_block + cols_off[None, :],
                        S_chunk,
                        mask=cols_mask[None, :],
                    )
            else:
                tl.store(S_ptr_row_block + cols_off[None, :], S_chunk, mask=block_mask)

        S_chunk_f32 = S_chunk.to(tl.float32)
        var = tl.sum(S_chunk_f32 * S_chunk_f32, axis=1) * inv_cols
        rstd_vec = tl.rsqrt(var + eps)

        if STORE_RSTD:
            if DROP_ROWS_MASK:
                tl.store(RSTD_ptr + rows_off * RSTD_row_stride, rstd_vec)
            else:
                tl.store(
                    RSTD_ptr + rows_off * RSTD_row_stride, rstd_vec, mask=rows_mask
                )

        if casting_mode == _CASTING_MODE_GEMMA or casting_mode == _CASTING_MODE_LLAMA:
            S_norm_in = S_chunk_f32
        else:
            S_norm_in = S_chunk

        if casting_mode == _CASTING_MODE_LLAMA:
            if STORE_S:
                normed_S_chunk = (S_norm_in * rstd_vec[:, None]).to(
                    S_ptr.dtype.element_ty
                )
            else:
                normed_S_chunk = (S_norm_in * rstd_vec[:, None]).to(
                    Y_ptr.dtype.element_ty
                )
        else:
            normed_S_chunk = S_norm_in * rstd_vec[:, None]

        Y_chunk = normed_S_chunk * W_eff[None, :]

        if casting_mode == _CASTING_MODE_GEMMA:
            if STORE_S:
                Y_chunk = Y_chunk.to(S_ptr.dtype.element_ty)
            else:
                Y_chunk = Y_chunk.to(Y_ptr.dtype.element_ty)

        if DROP_ROWS_MASK:
            if DROP_COLS_MASK:
                tl.store(Y_ptr_row_block + cols_off[None, :], Y_chunk)
            else:
                tl.store(
                    Y_ptr_row_block + cols_off[None, :],
                    Y_chunk,
                    mask=cols_mask[None, :],
                )
        else:
            tl.store(Y_ptr_row_block + cols_off[None, :], Y_chunk, mask=block_mask)


# -----------------------------------------------------------------------------
# Training & mixed-precision M16P2/VDN forward & backward kernels
# -----------------------------------------------------------------------------


@libentry()
@triton.jit
def _residual_add_rmsnorm_train_fwd_single_kernel(
    Y_ptr,
    Y_row_stride,
    S_ptr,
    S_row_stride,
    X_ptr,
    X_row_stride,
    R_ptr,
    R_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols,
    eps,
    S_dtype: tl.constexpr,
    Y_dtype: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    WEIGHT_BF16: tl.constexpr,
    UNMASK_COLS: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    cols_off = tl.arange(0, BLOCK_SIZE_N)
    if UNMASK_COLS:
        w_raw = tl.load(W_ptr + cols_off)
    else:
        cols_mask = cols_off < n_cols
        w_raw = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
    if WEIGHT_BF16:
        w_raw = w_raw.to(tl.bfloat16)
    w_f32 = w_raw.to(tl.float32)
    inv_cols = 1.0 / n_cols

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        rows_off = block_start_row + tl.arange(0, BLOCK_SIZE_M)
        rows_mask = rows_off < n_rows
        block_mask = rows_mask[:, None] if UNMASK_COLS else (rows_mask[:, None] & (cols_off[None, :] < n_cols))

        x_f32 = tl.load(
            X_ptr + rows_off[:, None] * X_row_stride + cols_off[None, :],
            mask=block_mask,
            other=0.0,
        ).to(tl.float32)
        r_f32 = tl.load(
            R_ptr + rows_off[:, None] * R_row_stride + cols_off[None, :],
            mask=block_mask,
            other=0.0,
        ).to(tl.float32)

        s_stored = (r_f32 + x_f32).to(S_dtype)
        tl.store(
            S_ptr + rows_off[:, None] * S_row_stride + cols_off[None, :],
            s_stored,
            mask=block_mask,
        )

        s_f32 = s_stored.to(tl.float32)
        var_acc = tl.sum(s_f32 * s_f32, axis=1)
        var_acc = tl.where(rows_mask, var_acc, 0.0)
        rstd_vec = tl.rsqrt(var_acc * inv_cols + eps)
        if STORE_RSTD:
            tl.store(RSTD_ptr + rows_off * RSTD_row_stride, rstd_vec, mask=rows_mask)

        y_f32 = (s_f32 * rstd_vec[:, None]) * w_f32[None, :]
        tl.store(
            Y_ptr + rows_off[:, None] * Y_row_stride + cols_off[None, :],
            y_f32.to(Y_dtype),
            mask=block_mask,
        )


@libentry()
@triton.jit
def _residual_add_rmsnorm_train_fwd_loop_kernel(
    Y_ptr,
    Y_row_stride,
    S_ptr,
    S_row_stride,
    X_ptr,
    X_row_stride,
    R_ptr,
    R_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols,
    eps,
    S_dtype: tl.constexpr,
    Y_dtype: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    WEIGHT_BF16: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        rows_off = block_start_row + tl.arange(0, BLOCK_SIZE_M)
        rows_mask = rows_off < n_rows

        X_row_base = X_ptr + rows_off[:, None] * X_row_stride
        R_row_base = R_ptr + rows_off[:, None] * R_row_stride
        S_row_base = S_ptr + rows_off[:, None] * S_row_stride
        Y_row_base = Y_ptr + rows_off[:, None] * Y_row_stride

        var_acc = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            cols_off = col_offset + tl.arange(0, BLOCK_SIZE_N)
            cols_mask = cols_off < n_cols
            block_mask = rows_mask[:, None] & cols_mask[None, :]

            x_f32 = tl.load(X_row_base + cols_off[None, :], mask=block_mask, other=0.0).to(tl.float32)
            r_f32 = tl.load(R_row_base + cols_off[None, :], mask=block_mask, other=0.0).to(tl.float32)
            s_stored = (r_f32 + x_f32).to(S_dtype)
            tl.store(S_row_base + cols_off[None, :], s_stored, mask=block_mask)

            s_f32 = s_stored.to(tl.float32)
            var_acc += tl.sum(s_f32 * s_f32, axis=1)

        var_acc = tl.where(rows_mask, var_acc, 0.0)
        rstd_vec = tl.rsqrt(var_acc / n_cols + eps)
        if STORE_RSTD:
            tl.store(RSTD_ptr + rows_off * RSTD_row_stride, rstd_vec, mask=rows_mask)

        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            cols_off = col_offset + tl.arange(0, BLOCK_SIZE_N)
            cols_mask = cols_off < n_cols
            block_mask = rows_mask[:, None] & cols_mask[None, :]

            s_f32 = tl.load(S_row_base + cols_off[None, :], mask=block_mask, other=0.0).to(tl.float32)
            w_raw = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
            if WEIGHT_BF16:
                w_raw = w_raw.to(tl.bfloat16)
            w_f32 = w_raw.to(tl.float32)

            y_f32 = (s_f32 * rstd_vec[:, None]) * w_f32[None, :]
            tl.store(Y_row_base + cols_off[None, :], y_f32.to(Y_dtype), mask=block_mask)


@libentry()
@triton.jit
def _residual_add_rmsnorm_bwd_small_kernel(
    dY_ptr,
    dY_row_stride,
    dS_out_ptr,
    dS_out_row_stride,
    dR_ptr,
    dR_row_stride,
    dX_ptr,
    dX_row_stride,
    S_ptr,
    S_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    dW_ptr,
    dW_row_stride,
    n_rows,
    n_cols,
    S_dtype: tl.constexpr,
    X_dtype: tl.constexpr,
    HAS_DS_OUT: tl.constexpr,
    WRITE_DX: tl.constexpr,
    WEIGHT_BF16: tl.constexpr,
    UNMASK_COLS: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    dW_acc = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    cols_off = tl.arange(0, BLOCK_SIZE_N)

    if UNMASK_COLS:
        w_raw = tl.load(W_ptr + cols_off)
    else:
        cols_mask = cols_off < n_cols
        w_raw = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
    if WEIGHT_BF16:
        w_raw = w_raw.to(tl.bfloat16)
    w_f32 = w_raw.to(tl.float32)
    inv_cols = 1.0 / n_cols

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        rows_off = block_start_row + tl.arange(0, BLOCK_SIZE_M)
        rows_mask = rows_off < n_rows
        block_mask = rows_mask[:, None] if UNMASK_COLS else (rows_mask[:, None] & (cols_off[None, :] < n_cols))

        dy_f32 = tl.load(
            dY_ptr + rows_off[:, None] * dY_row_stride + cols_off[None, :],
            mask=block_mask,
            other=0.0,
        ).to(tl.float32)
        s_f32 = tl.load(
            S_ptr + rows_off[:, None] * S_row_stride + cols_off[None, :],
            mask=block_mask,
            other=0.0,
        ).to(tl.float32)
        rstd_vec = tl.load(RSTD_ptr + rows_off * RSTD_row_stride, mask=rows_mask, other=0.0)

        normed_s = s_f32 * rstd_vec[:, None]
        m_block = dy_f32 * w_f32[None, :]
        dW_acc += tl.sum(dy_f32 * normed_s, axis=0)

        dot_product_vec = tl.sum(m_block * s_f32, axis=1)
        c2 = (-inv_cols) * (rstd_vec * rstd_vec * rstd_vec * dot_product_vec)
        grad_s = rstd_vec[:, None] * m_block + c2[:, None] * s_f32

        if HAS_DS_OUT:
            ds_out_f32 = tl.load(
                dS_out_ptr + rows_off[:, None] * dS_out_row_stride + cols_off[None, :],
                mask=block_mask,
                other=0.0,
            ).to(tl.float32)
            grad_s = grad_s + ds_out_f32

        d_res = grad_s.to(S_dtype)
        tl.store(
            dR_ptr + rows_off[:, None] * dR_row_stride + cols_off[None, :],
            d_res,
            mask=block_mask,
        )
        if WRITE_DX:
            tl.store(
                dX_ptr + rows_off[:, None] * dX_row_stride + cols_off[None, :],
                d_res.to(X_dtype),
                mask=block_mask,
            )

    dW_ptr_prog = dW_ptr + pid * dW_row_stride + cols_off
    out_dw = dW_acc.to(dW_ptr.dtype.element_ty)
    if UNMASK_COLS:
        tl.store(dW_ptr_prog, out_dw)
    else:
        tl.store(dW_ptr_prog, out_dw, mask=cols_off < n_cols)


@libentry()
@triton.jit
def _residual_add_rmsnorm_bwd_large_kernel(
    dY_ptr,
    dY_row_stride,
    dS_out_ptr,
    dS_out_row_stride,
    dR_ptr,
    dR_row_stride,
    dX_ptr,
    dX_row_stride,
    S_ptr,
    S_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    dW_ptr,
    dW_row_stride,
    n_rows,
    n_cols,
    S_dtype: tl.constexpr,
    X_dtype: tl.constexpr,
    HAS_DS_OUT: tl.constexpr,
    WRITE_DX: tl.constexpr,
    WEIGHT_BF16: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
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

            dy_f32 = tl.load(
                dY_ptr + rows_off[:, None] * dY_row_stride + cols_off[None, :],
                mask=block_mask,
                other=0.0,
            ).to(tl.float32)
            s_f32 = tl.load(
                S_ptr + rows_off[:, None] * S_row_stride + cols_off[None, :],
                mask=block_mask,
                other=0.0,
            ).to(tl.float32)
            w_raw = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
            if WEIGHT_BF16:
                w_raw = w_raw.to(tl.bfloat16)
            m_chunk = dy_f32 * w_raw.to(tl.float32)[None, :]
            dot_product_acc += tl.sum(m_chunk * s_f32, axis=1)

        rstd_sq = rstd_vec * rstd_vec
        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            cols_off = col_offset + tl.arange(0, BLOCK_SIZE_N)
            cols_mask = cols_off < n_cols
            block_mask = rows_mask[:, None] & cols_mask[None, :]

            dy_f32 = tl.load(
                dY_ptr + rows_off[:, None] * dY_row_stride + cols_off[None, :],
                mask=block_mask,
                other=0.0,
            ).to(tl.float32)
            s_f32 = tl.load(
                S_ptr + rows_off[:, None] * S_row_stride + cols_off[None, :],
                mask=block_mask,
                other=0.0,
            ).to(tl.float32)
            w_raw = tl.load(W_ptr + cols_off, mask=cols_mask, other=0.0)
            if WEIGHT_BF16:
                w_raw = w_raw.to(tl.bfloat16)
            w_f32 = w_raw.to(tl.float32)

            normed_s = s_f32 * rstd_vec[:, None]
            m_chunk = dy_f32 * w_f32[None, :]
            dW_chunk_sum = tl.sum(dy_f32 * normed_s, axis=0)

            term1 = rstd_vec[:, None] * m_chunk
            term2 = -(1.0 / n_cols) * rstd_sq[:, None] * rstd_vec[:, None] * dot_product_acc[:, None] * s_f32
            grad_s = term1 + term2

            if HAS_DS_OUT:
                ds_out_f32 = tl.load(
                    dS_out_ptr + rows_off[:, None] * dS_out_row_stride + cols_off[None, :],
                    mask=block_mask,
                    other=0.0,
                ).to(tl.float32)
                grad_s = grad_s + ds_out_f32

            d_res = grad_s.to(S_dtype)
            tl.store(
                dR_ptr + rows_off[:, None] * dR_row_stride + cols_off[None, :],
                d_res,
                mask=block_mask,
            )
            if WRITE_DX:
                tl.store(
                    dX_ptr + rows_off[:, None] * dX_row_stride + cols_off[None, :],
                    d_res.to(X_dtype),
                    mask=block_mask,
                )

            partial_ptr = dW_ptr + pid * dW_row_stride + cols_off
            dW_existing = tl.load(partial_ptr, mask=cols_mask & (row_task_id != pid), other=0.0)
            tl.store(partial_ptr, dW_existing + dW_chunk_sum, mask=cols_mask)


@libentry()
@triton.jit
def _residual_add_rmsnorm_reduce_dw_kernel(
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
    tl.store(dW_ptr + cols, tl.sum(values, axis=0), mask=cols < n_cols)


# -----------------------------------------------------------------------------
# Host launcher helpers & custom ops
# -----------------------------------------------------------------------------


def fused_add_rmsnorm_infer_impl(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    add_mode: str = "pre",
    eps: float = 1e-6,
    offset: float = 0.0,
    casting_mode: str = "llama",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if add_mode not in ("pre", "post"):
        raise ValueError(f"Invalid add_mode: {add_mode}. Must be 'pre' or 'post'.")
    shape = hidden_states.shape
    dim = shape[-1]
    hidden_states_2d = hidden_states.reshape(-1, dim)
    residual_2d = residual.reshape(-1, dim)
    n_rows, n_cols = hidden_states_2d.shape

    Y = torch.empty_like(hidden_states_2d)
    S = Y if add_mode == "post" else torch.empty_like(hidden_states_2d)
    if n_rows == 0:
        return Y.reshape(*shape), S.reshape(*shape)

    str_to_casting_mode = {"llama": 0, "gemma": 1, "none": -1}
    _casting_mode = str_to_casting_mode[casting_mode]

    elem_b = max(hidden_states_2d.element_size(), residual_2d.element_size())
    max_single = 4096 if elem_b <= 2 else 2048

    if n_cols <= max_single:
        block_n = align(hidden_states_2d, n_cols, VEC_ALIGN_BYTES)
        block_m, mb, ef = _select_add_fwd_config(n_rows, n_cols, elem_b)
        num_row_tasks = ceil_div(n_rows, block_m)
        grid = (max(1, min(_num_vectorcores(), num_row_tasks)),)
        _fused_add_rmsnorm_fwd_single_pass_kernel[grid](
            Y,
            Y.stride(0),
            S,
            S.stride(0),
            hidden_states_2d,
            hidden_states_2d.stride(0),
            residual_2d,
            residual_2d.stride(0),
            weight,
            Y,
            1,
            n_rows,
            n_cols,
            eps,
            offset,
            casting_mode=_casting_mode,
            STORE_S=(add_mode == "pre"),
            STORE_RSTD=False,
            DROP_COLS_MASK=(n_cols == block_n),
            DROP_ROWS_MASK=(n_rows % block_m == 0),
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_M=block_m,
            multibuffer=mb,
            enable_vf_fusion=ef,
        )
    else:
        block_n = 2048 if n_cols < 8192 else align(hidden_states_2d, min(n_cols, 4096), VEC_ALIGN_BYTES)
        block_m = rms_norm_fwd_heuristics({"n_rows": n_rows, "n_cols": n_cols})
        num_row_tasks = ceil_div(n_rows, block_m)
        grid = (max(1, min(_num_vectorcores(), num_row_tasks)),)
        _fused_add_rmsnorm_fwd_kernel[grid](
            Y,
            Y.stride(0),
            S,
            S.stride(0),
            hidden_states_2d,
            hidden_states_2d.stride(0),
            residual_2d,
            residual_2d.stride(0),
            weight,
            Y,
            1,
            n_rows,
            n_cols,
            eps,
            offset,
            casting_mode=_casting_mode,
            STORE_S=(add_mode == "pre"),
            STORE_RSTD=False,
            DROP_COLS_MASK=(n_cols % block_n == 0),
            DROP_ROWS_MASK=(n_rows % block_m == 0),
            BLOCK_SIZE_N=block_n,
            sync_solver=True,
        )

    return Y.reshape(*shape), S.reshape(*shape)


def _run_residual_add_rmsnorm_fwd(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    weight_bf16: bool,
    out_dtype: torch.dtype,
    store_rstd: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    shape = residual.shape
    dim = shape[-1]
    x_2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, dim).contiguous()
    res_2d = residual if (residual.ndim == 2 and residual.is_contiguous()) else residual.reshape(-1, dim).contiguous()
    w_1d = weight if weight.is_contiguous() else weight.contiguous()
    n_rows, n_cols = res_2d.shape

    y_2d = torch.empty((n_rows, n_cols), dtype=out_dtype, device=residual.device)
    s_2d = torch.empty((n_rows, n_cols), dtype=residual.dtype, device=residual.device)
    rstd = torch.empty(n_rows, dtype=torch.float32, device=residual.device) if store_rstd else None
    if n_rows == 0:
        return y_2d.reshape(*shape), s_2d.reshape(*shape), rstd

    rstd_arg = rstd if rstd is not None else y_2d
    common_args = (
        y_2d, y_2d.stride(0), s_2d, s_2d.stride(0),
        x_2d, x_2d.stride(0), res_2d, res_2d.stride(0),
        w_1d, rstd_arg, 1, n_rows, n_cols, eps,
    )
    common_kw = dict(
        S_dtype=torch_to_triton_dtype[residual.dtype],
        Y_dtype=torch_to_triton_dtype[out_dtype],
        STORE_RSTD=store_rstd,
        WEIGHT_BF16=bool(weight_bf16 and w_1d.dtype != torch.bfloat16),
    )
    num_programs = _num_vectorcores()
    if n_cols <= COL_BLOCKING_TRAIN_FWD_THRESHOLD:
        block_n = _align_mixed_cols(n_cols)
        block_m, mb, ef = _select_add_fwd_config(n_rows, n_cols, res_2d.element_size())
        grid = (max(1, min(num_programs, ceil_div(n_rows, block_m))),)
        _residual_add_rmsnorm_train_fwd_single_kernel[grid](
            *common_args,
            **common_kw,
            UNMASK_COLS=(block_n == n_cols),
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_M=block_m,
            multibuffer=mb,
            enable_vf_fusion=ef,
        )
    else:
        grid = (max(1, min(num_programs, ceil_div(n_rows, 2))),)
        _residual_add_rmsnorm_train_fwd_loop_kernel[grid](
            *common_args, **common_kw, BLOCK_SIZE_N=2048, BLOCK_SIZE_M=2
        )

    return y_2d.reshape(*shape), s_2d.reshape(*shape), rstd


@torch.library.custom_op("mojo_npu_triton_a5::residual_add_rms_norm_fwd", mutates_args=())
def residual_add_rms_norm_fwd(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    weight_bf16: bool = False,
    out_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    resolved_out_dtype = residual.dtype if out_dtype is None else out_dtype
    y, s, rstd = _run_residual_add_rmsnorm_fwd(
        x, residual, weight, eps, weight_bf16, resolved_out_dtype, store_rstd=True
    )
    assert rstd is not None
    return y, s, rstd


@residual_add_rms_norm_fwd.register_fake
def _residual_add_rms_norm_fwd_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    weight_bf16: bool = False,
    out_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del x, weight, eps, weight_bf16
    resolved_out_dtype = residual.dtype if out_dtype is None else out_dtype
    rows = residual.numel() // residual.shape[-1]
    return (
        torch.empty(residual.shape, dtype=resolved_out_dtype, device=residual.device),
        torch.empty_like(residual, memory_format=torch.contiguous_format),
        torch.empty(rows, dtype=torch.float32, device=residual.device),
    )


def _launch_residual_add_rmsnorm_dw_reduce(partial: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
    num_partials, cols = partial.shape
    if num_partials == 1:
        return partial[0].clone() if partial.dtype == output_dtype else partial[0].to(output_dtype)
    grad_weight = torch.empty(cols, dtype=output_dtype, device=partial.device)
    block_n = min(128, max(16, triton.next_power_of_2(cols)))
    _residual_add_rmsnorm_reduce_dw_kernel[(triton.cdiv(cols, block_n),)](
        partial,
        grad_weight,
        cols,
        num_partials,
        BLOCK_PARTIALS=triton.next_power_of_2(num_partials),
        BLOCK_SIZE_N=block_n,
    )
    return grad_weight


@torch.library.custom_op("mojo_npu_triton_a5::residual_add_rms_norm_bwd_op", mutates_args=())
def residual_add_rms_norm_bwd_op(
    grad_normed: torch.Tensor,
    grad_residual: Optional[torch.Tensor],
    residual_out: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    num_programs: int,
    weight_bf16: bool = False,
    write_dx: bool = False,
    x_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = residual_out.shape
    resolved_x_dtype = residual_out.dtype if x_dtype is None else x_dtype
    grad_res = torch.empty_like(residual_out)
    grad_x = (
        torch.empty((rows, cols), dtype=resolved_x_dtype, device=residual_out.device)
        if write_dx
        else grad_res.new_empty(0, dtype=resolved_x_dtype)
    )
    has_ds_out = grad_residual is not None
    ds_ptr = grad_residual if has_ds_out else grad_normed
    dx_ptr = grad_x if write_dx else grad_res
    single_prog = cols <= COL_BLOCKING_BWD_THRESHOLD and num_programs == 1
    dw_buf = (
        torch.empty(cols, dtype=weight.dtype, device=weight.device)
        if single_prog
        else torch.empty((num_programs, cols), dtype=torch.float32, device=weight.device)
    )
    dw_stride = cols if single_prog else dw_buf.stride(0)
    common_args = (
        grad_normed, grad_normed.stride(0),
        ds_ptr, grad_residual.stride(0) if has_ds_out else 0,
        grad_res, grad_res.stride(0),
        dx_ptr, grad_x.stride(0) if write_dx else 0,
        residual_out, residual_out.stride(0),
        weight, rstd, rstd.stride(0),
        dw_buf, dw_stride,
        rows, cols,
    )
    common_kw = dict(
        S_dtype=torch_to_triton_dtype[residual_out.dtype],
        X_dtype=torch_to_triton_dtype[resolved_x_dtype],
        HAS_DS_OUT=has_ds_out,
        WRITE_DX=write_dx,
        WEIGHT_BF16=bool(weight_bf16 and weight.dtype != torch.bfloat16),
    )
    if cols <= COL_BLOCKING_BWD_THRESHOLD:
        block_n = _align_mixed_cols(cols)
        block_m, mb, ef = _select_add_bwd_config(rows, cols, residual_out.element_size())
        _residual_add_rmsnorm_bwd_small_kernel[(num_programs,)](
            *common_args,
            **common_kw,
            UNMASK_COLS=(block_n == cols),
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_M=block_m,
            multibuffer=mb,
            enable_vf_fusion=ef,
        )
    else:
        _residual_add_rmsnorm_bwd_large_kernel[(num_programs,)](
            *common_args, **common_kw, BLOCK_SIZE_N=2048, BLOCK_SIZE_M=2
        )
    grad_weight = dw_buf if single_prog else _launch_residual_add_rmsnorm_dw_reduce(dw_buf, weight.dtype)
    return grad_x, grad_res, grad_weight


@residual_add_rms_norm_bwd_op.register_fake
def _residual_add_rms_norm_bwd_op_fake(
    grad_normed: torch.Tensor,
    grad_residual: Optional[torch.Tensor],
    residual_out: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    num_programs: int,
    weight_bf16: bool = False,
    write_dx: bool = False,
    x_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del grad_normed, grad_residual, rstd, num_programs, weight_bf16
    resolved_x_dtype = residual_out.dtype if x_dtype is None else x_dtype
    grad_res = torch.empty_like(residual_out, memory_format=torch.contiguous_format)
    grad_x = (
        torch.empty(residual_out.shape, dtype=resolved_x_dtype, device=residual_out.device)
        if write_dx
        else grad_res.new_empty(0, dtype=resolved_x_dtype)
    )
    return (
        grad_x,
        grad_res,
        torch.empty(residual_out.shape[1], dtype=weight.dtype, device=weight.device),
    )


def residual_add_rms_norm_bwd(
    grad_normed: torch.Tensor,
    grad_residual: Optional[torch.Tensor],
    residual_out: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    weight_bf16: bool = False,
    x_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if grad_normed.shape != residual_out.shape:
        raise ValueError(
            f"grad_normed shape {grad_normed.shape} must match residual_out shape {residual_out.shape}."
        )
    if grad_residual is not None and grad_residual.shape != residual_out.shape:
        raise ValueError(
            f"grad_residual shape {grad_residual.shape} must match residual_out shape {residual_out.shape}."
        )

    shape = residual_out.shape
    cols = shape[-1]
    resolved_x_dtype = residual_out.dtype if x_dtype is None else x_dtype
    s_2d = residual_out.reshape(-1, cols).contiguous()
    dy_2d = grad_normed.reshape(-1, cols).contiguous()
    ds_2d = grad_residual.reshape(-1, cols).contiguous() if grad_residual is not None else None
    w_1d = weight.contiguous()
    rstd_1d = rstd.reshape(-1).contiguous()
    rows = s_2d.shape[0]
    if rows == 0:
        d_res_empty = torch.empty_like(s_2d).reshape(shape)
        d_x_empty = (
            d_res_empty
            if resolved_x_dtype == residual_out.dtype
            else torch.empty(shape, dtype=resolved_x_dtype, device=residual_out.device)
        )
        return d_x_empty, d_res_empty, torch.zeros_like(w_1d)

    num_cores = _rmsnorm_vectorcores()
    if cols <= COL_BLOCKING_BWD_THRESHOLD:
        if rows <= 32 and rows * cols <= 32768:
            num_programs = 1
        else:
            block_m, _, _ = _select_add_bwd_config(rows, cols, s_2d.element_size())
            num_programs = max(1, min(num_cores, ceil_div(rows, block_m)))
    else:
        num_programs = max(1, min(num_cores, (rows + 1) // 2))

    write_dx = resolved_x_dtype != residual_out.dtype
    d_x_2d, d_res_2d, grad_weight = residual_add_rms_norm_bwd_op(
        dy_2d, ds_2d, s_2d, w_1d, rstd_1d, num_programs, weight_bf16, write_dx, resolved_x_dtype
    )
    d_res = d_res_2d.reshape(shape)
    d_x = d_x_2d.reshape(shape) if write_dx else d_res
    return d_x, d_res, grad_weight


@torch.library.custom_op("mojo_npu_triton_a5::residual_add_rms_norm_infer", mutates_args=())
def residual_add_rms_norm_infer_fwd(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    weight_bf16: bool = False,
    out_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not weight_bf16 and out_dtype is None and x.dtype == residual.dtype:
        x_c = x if x.is_contiguous() else x.contiguous()
        r_c = residual if residual.is_contiguous() else residual.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        return fused_add_rmsnorm_infer_impl(x_c, r_c, w_c, "pre", eps)
    resolved_out_dtype = residual.dtype if out_dtype is None else out_dtype
    y, s, _ = _run_residual_add_rmsnorm_fwd(
        x, residual, weight, eps, weight_bf16, resolved_out_dtype, store_rstd=False
    )
    return y, s


@residual_add_rms_norm_infer_fwd.register_fake
def _residual_add_rms_norm_infer_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    weight_bf16: bool = False,
    out_dtype: Optional[torch.dtype] = None,
):
    del x, weight, eps, weight_bf16
    resolved_out_dtype = residual.dtype if out_dtype is None else out_dtype
    return (
        torch.empty(residual.shape, dtype=resolved_out_dtype, device=residual.device),
        torch.empty_like(residual, memory_format=torch.contiguous_format),
    )


residual_add_rms_norm_infer_fwd.supports_mixed_precision = True
