"""Ascend A2 (910B) Triton fused Q/KV RMSNorm.

Paths (dispatch in ``_fused_q_kv_rmsnorm_impl``): one program per token and
tensor below ``_SPLIT_MIN_ROWS`` rows or above ``_ROW_MAX_WIDTH``; otherwise
``RPP`` rows per program with the second grid axis picking Q or KV, so one
launch covers both tensors. ``RPP`` stays at 8: 16 exceeds the per-core UB
budget. A2 has no FP8, so ``fused_q_kv_rmsnorm_quant`` is not registered here.
"""

import torch
import triton
import triton.language as tl

_RPP = 8
_SPLIT_MIN_ROWS = 64
_NUM_WARPS = 8
# Row tiles stop compiling above this width; the native kernel (limit 8192, entry-enforced) takes over.
_ROW_MAX_WIDTH = 2048


@triton.jit
def _fused_q_kv_rmsnorm_native(
    q_ptr,
    q_out_ptr,
    q_weight_ptr,
    q_in_stride,
    q_out_stride,
    kv_ptr,
    kv_out_ptr,
    kv_weight_ptr,
    kv_in_stride,
    kv_out_stride,
    eps,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    pid_task = tl.program_id(1)
    block = tl.arange(0, BLOCK_SIZE)

    # Each grid task keeps its whole body in its own branch: merging the two
    # tensors' pointers and sizes across the branch (SSA phis) segfaults the
    # triton-ascend 3.2.2 ttir_to_linalg lowering.
    if pid_task == 0:
        mask = block < Q_SIZE
        w = tl.load(q_weight_ptr + block, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(q_ptr + token_idx * q_in_stride + block, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(x * x, axis=0) / Q_SIZE
        rrms = tl.rsqrt(variance + eps)
        y = x * rrms * w
        tl.store(q_out_ptr + token_idx * q_out_stride + block, y.to(q_out_ptr.dtype.element_ty), mask=mask)
    else:
        mask = block < KV_SIZE
        w = tl.load(kv_weight_ptr + block, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(kv_ptr + token_idx * kv_in_stride + block, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(x * x, axis=0) / KV_SIZE
        rrms = tl.rsqrt(variance + eps)
        y = x * rrms * w
        tl.store(kv_out_ptr + token_idx * kv_out_stride + block, y.to(kv_out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_tile(x_ptr, w_ptr, out_ptr, in_stride, out_stride, rows, row_mask, eps,
                  SIZE: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    col_mask = cols < SIZE
    m = row_mask[:, None] & col_mask[None, :]
    w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + rows[:, None] * in_stride + cols[None, :], mask=m, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=1) / SIZE
    rrms = tl.rsqrt(variance + eps)
    y = x * rrms[:, None] * w[None, :]
    tl.store(
        out_ptr + rows[:, None] * out_stride + cols[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=m,
    )


@triton.jit
def _rmsnorm_rows(
    qr_ptr,
    qr_weight_ptr,
    qr_out_ptr,
    qr_stride_in,
    qr_out_stride,
    kv_ptr,
    kv_weight_ptr,
    kv_out_ptr,
    kv_stride_in,
    kv_out_stride,
    num_rows,
    eps,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    RPP: tl.constexpr,
):
    # Row offsets are int64: a 32-bit pid * stride wraps past 2^31 on large prefill batches.
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * RPP + tl.arange(0, RPP)
    row_mask = rows < num_rows
    # The second grid axis selects Q or KV so one launch covers both tensors.
    if tl.program_id(1) == 0:
        _rmsnorm_tile(qr_ptr, qr_weight_ptr, qr_out_ptr, qr_stride_in, qr_out_stride, rows, row_mask, eps,
                      Q_SIZE, BLOCK_Q)
    else:
        _rmsnorm_tile(kv_ptr, kv_weight_ptr, kv_out_ptr, kv_stride_in, kv_out_stride, rows, row_mask, eps,
                      KV_SIZE, BLOCK_KV)


def _fused_q_kv_rmsnorm_impl(qr, kv, q_weight, kv_weight, eps):
    q_out = torch.empty(qr.shape, dtype=qr.dtype, device=qr.device)
    kv_out = torch.empty(kv.shape, dtype=kv.dtype, device=kv.device)
    num_tokens = qr.shape[0]
    if num_tokens == 0:
        return q_out, kv_out
    q_size = qr.shape[1]
    kv_size = kv.shape[1]
    if num_tokens < _SPLIT_MIN_ROWS or max(q_size, kv_size) > _ROW_MAX_WIDTH:
        block_size = triton.next_power_of_2(max(q_size, kv_size))
        _fused_q_kv_rmsnorm_native[(num_tokens, 2)](
            qr, q_out, q_weight, qr.stride(0), q_out.stride(0),
            kv, kv_out, kv_weight, kv.stride(0), kv_out.stride(0),
            eps,
            Q_SIZE=q_size, KV_SIZE=kv_size, BLOCK_SIZE=block_size,
            num_warps=8 if block_size >= 2048 else 4,
        )
        return q_out, kv_out
    _rmsnorm_rows[(triton.cdiv(num_tokens, _RPP), 2)](
        qr, q_weight, q_out, qr.stride(0), q_out.stride(0),
        kv, kv_weight, kv_out, kv.stride(0), kv_out.stride(0),
        num_tokens, eps,
        Q_SIZE=q_size, KV_SIZE=kv_size,
        BLOCK_Q=triton.next_power_of_2(q_size), BLOCK_KV=triton.next_power_of_2(kv_size),
        RPP=_RPP, num_warps=_NUM_WARPS,
    )
    return q_out, kv_out


@torch.library.custom_op("mojo_npu_triton_a2::fused_q_kv_rmsnorm_fwd", mutates_args=())
def fused_q_kv_rmsnorm_fwd(
    qr: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Kernels index through the row strides, so row-major views pass through unchanged.
    return _fused_q_kv_rmsnorm_impl(qr, kv, q_weight, kv_weight, eps)


@fused_q_kv_rmsnorm_fwd.register_fake
def _fused_q_kv_rmsnorm_fake(qr, kv, q_weight, kv_weight, eps):
    return torch.empty_like(qr, memory_format=torch.contiguous_format), torch.empty_like(
        kv, memory_format=torch.contiguous_format
    )
