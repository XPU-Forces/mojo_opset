# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# Forward kernel from flash-linear-attention fla/modules/causal_conv1d/ops.py,
# launched as a persistent loop over the NPU vector cores.

from typing import Optional

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._triton_utils import input_guard
from mojo_opset.kernels._triton_utils import prepare_chunk_indices

MAX_CHUNK_SIZE = 8
MAX_ALIGNED_CHUNK_SIZE = 64


@triton.autotune(configs=[triton.Config({"BD": BD}) for BD in (64, 128)], key=["T", "D", "W", "BT"])
@triton.jit
def causal_conv1d_fwd_kernel(
    x,
    y,
    weight,
    bias,
    residual,
    cu_seqlens,
    initial_state,
    chunk_indices,
    T,
    stride_x_n,
    stride_x_t,
    stride_x_d,
    D: tl.constexpr,
    W: tl.constexpr,
    BT: tl.constexpr,
    BW: tl.constexpr,
    BD: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NUM_CHKS: tl.int32,
):
    NUM_BLKS_D = tl.cdiv(D, BD)
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    total_tasks = NUM_BLKS_D * NUM_CHKS

    for task_id in range(pid, total_tasks, num_programs):
        i_d = task_id % NUM_BLKS_D
        i_chk = task_id // NUM_BLKS_D

        if IS_VARLEN:
            idx_ptr = chunk_indices + i_chk * 2
            i_n = tl.load(idx_ptr).to(tl.int32)
            i_t = tl.load(idx_ptr + 1).to(tl.int32)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            # A new name keeps T out of the loop-carried set when its type changes.
            T_len = eos - bos
            p_x = x + bos * stride_x_t
        else:
            NT_per_seq = tl.cdiv(T, BT)
            i_b = i_chk // NT_per_seq
            i_t = i_chk % NT_per_seq
            i_n = i_b
            bos = (i_b * T).to(tl.int64)
            T_len = T
            p_x = x + tl.cast(i_b, tl.int64) * stride_x_n

        o_d = i_d * BD + tl.arange(0, BD)
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        o_w = tl.arange(0, BW) + W - BW
        m_d = o_d < D
        m_w = o_w >= 0
        m_y = (o_t < T_len)[:, None] & m_d[None, :]

        # [BD, BW]
        b_w = tl.load(weight + o_d[:, None] * W + o_w, mask=m_d[:, None] & m_w, other=0).to(tl.float32)

        b_y = tl.zeros((BT, BD), dtype=tl.float32)
        if not USE_INITIAL_STATE:
            for i_w in tl.static_range(-W + 1, 1):
                o_x = o_t + i_w
                p_yi = p_x + o_x[:, None] * stride_x_t + o_d[None, :] * stride_x_d
                # [BT, BD]
                b_yi = tl.load(p_yi, mask=((o_x >= 0) & (o_x < T_len))[:, None] & m_d[None, :], other=0.0).to(tl.float32)
                b_yi *= tl.sum(b_w * (o_w == (i_w + W - 1)), 1)
                b_y += b_yi
        elif i_t * BT >= W:
            # separate branches avoid a Triton compiler issue.
            for i_w in tl.static_range(-W + 1, 1):
                o_x = o_t + i_w
                p_yi = p_x + o_x[:, None] * stride_x_t + o_d[None, :] * stride_x_d
                # [BT, BD]
                b_yi = tl.load(p_yi, mask=((o_x >= 0) & (o_x < T_len))[:, None] & m_d[None, :], other=0.0).to(tl.float32)
                b_yi *= tl.sum(b_w * (o_w == (i_w + W - 1)), 1)
                b_y += b_yi
        else:
            for i_w in tl.static_range(-W + 1, 1):
                o_x = o_t + i_w
                m_x = ((o_x >= 0) & (o_x < T_len))[:, None] & m_d
                m_c = ((o_x + W >= 0) & (o_x < 0))[:, None] & m_d

                b_yi = tl.load(p_x + o_x[:, None] * stride_x_t + o_d * stride_x_d, mask=m_x, other=0).to(tl.float32)

                b_yi += tl.load(initial_state + i_n * D * W + o_d * W + (o_x + W)[:, None], mask=m_c, other=0).to(
                    tl.float32
                )

                b_yi *= tl.sum(b_w * (o_w == (i_w + W - 1)), 1)
                b_y += b_yi

        if HAS_BIAS:
            b_y += tl.load(bias + o_d, mask=m_d).to(tl.float32)

        if ACTIVATION == "swish" or ACTIVATION == "silu":
            b_y = b_y * tl.sigmoid(b_y)

        if HAS_RESIDUAL:
            p_residual = residual + bos * D + o_t[:, None] * D + o_d[None, :]
            b_residual = tl.load(p_residual, mask=m_y, other=0.0)
            b_y += b_residual

        p_y = y + bos * D + o_t[:, None] * D + o_d[None, :]
        tl.store(p_y, tl.cast(b_y, dtype=p_y.dtype.element_ty, fp_downcast_rounding="rtne"), mask=m_y)


@input_guard(make_contiguous=True, auto_to_device=True)
def causal_conv1d_fwd_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    initial_state: Optional[torch.Tensor],
    activation: Optional[str],
    cu_seqlens: Optional[torch.Tensor],
) -> torch.Tensor:
    B, T, D = x.shape
    W = weight.shape[1]

    num_cores = get_num_cores()
    BT = min(MAX_CHUNK_SIZE, triton.next_power_of_2(triton.cdiv(max(16, B * T), num_cores)))
    if (
        cu_seqlens is None
        and initial_state is None
        and T >= 16
        and D % 128 == 0
        and W in (3, 4)
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == x.dtype
        and (bias is None or bias.dtype == x.dtype)
        and (residual is None or residual.dtype == x.dtype)
    ):
        # More tokens per task amortize indexing and repeated weight loads. Keep
        # enough tasks for the vector cores even with the widest BD (128).
        for block_t in (MAX_ALIGNED_CHUNK_SIZE, 32, 16):
            if block_t <= T and B * triton.cdiv(T, block_t) * (D // 128) >= num_cores:
                BT = block_t
                break
    if initial_state is not None:
        # BT=1 with a state and a non-power-of-two width fails in the BiShengIR regbase pipeline.
        BT = max(BT, 2)

    if cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        NUM_CHKS = len(chunk_indices)
    else:
        chunk_indices = None
        NUM_CHKS = triton.cdiv(T, BT) * B

    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    if NUM_CHKS == 0:
        return y

    causal_conv1d_fwd_kernel[(num_cores,)](
        x=x,
        y=y,
        weight=weight,
        bias=bias,
        residual=residual,
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
        chunk_indices=chunk_indices,
        T=T,
        stride_x_n=x.stride(0),
        stride_x_t=x.stride(1),
        stride_x_d=x.stride(2),
        D=D,
        W=W,
        BT=BT,
        BW=triton.next_power_of_2(W),
        ACTIVATION=activation,
        HAS_BIAS=bias is not None,
        HAS_RESIDUAL=residual is not None,
        USE_INITIAL_STATE=initial_state is not None,
        IS_VARLEN=cu_seqlens is not None,
        NUM_CHKS=NUM_CHKS,
    )
    return y


@torch.library.custom_op("mojo_npu_triton_a2::causal_conv1d_fwd", mutates_args=())
def causal_conv1d_fwd_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    initial_state: Optional[torch.Tensor],
    activation: Optional[str],
    cu_seqlens: Optional[torch.Tensor],
) -> torch.Tensor:
    return causal_conv1d_fwd_impl(x, weight, bias, residual, initial_state, activation, cu_seqlens)


@causal_conv1d_fwd_forward.register_fake
def _causal_conv1d_fwd_fake(x, weight, bias, residual, initial_state, activation, cu_seqlens):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def causal_conv1d_fwd_fwd(x, weight, bias, residual, initial_state, activation, cu_seqlens):
    return causal_conv1d_fwd_forward(x, weight, bias, residual, initial_state, activation, cu_seqlens)
