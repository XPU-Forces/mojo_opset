# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for Ascend NPU by the mojo_opset contributors.
"""MoE finalize routing: gather routes, add residual/bias, scale and reduce."""

from typing import Optional

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_triton_utils import libentry

# Whole-row tile cap. A5 has a 256KB Unified Buffer. The accumulator is FP32,
# so a 4-byte input halves the tile budget (4096 BF16/FP16 elements but 2048
# FP32). A2 scales every cap down for its 192KB buffer.
_MOE_FINALIZE_BLOCK_H_A5 = {2: 4096, 4: 2048}
_MOE_FINALIZE_MIN_BLOCK_H = 16
_MOE_FINALIZE_TASKS_PER_CORE = 2
# Model Top-K is 8-10. Specializing it lets the compiler unroll the route loop
# and overlap the independent index loads; beyond this threshold the code size
# grows without bound, so larger Top-K uses the dynamic loop.
_MOE_FINALIZE_STATIC_TOPK = 32


def _next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _hidden_block(num_tokens: int, hidden_size: int, num_cores: int, max_block: int) -> int:
    """Choose a power-of-two hidden tile that fills the vector cores."""
    if num_tokens <= 0 or hidden_size <= 0:
        return 1
    wanted_tasks = _MOE_FINALIZE_TASKS_PER_CORE * num_cores
    wanted_blocks = max(1, (wanted_tasks + num_tokens - 1) // num_tokens)
    min_blocks_by_width = (hidden_size + _MOE_FINALIZE_MIN_BLOCK_H - 1) // _MOE_FINALIZE_MIN_BLOCK_H
    wanted_blocks = min(wanted_blocks, min_blocks_by_width)
    block = _next_power_of_two((hidden_size + wanted_blocks - 1) // wanted_blocks)
    return max(_MOE_FINALIZE_MIN_BLOCK_H, min(block, max_block))


@triton.jit
def _finalize_route(
    expanded_ptr,
    row_idx_ptr,
    bias_ptr,
    scales_ptr,
    expert_idx_ptr,
    x_ptr,
    alpha1_ptr,
    alpha2_ptr,
    v_ptr,
    expanded_stride_row,
    expanded_stride_h,
    row_idx_stride,
    scales_stride_r,
    scales_stride_k,
    expert_stride_r,
    expert_stride_k,
    bias_stride_e,
    bias_stride_h,
    x_stride_r,
    x_stride_h,
    alpha1_stride_e,
    alpha1_stride_h,
    alpha2_stride_e,
    alpha2_stride_h,
    v_stride_e,
    v_stride_h,
    num_expanded_rows,
    num_rows,
    num_experts,
    token_idx,
    route_k,
    topk,
    offsets,
    col_mask,
    zero_start,
    zero_end,
    copy_start,
    copy_end,
    const_start,
    const_end,
    const_rows,
    HAS_BIAS: tl.constexpr,
    HAS_SCALES: tl.constexpr,
    HAS_SPECIAL: tl.constexpr,
    HAS_CONST: tl.constexpr,
    HAS_EXPERT: tl.constexpr,
    COL_MAJOR: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Return one route's contribution for one (token, hidden-block) tile."""
    if COL_MAJOR:
        route_pos = route_k * num_rows.to(tl.int64) + token_idx
    else:
        route_pos = token_idx * topk + route_k
    idx = tl.load(row_idx_ptr + route_pos * row_idx_stride)
    valid = (idx >= 0) & (idx < num_expanded_rows)

    if HAS_EXPERT:
        expert = tl.load(expert_idx_ptr + token_idx * expert_stride_r + route_k * expert_stride_k)
    else:
        expert = -1

    if HAS_BIAS:
        valid = valid & (expert >= 0) & (expert < num_experts)

    values = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if HAS_SPECIAL:
        in_zero = (expert >= zero_start) & (expert < zero_end)
        in_copy = (expert >= copy_start) & (expert < copy_end)
        in_const = (expert >= const_start) & (expert < const_end)
        valid = valid & ~in_zero
        gather_valid = valid & ~in_copy & ~in_const
    else:
        in_copy = False
        in_const = False
        gather_valid = valid

    safe_idx = tl.minimum(tl.maximum(idx, 0), tl.maximum(num_expanded_rows - 1, 0))
    values += tl.load(
        expanded_ptr + safe_idx.to(tl.int64) * expanded_stride_row + offsets * expanded_stride_h,
        mask=col_mask & gather_valid,
        other=0.0,
    ).to(tl.float32)

    if HAS_SPECIAL:
        special_mask = col_mask & valid & (in_copy | in_const)
        x_row = tl.load(
            x_ptr + token_idx * x_stride_r + offsets * x_stride_h,
            mask=special_mask,
            other=0.0,
        ).to(tl.float32)
        values += tl.where(in_copy, x_row, 0.0)

        if HAS_CONST:
            local = expert - const_start
            const_mask = special_mask & in_const & (local >= 0) & (local < const_rows)
            safe_local = tl.minimum(tl.maximum(local, 0), tl.maximum(const_rows - 1, 0))
            alpha1 = tl.load(
                alpha1_ptr + safe_local.to(tl.int64) * alpha1_stride_e + offsets * alpha1_stride_h,
                mask=const_mask,
                other=0.0,
            ).to(tl.float32)
            alpha2 = tl.load(
                alpha2_ptr + safe_local.to(tl.int64) * alpha2_stride_e + offsets * alpha2_stride_h,
                mask=const_mask,
                other=0.0,
            ).to(tl.float32)
            v_row = tl.load(
                v_ptr + safe_local.to(tl.int64) * v_stride_e + offsets * v_stride_h,
                mask=const_mask,
                other=0.0,
            ).to(tl.float32)
            values += tl.where(in_const, alpha1 * x_row + alpha2 * v_row, 0.0)

    if HAS_BIAS:
        safe_expert = tl.minimum(tl.maximum(expert, 0), tl.maximum(num_experts - 1, 0))
        bias = tl.load(
            bias_ptr + safe_expert.to(tl.int64) * bias_stride_e + offsets * bias_stride_h,
            mask=col_mask & valid,
            other=0.0,
        ).to(tl.float32)
        values += bias

    if HAS_SCALES:
        scale = tl.load(scales_ptr + token_idx * scales_stride_r + route_k * scales_stride_k).to(tl.float32)
    else:
        scale = 1.0
    return tl.where(valid, values * scale, 0.0)


@triton.jit
def _common_route(
    expanded_ptr,
    row_idx_ptr,
    scales_ptr,
    expanded_stride_row,
    expanded_stride_h,
    row_idx_stride,
    scales_stride_r,
    scales_stride_k,
    num_expanded_rows,
    num_rows,
    token_idx,
    route_k,
    topk,
    offsets,
    col_mask,
    HAS_SCALES: tl.constexpr,
    COL_MAJOR: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    if COL_MAJOR:
        route_pos = route_k * num_rows.to(tl.int64) + token_idx
    else:
        route_pos = token_idx * topk + route_k
    idx = tl.load(row_idx_ptr + route_pos * row_idx_stride)
    valid = (idx >= 0) & (idx < num_expanded_rows)
    safe_idx = tl.minimum(tl.maximum(idx, 0), tl.maximum(num_expanded_rows - 1, 0))
    values = tl.load(
        expanded_ptr + safe_idx.to(tl.int64) * expanded_stride_row + offsets * expanded_stride_h,
        mask=col_mask & valid,
        other=0.0,
    ).to(tl.float32)
    if HAS_SCALES:
        scale = tl.load(
            scales_ptr + token_idx * scales_stride_r + route_k * scales_stride_k,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
    else:
        scale = 1.0
    return values * scale


@libentry()
@triton.jit
def _moe_finalize_routing_common_kernel(
    expanded_ptr,
    row_idx_ptr,
    scales_ptr,
    out_ptr,
    expanded_stride_row,
    expanded_stride_h,
    row_idx_stride,
    scales_stride_r,
    scales_stride_k,
    num_expanded_rows,
    num_rows,
    hidden_size,
    topk_runtime,
    num_h_blocks,
    HAS_SCALES: tl.constexpr,
    COL_MAJOR: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TOPK: tl.constexpr,
    STATIC_TOPK: tl.constexpr,
):
    """Common no-residual/no-bias path: gather, optional scale, FP32 reduce."""
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    total_tasks = num_rows * num_h_blocks
    tasks_per_core = (total_tasks + grid_size - 1) // grid_size
    task_start = pid * tasks_per_core
    task_end = tl.minimum(task_start + tasks_per_core, total_tasks)

    cols = tl.arange(0, BLOCK_H)

    for task_id in range(task_start, task_end):
        token_idx = (task_id // num_h_blocks).to(tl.int64)
        block_idx = task_id % num_h_blocks
        offsets = block_idx * BLOCK_H + cols
        col_mask = offsets < hidden_size

        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if STATIC_TOPK:
            for k in tl.static_range(TOPK):
                acc += _common_route(
                    expanded_ptr,
                    row_idx_ptr,
                    scales_ptr,
                    expanded_stride_row,
                    expanded_stride_h,
                    row_idx_stride,
                    scales_stride_r,
                    scales_stride_k,
                    num_expanded_rows,
                    num_rows,
                    token_idx,
                    k,
                    TOPK,
                    offsets,
                    col_mask,
                    HAS_SCALES=HAS_SCALES,
                    COL_MAJOR=COL_MAJOR,
                    BLOCK_H=BLOCK_H,
                )
        else:
            for k in range(0, topk_runtime):
                acc += _common_route(
                    expanded_ptr,
                    row_idx_ptr,
                    scales_ptr,
                    expanded_stride_row,
                    expanded_stride_h,
                    row_idx_stride,
                    scales_stride_r,
                    scales_stride_k,
                    num_expanded_rows,
                    num_rows,
                    token_idx,
                    k,
                    topk_runtime,
                    offsets,
                    col_mask,
                    HAS_SCALES=HAS_SCALES,
                    COL_MAJOR=COL_MAJOR,
                    BLOCK_H=BLOCK_H,
                )

        tl.store(
            out_ptr + token_idx * hidden_size + offsets,
            acc.to(out_ptr.dtype.element_ty),
            mask=col_mask,
        )


@libentry()
@triton.jit
def _moe_finalize_routing_kernel(
    expanded_ptr,
    row_idx_ptr,
    x1_ptr,
    x2_ptr,
    bias_ptr,
    scales_ptr,
    expert_idx_ptr,
    x_ptr,
    alpha1_ptr,
    alpha2_ptr,
    v_ptr,
    out_ptr,
    expanded_stride_row,
    expanded_stride_h,
    row_idx_stride,
    scales_stride_r,
    scales_stride_k,
    expert_stride_r,
    expert_stride_k,
    bias_stride_e,
    bias_stride_h,
    x1_stride_r,
    x1_stride_h,
    x2_stride_r,
    x2_stride_h,
    x_stride_r,
    x_stride_h,
    alpha1_stride_e,
    alpha1_stride_h,
    alpha2_stride_e,
    alpha2_stride_h,
    v_stride_e,
    v_stride_h,
    num_expanded_rows,
    num_rows,
    hidden_size,
    num_experts,
    topk_runtime,
    num_h_blocks,
    zero_start,
    zero_end,
    copy_start,
    copy_end,
    const_start,
    const_end,
    const_rows,
    HAS_X1: tl.constexpr,
    HAS_X2: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALES: tl.constexpr,
    HAS_SPECIAL: tl.constexpr,
    HAS_CONST: tl.constexpr,
    HAS_EXPERT: tl.constexpr,
    COL_MAJOR: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TOPK: tl.constexpr,
    STATIC_TOPK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)
    total_tasks = num_rows * num_h_blocks
    tasks_per_core = (total_tasks + grid_size - 1) // grid_size
    task_start = pid * tasks_per_core
    task_end = tl.minimum(task_start + tasks_per_core, total_tasks)

    cols = tl.arange(0, BLOCK_H)

    for task_id in range(task_start, task_end):
        token_idx = (task_id // num_h_blocks).to(tl.int64)
        block_idx = task_id % num_h_blocks
        offsets = block_idx * BLOCK_H + cols
        col_mask = offsets < hidden_size

        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if HAS_X1:
            acc += tl.load(
                x1_ptr + token_idx * x1_stride_r + offsets * x1_stride_h,
                mask=col_mask,
                other=0.0,
            ).to(tl.float32)
        if HAS_X2:
            acc += tl.load(
                x2_ptr + token_idx * x2_stride_r + offsets * x2_stride_h,
                mask=col_mask,
                other=0.0,
            ).to(tl.float32)

        if STATIC_TOPK:
            for k in tl.static_range(TOPK):
                acc += _finalize_route(
                    expanded_ptr,
                    row_idx_ptr,
                    bias_ptr,
                    scales_ptr,
                    expert_idx_ptr,
                    x_ptr,
                    alpha1_ptr,
                    alpha2_ptr,
                    v_ptr,
                    expanded_stride_row,
                    expanded_stride_h,
                    row_idx_stride,
                    scales_stride_r,
                    scales_stride_k,
                    expert_stride_r,
                    expert_stride_k,
                    bias_stride_e,
                    bias_stride_h,
                    x_stride_r,
                    x_stride_h,
                    alpha1_stride_e,
                    alpha1_stride_h,
                    alpha2_stride_e,
                    alpha2_stride_h,
                    v_stride_e,
                    v_stride_h,
                    num_expanded_rows,
                    num_rows,
                    num_experts,
                    token_idx,
                    k,
                    TOPK,
                    offsets,
                    col_mask,
                    zero_start,
                    zero_end,
                    copy_start,
                    copy_end,
                    const_start,
                    const_end,
                    const_rows,
                    HAS_BIAS=HAS_BIAS,
                    HAS_SCALES=HAS_SCALES,
                    HAS_SPECIAL=HAS_SPECIAL,
                    HAS_CONST=HAS_CONST,
                    HAS_EXPERT=HAS_EXPERT,
                    COL_MAJOR=COL_MAJOR,
                    BLOCK_H=BLOCK_H,
                )
        else:
            for k in range(0, topk_runtime):
                acc += _finalize_route(
                    expanded_ptr,
                    row_idx_ptr,
                    bias_ptr,
                    scales_ptr,
                    expert_idx_ptr,
                    x_ptr,
                    alpha1_ptr,
                    alpha2_ptr,
                    v_ptr,
                    expanded_stride_row,
                    expanded_stride_h,
                    row_idx_stride,
                    scales_stride_r,
                    scales_stride_k,
                    expert_stride_r,
                    expert_stride_k,
                    bias_stride_e,
                    bias_stride_h,
                    x_stride_r,
                    x_stride_h,
                    alpha1_stride_e,
                    alpha1_stride_h,
                    alpha2_stride_e,
                    alpha2_stride_h,
                    v_stride_e,
                    v_stride_h,
                    num_expanded_rows,
                    num_rows,
                    num_experts,
                    token_idx,
                    k,
                    topk_runtime,
                    offsets,
                    col_mask,
                    zero_start,
                    zero_end,
                    copy_start,
                    copy_end,
                    const_start,
                    const_end,
                    const_rows,
                    HAS_BIAS=HAS_BIAS,
                    HAS_SCALES=HAS_SCALES,
                    HAS_SPECIAL=HAS_SPECIAL,
                    HAS_CONST=HAS_CONST,
                    HAS_EXPERT=HAS_EXPERT,
                    COL_MAJOR=COL_MAJOR,
                    BLOCK_H=BLOCK_H,
                )

        tl.store(
            out_ptr + token_idx * hidden_size + offsets,
            acc.to(out_ptr.dtype.element_ty),
            mask=col_mask,
        )


def moe_finalize_routing_impl(
    expanded_x: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    x1: Optional[torch.Tensor],
    x2: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    scales: Optional[torch.Tensor],
    expert_idx: Optional[torch.Tensor],
    x: Optional[torch.Tensor],
    alpha1: Optional[torch.Tensor],
    alpha2: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    drop_pad_mode: int,
    k: int,
    zero_start: int,
    zero_end: int,
    copy_start: int,
    copy_end: int,
    const_start: int,
    const_end: int,
) -> torch.Tensor:
    expanded_2d = expanded_x.reshape(-1, expanded_x.shape[-1])
    hidden_size = expanded_2d.shape[1]
    num_expanded_rows = expanded_2d.shape[0]
    num_rows = scales.shape[0] if scales is not None else expanded_row_idx.numel() // k
    topk = scales.shape[1] if scales is not None else k
    out = torch.empty(num_rows, hidden_size, dtype=expanded_x.dtype, device=expanded_x.device)
    if num_rows == 0 or hidden_size == 0:
        return out

    has_special = (
        x is not None
        and (copy_end > copy_start or const_end > const_start or zero_end > zero_start)
    )
    has_expert = bias is not None or has_special
    const_rows = max(0, const_end - const_start)
    num_cores = get_num_cores("vector")
    max_block = _MOE_FINALIZE_BLOCK_H_A5[expanded_x.element_size()]
    block_h = _hidden_block(num_rows, hidden_size, num_cores, max_block)
    num_h_blocks = (hidden_size + block_h - 1) // block_h
    grid = (min(num_cores, num_rows * num_h_blocks),)

    def stride(tensor, dim):
        return 0 if tensor is None else tensor.stride(dim)

    if x1 is None and x2 is None and bias is None and not has_special:
        _moe_finalize_routing_common_kernel[grid](
            expanded_2d,
            expanded_row_idx,
            scales,
            out,
            expanded_2d.stride(0),
            expanded_2d.stride(1),
            expanded_row_idx.stride(0),
            stride(scales, 0),
            stride(scales, 1),
            num_expanded_rows,
            num_rows,
            hidden_size,
            topk,
            num_h_blocks,
            HAS_SCALES=scales is not None,
            COL_MAJOR=drop_pad_mode in (0, 1),
            BLOCK_H=block_h,
            TOPK=topk,
            STATIC_TOPK=topk <= _MOE_FINALIZE_STATIC_TOPK,
        )
        return out

    _moe_finalize_routing_kernel[grid](
        expanded_2d,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expert_idx,
        x,
        alpha1,
        alpha2,
        v,
        out,
        expanded_2d.stride(0),
        expanded_2d.stride(1),
        expanded_row_idx.stride(0),
        stride(scales, 0),
        stride(scales, 1),
        stride(expert_idx, 0),
        stride(expert_idx, 1),
        stride(bias, 0),
        stride(bias, 1),
        stride(x1, 0),
        stride(x1, 1),
        stride(x2, 0),
        stride(x2, 1),
        stride(x, 0),
        stride(x, 1),
        stride(alpha1, 0),
        stride(alpha1, 1),
        stride(alpha2, 0),
        stride(alpha2, 1),
        stride(v, 0),
        stride(v, 1),
        num_expanded_rows,
        num_rows,
        hidden_size,
        0 if bias is None else bias.shape[0],
        topk,
        num_h_blocks,
        zero_start,
        zero_end,
        copy_start,
        copy_end,
        const_start,
        const_end,
        const_rows,
        HAS_X1=x1 is not None,
        HAS_X2=x2 is not None,
        HAS_BIAS=bias is not None,
        HAS_SCALES=scales is not None,
        HAS_SPECIAL=has_special,
        HAS_CONST=const_end > const_start,
        HAS_EXPERT=has_expert,
        COL_MAJOR=drop_pad_mode in (0, 1),
        BLOCK_H=block_h,
        TOPK=topk,
        STATIC_TOPK=topk <= _MOE_FINALIZE_STATIC_TOPK,
    )
    return out


@torch.library.custom_op("mojo_npu_triton_a5::moe_finalize_routing_fwd", mutates_args=())
def moe_finalize_routing_fwd(
    expanded_x: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    x1: Optional[torch.Tensor],
    x2: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    scales: Optional[torch.Tensor],
    expert_idx: Optional[torch.Tensor],
    x: Optional[torch.Tensor],
    alpha1: Optional[torch.Tensor],
    alpha2: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    drop_pad_mode: int,
    k: int,
    zero_start: int,
    zero_end: int,
    copy_start: int,
    copy_end: int,
    const_start: int,
    const_end: int,
) -> torch.Tensor:
    return moe_finalize_routing_impl(
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expert_idx,
        x,
        alpha1,
        alpha2,
        v,
        drop_pad_mode,
        k,
        zero_start,
        zero_end,
        copy_start,
        copy_end,
        const_start,
        const_end,
    )


@moe_finalize_routing_fwd.register_fake
def _moe_finalize_routing_fwd_fake(
    expanded_x: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    x1: Optional[torch.Tensor],
    x2: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    scales: Optional[torch.Tensor],
    expert_idx: Optional[torch.Tensor],
    x: Optional[torch.Tensor],
    alpha1: Optional[torch.Tensor],
    alpha2: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    drop_pad_mode: int,
    k: int,
    zero_start: int,
    zero_end: int,
    copy_start: int,
    copy_end: int,
    const_start: int,
    const_end: int,
) -> torch.Tensor:
    num_rows = scales.shape[0] if scales is not None else expanded_row_idx.numel() // k
    hidden_size = expanded_x.shape[-1]
    return torch.empty(num_rows, hidden_size, dtype=expanded_x.dtype, device=expanded_x.device)
