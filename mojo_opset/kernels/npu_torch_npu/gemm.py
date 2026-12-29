"""torch_npu GEMM leaves; quantized reduction retains the original BF16 contract."""

import os

import torch
import torch_npu


def _prepare_3d_weight(weight: torch.Tensor, trans_weight: bool) -> torch.Tensor:
    w_3d = weight.transpose(1, 2) if trans_weight else weight
    if not (w_3d.is_contiguous() or w_3d.transpose(1, 2).is_contiguous()):
        w_3d = w_3d.contiguous()
    return w_3d


@torch.library.custom_op("mojo_npu_torch_npu::group_gemm", mutates_args=())
def group_gemm_fwd(
    input: torch.Tensor, weight: torch.Tensor, group_list: torch.Tensor, trans_weight: bool
) -> torch.Tensor:
    if input.dtype == torch.float32:
        raise NotImplementedError("NPU grouped matmul does not support float32")
    # The M-split vendor kernel rejects a transposed input layout.
    input = input.contiguous()
    w_3d = _prepare_3d_weight(weight, trans_weight)
    num_experts = w_3d.shape[0]
    if group_list.ndim != 1 or group_list.numel() != num_experts:
        raise ValueError("group_list must contain one count per expert")
    # Routing-produced device counts partition input; validate CPU metadata and
    # opt-in debug runs, without imposing a host sync on every NPU GEMM.
    device_counts = group_list.device.type in ("npu", "privateuseone")
    if not device_counts or os.getenv("MOJO_NPU_VALIDATE_GROUP_COUNTS", "0") == "1":
        counts = group_list.to(device="cpu", dtype=torch.int64).tolist()
        if any(size < 0 for size in counts) or sum(counts) != input.shape[0]:
            raise ValueError("group_list must contain nonnegative row counts summing to M")
    if input.shape[0] == 0:
        return input.new_empty((0, w_3d.shape[2]))
    if num_experts == 0:
        raise ValueError("nonempty input requires at least one expert")
    # CANN split_item=3 (aclnnGroupedMatmulV5) accepts a single stacked 3D
    # [G, K, N] weight tensor (contiguous or transposed inner dims) for any G,
    # avoiding per-expert unbind/contiguous copies and >128-expert chunk loops.
    outputs = torch_npu.npu_grouped_matmul(
        [input],
        [w_3d],
        group_list=group_list.to(device=input.device, dtype=torch.int64).cumsum(0),
        split_item=3,
        group_type=0,
    )
    if len(outputs) != 1:
        raise RuntimeError("expected one M-split grouped matmul output")
    return outputs[0]


@group_gemm_fwd.register_fake
def _group_fake(input, weight, group_list, trans_weight):
    return input.new_empty((input.shape[0], weight.shape[1 if trans_weight else 2]))


@torch.library.custom_op("mojo_npu_torch_npu::group_gemm_wgrad", mutates_args=())
def _group_wgrad(
    dy: torch.Tensor, input: torch.Tensor, counts: torch.Tensor, trans_weight: bool = False
) -> torch.Tensor:
    num_experts = counts.numel()
    out_shape = (
        (num_experts, dy.shape[-1], input.shape[-1])
        if trans_weight
        else (num_experts, input.shape[-1], dy.shape[-1])
    )
    if num_experts == 0:
        return input.new_empty(out_shape)
    if input.shape[0] == 0:
        return input.new_zeros(out_shape)
    # CANN split_item=3 + group_type=2 accumulates in FP32 on Cube cores and
    # directly writes contiguous [G, out, in] / [G, in, out] in input.dtype,
    # eliminating the separate FP32 zero-allocation, cast, and transpose copies.
    lhs, rhs = (
        (dy.contiguous().T, input.contiguous())
        if trans_weight
        else (input.contiguous().T, dy.contiguous())
    )
    outputs = torch_npu.npu_grouped_matmul(
        [lhs],
        [rhs],
        group_list=counts.to(device=input.device, dtype=torch.int64).cumsum(0),
        split_item=3,
        group_type=2,
    )
    return outputs[0]


@_group_wgrad.register_fake
def _group_wgrad_fake(dy, input, counts, trans_weight=False):
    num_experts = counts.numel()
    out_shape = (
        (num_experts, dy.shape[-1], input.shape[-1])
        if trans_weight
        else (num_experts, input.shape[-1], dy.shape[-1])
    )
    return input.new_empty(out_shape)


def group_gemm_wgrad_fwd(
    input,
    grad_output,
    group_list,
    trans_weight=False,
    group_list_type="counts",
    out=None,
    accumulate=False,
    output_dtype=None,
):
    if input.dtype == torch.float32:
        raise NotImplementedError("NPU grouped matmul does not support float32")
    if (
        group_list_type != "counts"
        or out is not None
        or accumulate
        or (output_dtype is not None and output_dtype != input.dtype)
    ):
        raise NotImplementedError(
            "npu_torch_npu group_gemm_wgrad only supports group_list_type='counts', "
            "out=None, accumulate=False, and output_dtype=input.dtype"
        )
    return _group_wgrad(grad_output, input, group_list, trans_weight)


def group_gemm_bwd(dy, input, weight, group_list, trans_weight, need_input, need_weight):
    dx = group_gemm_fwd(dy.contiguous(), weight, group_list, not trans_weight) if need_input else None
    dw = _group_wgrad(dy, input, group_list, trans_weight) if need_weight else None
    return dx, dw


@torch.library.custom_op("mojo_npu_torch_npu::quant_gemm", mutates_args=())
def quant_gemm_fwd(
    input: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    trans_weight: bool,
) -> torch.Tensor:
    if trans_weight:
        weight = weight.t().contiguous()
    scale_w = (
        weight_scale.float()
        if weight_scale.dtype == torch.bfloat16 and output_dtype != torch.bfloat16
        else weight_scale
    )
    output = torch_npu.npu_quant_matmul(
        input,
        weight,
        scale_w.flatten(),
        pertoken_scale=input_scale.flatten(),
        output_dtype=output_dtype,
    )
    return output.to(output_dtype)


@quant_gemm_fwd.register_fake
def _quant_fake(input, weight, input_scale, weight_scale, output_dtype, trans_weight):
    return input.new_empty((input.shape[0], weight.shape[0 if trans_weight else 1]), dtype=output_dtype)


@torch.library.custom_op("mojo_npu_torch_npu::quant_batch_gemm_reduce_sum", mutates_args=())
def _quant_batch_gemm_reduce_sum(
    input: torch.Tensor, weight: torch.Tensor, x1_scale: torch.Tensor, x2_scale: torch.Tensor, trans_weight: bool
) -> torch.Tensor:
    if trans_weight:
        weight = weight.transpose(1, 2).contiguous()
    if torch_npu.get_npu_format(weight) != 29:
        weight = torch_npu.npu_format_cast(weight, 29)
    return torch_npu.npu_quant_matmul_reduce_sum(
        input,
        weight,
        x1_scale=x1_scale,
        x2_scale=x2_scale.to(torch.bfloat16),
    )


@_quant_batch_gemm_reduce_sum.register_fake
def _quant_batch_fake(input, weight, x1_scale, x2_scale, trans_weight):
    return input.new_empty((input.shape[1], weight.shape[1 if trans_weight else 2]), dtype=torch.bfloat16)


def quant_batch_gemm_reduce_sum_fwd(
    input: torch.Tensor, weight: torch.Tensor, x1_scale: torch.Tensor, x2_scale: torch.Tensor, trans_weight: bool
) -> torch.Tensor:
    # Mojo master test_gemm.py/test_linear.py skipped this entire NPU matrix
    # for the CANN 8.2 issue, without a version or shape condition. Keep the
    # original launcher above for future porting, but do not expose it as usable.
    raise NotImplementedError(
        "torch_npu quant_batch_gemm_reduce_sum is disabled: the original master "
        "skipped all NPU cases due to the CANN 8.2 issue."
    )
