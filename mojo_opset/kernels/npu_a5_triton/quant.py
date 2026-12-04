from typing import Optional

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_triton_utils import libentry


def dequant_impl(
    input_tensor: torch.Tensor,
    scale: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if input_tensor.dim() < scale.dim():
        raise ValueError(
            f"input must have at least {scale.dim()} dims for scale shape {tuple(scale.shape)}, "
            f"got {tuple(input_tensor.shape)}."
        )
    if tuple(input_tensor.shape[-scale.dim():]) != tuple(scale.shape):
        raise ValueError(
            f"input trailing dims {tuple(input_tensor.shape[-scale.dim():])} must match "
            f"scale shape {tuple(scale.shape)}."
        )

    dims = scale.numel()
    total_tokens = input_tensor.numel() // dims

    output_tensor = torch.empty_like(input_tensor, dtype=output_dtype)
    align_dims = triton.next_power_of_2(dims)

    input_2d = input_tensor.view(-1, dims)
    output_2d = output_tensor.view(-1, dims)
    scale_1d = scale.reshape(-1).contiguous()

    num_programs = get_num_cores()
    grid = (num_programs,)

    dequant_kernel[grid](
        input_2d,
        scale_1d,
        output_2d,
        total_tokens=total_tokens,
        dims=dims,
        align_dims=align_dims,
        BLOCK_SIZE_N=256,
    )

    return output_tensor


@libentry()
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_M": 8, "multibuffer": True}),
        triton.Config({"BLOCK_SIZE_M": 16, "multibuffer": True}),
        triton.Config({"BLOCK_SIZE_M": 32, "multibuffer": True}),
        triton.Config({"BLOCK_SIZE_M": 64, "multibuffer": True}),
        triton.Config({"BLOCK_SIZE_M": 8, "multibuffer": False}),
        triton.Config({"BLOCK_SIZE_M": 16, "multibuffer": False}),
        triton.Config({"BLOCK_SIZE_M": 32, "multibuffer": False}),
        triton.Config({"BLOCK_SIZE_M": 64, "multibuffer": False}),
    ],
    key=["dims"],
)
@triton.jit
def dequant_kernel(
    input,
    scale,
    output,
    total_tokens: tl.constexpr,
    dims: tl.constexpr,
    align_dims: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    multibuffer: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_tasks = (total_tokens + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for task_id in range(pid, num_tasks, grid_size):
        block_start = task_id * BLOCK_SIZE_M
        element_off = block_start + tl.arange(0, BLOCK_SIZE_M)
        element_mask = element_off < total_tokens

        for col_block_offset in range(0, align_dims, BLOCK_SIZE_N):
            dims_off = col_block_offset + tl.arange(0, BLOCK_SIZE_N)
            dims_mask = dims_off < dims

            input_offset = element_off[:, None] * dims + dims_off[None, :]
            block_mask = element_mask[:, None] & dims_mask[None, :]

            scale_vals = tl.load(scale + dims_off, mask=dims_mask, other=1.0).to(tl.float32)
            input_vals = tl.load(input + input_offset, mask=block_mask, other=0).to(tl.float32)
            output_vals = input_vals * scale_vals[None, :]

            tl.store(output + input_offset, output_vals, mask=block_mask)


def static_quant_impl(
    input_tensor: torch.Tensor,
    scale: torch.Tensor,
    q_min: int = -128,
    q_max: int = 127,
) -> torch.Tensor:
    if input_tensor.dim() < scale.dim():
        raise ValueError(
            f"input must have at least {scale.dim()} dims for scale shape {tuple(scale.shape)}, "
            f"got {tuple(input_tensor.shape)}."
        )
    if tuple(input_tensor.shape[-scale.dim():]) != tuple(scale.shape):
        raise ValueError(
            f"input trailing dims {tuple(input_tensor.shape[-scale.dim():])} must match "
            f"scale shape {tuple(scale.shape)}."
        )

    shape = input_tensor.shape
    n_cols = scale.numel()
    input_2d = input_tensor.reshape(-1, n_cols)
    scale_1d = scale.reshape(-1).contiguous()
    n_rows = input_2d.shape[0]

    output = torch.empty_like(input_2d, dtype=torch.int8)
    align_dims = triton.next_power_of_2(n_cols)

    num_programs = get_num_cores()
    grid = (num_programs,)

    static_quant_kernel[grid](
        input_2d,
        scale_1d,
        output,
        total_tokens=n_rows,
        dims=n_cols,
        align_dims=align_dims,
        q_min=q_min,
        q_max=q_max,
        BLOCK_SIZE_N=256,
    )

    return output.reshape(shape)


@libentry()
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_M": 8, "multibuffer": True}),
        triton.Config({"BLOCK_SIZE_M": 16, "multibuffer": True}),
        triton.Config({"BLOCK_SIZE_M": 32, "multibuffer": True}),
        triton.Config({"BLOCK_SIZE_M": 64, "multibuffer": True}),
        triton.Config({"BLOCK_SIZE_M": 8, "multibuffer": False}),
        triton.Config({"BLOCK_SIZE_M": 16, "multibuffer": False}),
        triton.Config({"BLOCK_SIZE_M": 32, "multibuffer": False}),
        triton.Config({"BLOCK_SIZE_M": 64, "multibuffer": False}),
    ],
    key=["dims"],
)
@triton.jit
def static_quant_kernel(
    input,
    scale,
    output,
    total_tokens: tl.constexpr,
    dims: tl.constexpr,
    align_dims: tl.constexpr,
    q_min: tl.constexpr,
    q_max: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_tasks = (total_tokens + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for task_id in range(pid, num_tasks, grid_size):
        block_start = task_id * BLOCK_SIZE_M
        element_off = block_start + tl.arange(0, BLOCK_SIZE_M)
        element_mask = element_off < total_tokens

        for col_block_offset in range(0, align_dims, BLOCK_SIZE_N):
            dims_off = col_block_offset + tl.arange(0, BLOCK_SIZE_N)
            dims_mask = dims_off < dims

            input_offset = element_off[:, None] * dims + dims_off[None, :]
            input_ptr = input + input_offset
            output_ptr = output + input_offset

            block_mask = element_mask[:, None] & dims_mask[None, :]

            input_vals = tl.load(input_ptr, mask=block_mask, other=0.0).to(tl.float32)
            scale_ptr = scale + dims_off
            scale_vals = tl.load(scale_ptr, mask=dims_mask, other=1.0).to(tl.float32)

            val = input_vals / scale_vals[None, :]
            val = tl.where(val < 0, val - 0.5, val + 0.5)
            val = tl.maximum(tl.minimum(val, float(q_max)), float(q_min))
            result = val.to(tl.int8)

            tl.store(output_ptr, result, mask=block_mask)


def dynamic_quant_impl(
    input_tensor: torch.Tensor,
    scale_tensor: Optional[torch.Tensor],
):
    num_programs = get_num_cores()

    grid = (num_programs,)
    dims = input_tensor.shape[-1]

    device = input_tensor.device
    output_tensor = torch.empty_like(input_tensor, dtype=torch.int8)

    quant_scale_tensor = torch.empty(*input_tensor.shape[:-1], device=device, dtype=torch.float32)
    align_dims = triton.next_power_of_2(dims)

    # Flatten all leading dimensions into one: [B, S, N, D] or [B, S, D] -> [T, D]
    total_tokens = input_tensor.numel() // dims
    input_2d = input_tensor.view(-1, dims)
    output_2d = output_tensor.view(-1, dims)
    quant_scale_1d = quant_scale_tensor.view(-1)

    scale_dynamic_quant_kernel[grid](
        input_2d,
        scale_tensor,
        output_2d,
        quant_scale_1d,
        total_tokens=total_tokens,
        dims=dims,
        align_dims=align_dims,
    )

    return output_tensor, quant_scale_tensor.unsqueeze(-1)


@libentry()
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "multibuffer": mb})
        for bm in [8, 16, 32, 64]
        for bn in [256, 512, 1024, 2048]
        for mb in [True, False]
    ] + [
        triton.Config({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "multibuffer": mb})
        for bm in [2, 4, 8]
        for bn in [4096, 8192]
        for mb in [True, False]
    ],
    key=["dims"],
)
@triton.jit
def scale_dynamic_quant_kernel(
    input,
    scale,
    output,
    quant_scale,
    total_tokens: tl.constexpr,
    dims: tl.constexpr,
    align_dims: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """
    Dynamic quantization kernel for N-dim tensors, quantizing only the last dimension.

    Args:
        input: Pointer to input tensor, flattened to [total_tokens, dims]
        scale: Pointer to scale tensor with shape [dims]
        output: Pointer to output tensor (int8), flattened to [total_tokens, dims]
        quant_scale: Pointer to quantization scale tensor, flattened to [total_tokens]
        total_tokens: Total number of tokens (product of all leading dimensions)
        dims: Number of columns (last dimension size)
        align_dims: Aligned column size (power of 2)
        BLOCK_SIZE_M: Block size for M dimension (token dimension)
        BLOCK_SIZE_N: Block size for N dimension (dims)

    Memory layout: [..., dims] where ... represents any number of leading dimensions
    Scale shape: [dims] (broadcast to all tokens)
    Output shape: [..., dims] (int8)
    Quantization scale shape: [...] (one scale per token)
    """

    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_tasks = (total_tokens + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for task_id in range(pid, num_tasks, grid_size):
        block_start = task_id * BLOCK_SIZE_M
        element_off = block_start + tl.arange(0, BLOCK_SIZE_M)

        element_mask = element_off < total_tokens
        max_abs_accumulator = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)

        for col_block_offset in range(0, align_dims, BLOCK_SIZE_N):
            dims_off = col_block_offset + tl.arange(0, BLOCK_SIZE_N)
            dims_mask = dims_off < dims

            # Memory layout: [total_tokens, dims]
            input_offset = element_off[:, None] * dims + dims_off[None, :]

            input_ptr = input + input_offset
            block_mask = element_mask[:, None] & dims_mask[None, :]

            # Load instruction reordering: first load `scale` (no dependencies, can be issued early), then load `input`.
            if scale is not None:
                scale_ptr = scale + dims_off
                scale_vals = tl.load(scale_ptr, mask=dims_mask, other=1.0).to(tl.float32)

            input_vals = tl.load(input_ptr, mask=block_mask, other=0.0).to(tl.float32)

            if scale is not None:
                scaled_vals = input_vals * scale_vals
            else:
                scaled_vals = input_vals
            
            current_max = tl.max(tl.abs(scaled_vals), axis=1)

            max_abs_accumulator = tl.maximum(max_abs_accumulator, current_max)

        final_max_abs = max_abs_accumulator
        current_quant_scale = final_max_abs / 127.0
        current_quant_scale = tl.where(current_quant_scale < 1e-6, 1.0, current_quant_scale)

        quant_scale_ptr = quant_scale + element_off
        tl.store(quant_scale_ptr, current_quant_scale, mask=element_mask)

        for col_block_offset in range(0, align_dims, BLOCK_SIZE_N):
            dims_off = col_block_offset + tl.arange(0, BLOCK_SIZE_N)
            dims_mask = dims_off < dims

            # Calculate input and output pointer offsets
            input_offset = element_off[:, None] * dims + dims_off[None, :]

            input_ptr = input + input_offset
            output_ptr = output + input_offset

            block_mask = element_mask[:, None] & dims_mask[None, :]

            # Load instruction reordering: first load `scale` (no dependencies, can be issued early), then load `input`.
            if scale is not None:
                scale_ptr = scale + dims_off
                scale_vals = tl.load(scale_ptr, mask=dims_mask, other=1.0).to(tl.float32)

            input_vals = tl.load(input_ptr, mask=block_mask, other=0.0).to(tl.float32)

            # Apply scaling and quantization
            if scale is not None:
                scaled_vals = input_vals * scale_vals
            else:
                scaled_vals = input_vals
            quant_vals = scaled_vals / current_quant_scale[:, None]
            # Round-half-to-even (banker's rounding) to match torch.round.
            quant_vals = tl.extra.cann.libdevice.rint(quant_vals)
            quant_vals_int8 = tl.cast(quant_vals, dtype=tl.int8)

            tl.store(output_ptr, quant_vals_int8, mask=block_mask)


@torch.library.custom_op("mojo_npu_triton_a5::static_quant_fwd", mutates_args=())
def static_quant_fwd(input: torch.Tensor, scale: torch.Tensor,
                     quant_dtype: torch.dtype) -> torch.Tensor:
    if quant_dtype != torch.int8:
        raise NotImplementedError("NPU Triton static_quant supports int8 only")
    if input.numel() == 0:
        return torch.empty_like(input, dtype=torch.int8)
    return static_quant_impl(input.contiguous(), scale.contiguous())


@static_quant_fwd.register_fake
def _static_quant_fake(input, scale, quant_dtype):
    if quant_dtype != torch.int8:
        raise NotImplementedError("NPU Triton static_quant supports int8 only")
    return torch.empty_like(input, dtype=quant_dtype, memory_format=torch.contiguous_format)


@torch.library.custom_op("mojo_npu_triton_a5::dequant_fwd", mutates_args=())
def dequant_fwd(input: torch.Tensor, scale: torch.Tensor,
                output_dtype: torch.dtype) -> torch.Tensor:
    if scale.ndim == 0 or input.shape[-scale.ndim:] != scale.shape:
        raise NotImplementedError("NPU Triton dequant requires trailing-dimension scales")
    if input.numel() == 0:
        return torch.empty_like(input, dtype=output_dtype)
    return dequant_impl(input.contiguous(), scale.contiguous(), output_dtype)


@dequant_fwd.register_fake
def _dequant_fake(input, scale, output_dtype):
    if scale.ndim == 0 or input.shape[-scale.ndim:] != scale.shape:
        raise NotImplementedError("NPU Triton dequant requires trailing-dimension scales")
    return torch.empty_like(input, dtype=output_dtype, memory_format=torch.contiguous_format)


@torch.library.custom_op("mojo_npu_triton_a5::dynamic_quant_fwd", mutates_args=())
def dynamic_quant_fwd(input: torch.Tensor, inv_smooth_scale: Optional[torch.Tensor] = None
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    if input.numel() == 0:
        return (torch.empty_like(input, dtype=torch.int8),
                torch.empty((*input.shape[:-1], 1), device=input.device, dtype=torch.float32))
    flat = input.contiguous().reshape(-1, input.shape[-1])
    smooth = None if inv_smooth_scale is None else inv_smooth_scale.contiguous()
    output, scale = dynamic_quant_impl(flat, smooth)
    return output.reshape(input.shape), scale.reshape(*input.shape[:-1], 1)


@dynamic_quant_fwd.register_fake
def _dynamic_quant_fake(input, inv_smooth_scale=None):
    return (torch.empty_like(input, dtype=torch.int8, memory_format=torch.contiguous_format),
            torch.empty((*input.shape[:-1], 1), device=input.device, dtype=torch.float32))


def moe_dynamic_quant_fwd(input, token_count, inv_smooth_scale):
    # Original TTXMoEDynamicQuant: grouped smoothing is performed in FP32,
    # then the ordinary dynamic-quant Triton leaf quantizes those values.
    flat = input.reshape(-1, input.shape[-1])
    smooth = inv_smooth_scale.float().repeat_interleave(token_count, dim=0,
                                                       output_size=flat.shape[0])
    output, scale = dynamic_quant_fwd(flat.float() * smooth, None)
    return output.reshape(input.shape), scale.reshape(*input.shape[:-1], 1)
