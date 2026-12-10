from typing import Optional

import torch

from torch.autograd.function import once_differentiable

from ._dispatch import load_impl


class RmsNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, weight_bf16, implementation):
        if weight.dim() != 1:
            raise ValueError("RMSNorm weight must be one-dimensional.")
        if x.shape[-1] != weight.numel():
            raise ValueError(f"RMSNorm weight has {weight.numel()} elements, expected {x.shape[-1]}.")
        if not isinstance(weight_bf16, bool):
            raise TypeError("weight_bf16 must be a bool.")
        eps = float(eps)
        forward, backward = load_impl("rms_norm", implementation, require_backward=True)
        if weight_bf16:
            if not getattr(forward, "supports_weight_bf16", False):
                raise NotImplementedError(
                    "rms_norm with weight_bf16=True is currently supported on A5 Triton and Torch"
                )
            output, rstd = forward(x, weight, eps, True)
        else:
            output, rstd = forward(x, weight, eps)
        ctx.backward_kernel = backward
        ctx.weight_bf16 = weight_bf16
        ctx.save_for_backward(x, weight, rstd)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, weight, rstd = ctx.saved_tensors
        grad_in = (
            grad_output if getattr(ctx.backward_kernel, "supports_strided_grad", False) else grad_output.contiguous()
        )
        if ctx.weight_bf16:
            grad_x, grad_weight = ctx.backward_kernel(grad_in, x, weight, rstd, True)
        else:
            grad_x, grad_weight = ctx.backward_kernel(grad_in, x, weight, rstd)
        return grad_x, grad_weight, None, None, None


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    weight_bf16: bool = False,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """RMS normalization with output dtype matching ``x``."""

    return RmsNormFunction.apply(x, weight, eps, weight_bf16, implementation)
