"""Forward-only normalization APIs migrated from the original operator layer."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def _validate_norm(x, weight, bias, eps, op):
    if x.ndim < 1 or x.shape[-1] <= 0 or not x.is_floating_point():
        raise ValueError("normalization requires floating input with a nonempty last dimension")
    if eps <= 0:
        raise ValueError("eps must be positive")
    for name, tensor in (("weight", weight), ("bias", bias)):
        if tensor is not None:
            if tensor.shape != (x.shape[-1],) or tensor.device != x.device:
                raise ValueError(f"{name} must have shape ({x.shape[-1]},) on the input device")
            if not tensor.is_floating_point():
                raise ValueError(f"{name} must be floating point")
    _require_inference(op, x, weight, bias)


def layer_norm_infer(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """LayerNorm over the last dimension; returns the input shape and dtype."""
    _validate_norm(x, weight, bias, eps, "layer_norm_infer")
    forward, _ = load_impl("layer_norm_infer", implementation)
    return forward(x, weight, bias, float(eps))


def rms_norm_infer(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    *,
    weight_bf16: bool = False,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Forward-only RMSNorm; use rms_norm() for training."""
    if weight is None:
        raise ValueError("rms_norm_infer requires weight")
    if not isinstance(weight_bf16, bool):
        raise TypeError("weight_bf16 must be a bool")
    _validate_norm(x, weight, None, eps, "rms_norm_infer")
    forward, _ = load_impl("rms_norm_infer", implementation)
    if weight_bf16:
        if not getattr(forward, "supports_weight_bf16", False):
            raise NotImplementedError("rms_norm_infer with weight_bf16=True is currently supported on A5 Triton and Torch")
        return forward(x, weight, float(eps), True)
    return forward(x, weight, float(eps))


def kimi_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Kimi RMSNorm: FP32 normalization, input-dtype rounding, then affine scaling.

    BF16/FP16 inputs accept matching or FP32 weights; FP32 weights promote output.
    This API is forward-only.
    """
    if weight is None:
        raise ValueError("kimi_rms_norm requires weight")
    _validate_norm(x, weight, None, eps, "kimi_rms_norm")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("kimi_rms_norm requires BF16 or FP16 input")
    if weight.dtype not in (x.dtype, torch.float32):
        raise ValueError("weight must have input dtype or FP32 dtype")
    forward, _ = load_impl("kimi_rms_norm", implementation)
    return forward(x, weight, float(eps))


def group_rms_norm_infer(
    input_groups: list[torch.Tensor],
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    *,
    implementation: Optional[str] = None,
) -> list[torch.Tensor]:
    """RMSNorm on independent groups with optional [groups, dim] weight.

    Groups share their last dimension, dtype and device; leading shapes may differ.
    Every returned group has its input shape/dtype and contiguous layout.
    """
    if not isinstance(input_groups, (list, tuple)) or not input_groups:
        raise ValueError("input_groups must be a nonempty list or tuple")
    first = input_groups[0]
    if first.ndim < 1:
        raise ValueError("each group must have at least one dimension")
    if weight is not None and weight.shape != (len(input_groups), first.shape[-1]):
        raise ValueError("weight must have shape [num_groups, dim]")
    for index, x in enumerate(input_groups):
        if x.ndim < 1 or x.shape[-1] != first.shape[-1] or x.dtype != first.dtype or x.device != first.device:
            raise ValueError("groups must share last dimension, dtype and device")
        _validate_norm(x, None if weight is None else weight[index], None, eps, "group_rms_norm_infer")
    forward, _ = load_impl("group_rms_norm_infer", implementation)
    return forward(list(input_groups), weight, float(eps))


def _validate_residual(x, residual, norm_pos):
    if norm_pos not in ("pre", "post"):
        raise ValueError("norm_pos must be 'pre' or 'post'")
    if residual.shape != x.shape or residual.dtype != x.dtype or residual.device != x.device:
        raise ValueError("residual must have the same shape, dtype and device as input")
    _require_inference("residual normalization", residual)


def residual_add_layer_norm_infer(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
    *,
    norm_pos: str = "pre",
    implementation: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (layer_norm(x + residual), sum) for pre, or (normed, normed) for post."""
    _validate_norm(x, weight, bias, eps, "residual_add_layer_norm_infer")
    _validate_residual(x, residual, norm_pos)
    if weight is None or bias is None:
        raise ValueError("residual_add_layer_norm_infer requires weight and bias")
    forward, _ = load_impl("residual_add_layer_norm_infer", implementation)
    output, summed = forward(x, residual, weight, bias, float(eps))
    return output, summed if norm_pos == "pre" else output


def residual_add_rms_norm_infer(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    *,
    norm_pos: str = "pre",
    weight_bf16: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    implementation: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (rms_norm(x + residual), sum) for pre, or (normed, normed) for post."""
    if not isinstance(weight_bf16, bool):
        raise TypeError("weight_bf16 must be a bool")
    if out_dtype is not None and out_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"Unsupported out_dtype: {out_dtype}")
    _validate_norm(x, weight, None, eps, "residual_add_rms_norm_infer")
    if norm_pos not in ("pre", "post"):
        raise ValueError("norm_pos must be 'pre' or 'post'")
    if residual.shape != x.shape or residual.device != x.device or not residual.is_floating_point():
        raise ValueError("residual must have the same shape and device as input and be floating point")
    _require_inference("residual normalization", residual)
    if weight is None:
        raise ValueError("residual_add_rms_norm_infer requires weight")
    forward, _ = load_impl("residual_add_rms_norm_infer", implementation)
    if not weight_bf16 and out_dtype is None and x.dtype == residual.dtype:
        output, summed = forward(x, residual, weight, float(eps))
    else:
        if not getattr(forward, "supports_mixed_precision", False):
            raise NotImplementedError(
                "residual_add_rms_norm_infer with weight_bf16, out_dtype, or mixed residual dtype "
                "is currently supported on A5 Triton and Torch"
            )
        output, summed = forward(x, residual, weight, float(eps), weight_bf16, out_dtype)
    return output, summed if norm_pos == "pre" else output
