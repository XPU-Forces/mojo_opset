"""In-place indexed affine modulation for inference."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def indexed_scale_shift_(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Write x * (1 + scale[indices]) + shift[indices] to x and return x.

    x has shape [R, H], the coefficient tables have shape [C, H], and
    indices is int64 with shape [R]. Coefficients may match x's dtype
    or be float32. The affine operation uses FP32 and rounds back to x's
    dtype. Matrices allow row padding and require unit column stride.
    Indices may be strided. Indices are in [0, C), and x's writable
    elements must be disjoint from the read-only inputs.
    """
    _require_inference("indexed_scale_shift_", x, shift, scale)
    if x.ndim != 2 or shift.ndim != 2 or scale.ndim != 2 or indices.ndim != 1:
        raise ValueError("expected x, shift, scale to be matrices and indices to be one-dimensional")
    rows, hidden = x.shape
    if shift.shape != scale.shape or shift.shape[1] != hidden or indices.shape[0] != rows:
        raise ValueError("expected x [R, H], shift and scale [C, H], and indices [R]")
    if rows and hidden and shift.shape[0] == 0:
        raise ValueError("the coefficient tables must be nonempty")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("x must have BF16, FP16 or FP32 dtype")
    if shift.dtype not in (x.dtype, torch.float32) or scale.dtype not in (x.dtype, torch.float32):
        raise ValueError("coefficient tables must match x's dtype or use FP32")
    if indices.dtype != torch.int64:
        raise ValueError("indices must use int64")
    if any(tensor.device != x.device for tensor in (shift, scale, indices)):
        raise ValueError("all tensors must be on the same device")
    if rows and hidden:
        if any(tensor.stride(1) != 1 or tensor.stride(0) < hidden for tensor in (x, shift, scale)):
            raise ValueError("matrices require unit column stride and nonoverlapping rows")
    forward, _ = load_impl("indexed_scale_shift_", implementation)
    forward(x, shift, scale, indices)
    return x
