# SPDX-License-Identifier: Apache-2.0
"""Public inference API for GLM manifold-constrained hyper-connection coefficients."""

import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def mhc_coefficients(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    rms_norm_eps: float = 1e-5,
    *,
    implementation: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return FP32 pre, post and combination weights for four residual streams.

    Input x is contiguous BF16 or FP16 with shape [T, 4, H] or [B, S, 4, H].
    Contiguous FP32 phi, alpha and bias have shapes [24, 4*H], [3] and [24]
    and share x's device. Outputs retain x's leading dimensions and end in
    [4], [4] and [4, 4], respectively. The combination weights use 20
    Sinkhorn rounds with epsilon 1e-6. Empty token dimensions are supported.

    On A2, phi must lie within the finite range of x's dtype. The projection
    uses x before RMS normalization, so its products and partial sums must
    fit in FP32 for both the high weights and the scaled residuals.
    """
    if x.ndim not in (3, 4) or x.shape[-2] != 4 or not 1 <= x.shape[-1] <= 8192:
        raise ValueError("x must have shape [T, 4, H] or [B, S, 4, H] with 1 <= H <= 8192")
    tokens = x.numel() // (4 * x.shape[-1])
    if max(x.numel(), tokens * 48) >= 2**31:
        raise ValueError("input and projection workspace must fit signed int32 indexing")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("x must be BF16 or FP16")
    for tensor, shape in ((phi, (24, 4 * x.shape[-1])), (alpha, (3,)), (bias, (24,))):
        if tensor.shape != shape or tensor.dtype != torch.float32:
            raise ValueError("phi, alpha and bias must be FP32 with shapes [24, 4*H], [3] and [24]")
        if tensor.device != x.device:
            raise ValueError("all inputs must be on the same device")
    if not all(t.is_contiguous() for t in (x, phi, alpha, bias)):
        raise ValueError("all inputs must be contiguous")
    rms_norm_eps = float(rms_norm_eps)
    if not 0.0 < rms_norm_eps < float("inf"):
        raise ValueError("rms_norm_eps must be finite and positive")
    _require_inference("mhc_coefficients", x, phi, alpha, bias)
    forward, _ = load_impl("mhc_coefficients", implementation)
    return forward(x, phi, alpha, bias, rms_norm_eps)
