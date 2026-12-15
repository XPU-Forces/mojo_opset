"""Fused MXFP4 quantization of 128-wide indexer query rows (E2M1 data + E8M0 scales)."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

# Width of one indexer query row; the packed output is half as wide (two E2M1 codes per byte).
_INDEXER_WIDTH = 128


def quantize_mxfp4_indexer(
    x: torch.Tensor,
    *,
    implementation: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the trailing 128-wide dimension to packed MXFP4 with per-32 E8M0 scales.

    ``x`` is a floating tensor whose last dimension is 128; every row of 128 values is
    split into four groups of 32. Each group carries one ``ceil(log2(max(amax, 6*2^-126) / 6))``
    E8M0 exponent, and each value is rounded to the E2M1 grid with the reference's
    lower-code tie break (values that sit exactly on a threshold round to the smaller code).
    Negative values keep a sign bit, including those that quantize to zero.

    Returns ``(data, scale)`` with the caller's leading dimensions preserved:
    ``data`` is uint8 ``[..., 64]`` (even element in the low nibble, odd in the high nibble)
    and ``scale`` is uint8 ``[..., 4]`` (one exponent byte per group, in group order).
    """
    _require_inference("quantize_mxfp4_indexer", x)
    if x.ndim < 1 or x.shape[-1] != _INDEXER_WIDTH:
        raise ValueError(
            f"quantize_mxfp4_indexer expects a trailing dimension of {_INDEXER_WIDTH}, "
            f"got {tuple(x.shape)}"
        )
    if not x.is_floating_point():
        raise ValueError(f"quantize_mxfp4_indexer expects a floating tensor, got {x.dtype}")
    forward, _ = load_impl("quantize_mxfp4_indexer", implementation)
    return forward(x)
