"""Cumulative sequence boundaries from a padded attention mask."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_TRITON_DTYPES = (torch.bool, torch.uint8, torch.int32, torch.int64)
_TRITON_OUT_DTYPES = (None, torch.int32, torch.int64)


def prepare_cu_seqlens_from_mask(
    mask: torch.Tensor,
    dtype: Optional[torch.dtype] = torch.int32,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Return ``F.pad(lens.cumsum(dim=0, dtype), (1, 0))``.

    ``mask`` is a bool (or 0/1 integer) tensor of shape ``[B, T]``. The result is
    ``[B + 1]`` with a leading zero. ``dtype=None`` follows the int32 lens dtype.
    Higher-rank masks and exotic output dtypes use the torch reference, which
    preserves the upstream ``cumsum(dim=0)`` semantics.
    """
    if not isinstance(mask, torch.Tensor):
        raise TypeError("mask must be a torch.Tensor")
    _require_inference("prepare_cu_seqlens_from_mask", mask)
    if mask.ndim < 2:
        raise ValueError("mask must have at least 2 dimensions [B, T]")
    if dtype is not None and not isinstance(dtype, torch.dtype):
        raise TypeError("dtype must be a torch.dtype or None")
    if implementation not in (None, "torch", "triton"):
        raise ValueError(
            f"implementation must be None, 'torch' or 'triton', got {implementation!r}"
        )

    triton_ok = (
        mask.ndim == 2
        and mask.dtype in _TRITON_DTYPES
        and dtype in _TRITON_OUT_DTYPES
    )

    if implementation == "torch":
        forward, _ = load_impl("prepare_cu_seqlens_from_mask", "torch")
        return forward(mask, dtype)
    if implementation == "triton":
        if mask.device.type != "npu":
            raise ValueError("implementation='triton' requires an NPU tensor")
        if not triton_ok:
            raise ValueError(
                "triton path requires a 2-D mask with dtype in "
                f"{_TRITON_DTYPES} and output dtype in {_TRITON_OUT_DTYPES}"
            )
        forward, _ = load_impl("prepare_cu_seqlens_from_mask", "triton")
        return forward(mask, dtype)

    if mask.device.type == "npu" and triton_ok:
        forward, _ = load_impl("prepare_cu_seqlens_from_mask")
        return forward(mask, dtype)
    forward, _ = load_impl("prepare_cu_seqlens_from_mask", "torch")
    return forward(mask, dtype)
