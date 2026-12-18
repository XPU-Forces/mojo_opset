"""Per-row valid lengths from a padded attention mask."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_TRITON_DTYPES = (torch.bool, torch.uint8, torch.int32, torch.int64)


def prepare_lens_from_mask(
    mask: torch.Tensor,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Return the number of valid tokens per row: ``mask.sum(dim=-1, dtype=int32)``.

    ``mask`` is a bool (or 0/1 integer) tensor of shape ``[..., T]``; the result
    is int32 with shape ``[...]``. The reduction is always over the last dim.
    ``implementation`` is ``None`` (auto), ``"torch"`` or ``"triton"``.
    """
    if not isinstance(mask, torch.Tensor):
        raise TypeError("mask must be a torch.Tensor")
    _require_inference("prepare_lens_from_mask", mask)
    if mask.ndim < 1:
        raise ValueError("mask must have at least one dimension")
    if implementation not in (None, "torch", "triton"):
        raise ValueError(
            f"implementation must be None, 'torch' or 'triton', got {implementation!r}"
        )

    if implementation == "torch":
        forward, _ = load_impl("prepare_lens_from_mask", "torch")
        return forward(mask)
    if implementation == "triton":
        if mask.device.type != "npu":
            raise ValueError("implementation='triton' requires an NPU tensor")
        if mask.dtype not in _TRITON_DTYPES:
            raise ValueError(
                f"triton path supports {_TRITON_DTYPES}, got {mask.dtype}"
            )
        forward, _ = load_impl("prepare_lens_from_mask", "triton")
        return forward(mask)

    if mask.device.type == "npu" and mask.dtype in _TRITON_DTYPES:
        forward, _ = load_impl("prepare_lens_from_mask")
        return forward(mask)
    forward, _ = load_impl("prepare_lens_from_mask", "torch")
    return forward(mask)
