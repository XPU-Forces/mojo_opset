"""Torch reference: ``F.pad(lens.cumsum(dim=0, dtype), (1, 0))``."""

import torch
import torch.nn.functional as F

from .prepare_lens_from_mask import prepare_lens_from_mask_fwd


def prepare_cu_seqlens_from_mask_fwd(
    mask: torch.Tensor,
    dtype: torch.dtype | None = torch.int32,
) -> torch.Tensor:
    """Return cumulative sequence boundaries with a leading zero."""
    lens = prepare_lens_from_mask_fwd(mask)
    if dtype is None:
        dtype = lens.dtype
    return F.pad(lens.cumsum(dim=0, dtype=dtype), (1, 0))
