"""Torch reference: ``mask.sum(dim=-1, dtype=torch.int32)``."""

import torch


def prepare_lens_from_mask_fwd(mask: torch.Tensor) -> torch.Tensor:
    """Return the number of non-zero elements per row of ``mask``."""
    return mask.sum(dim=-1, dtype=torch.int32)
