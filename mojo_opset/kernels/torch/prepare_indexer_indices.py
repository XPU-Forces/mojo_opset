"""Eager torch reference for the indexer index post-processing."""

import torch


def prepare_indexer_indices_fwd(
    selected: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    output: torch.Tensor,
    lengths: torch.Tensor,
    write_lengths: bool,
) -> None:
    """Filter valid picks, sort ascending, pad with ``-1``; write per-row valid counts if ``write_lengths``."""
    visible = ((positions + 1) // compress_ratio).unsqueeze(-1)
    valid = (selected >= 0) & (selected < visible)
    sentinel = torch.iinfo(torch.int32).max
    sorted_picks = torch.where(valid, selected, sentinel).sort(dim=-1).values
    indices = torch.where(sorted_picks == sentinel, -1, sorted_picks)
    output.copy_(indices)
    if write_lengths:
        lengths.copy_(torch.sum(indices >= 0, dim=-1, keepdim=True, dtype=torch.int32))
