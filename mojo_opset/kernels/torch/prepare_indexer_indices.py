"""Eager reference for the indexer index post-processing (vllm DeepSeek V4.1 semantics)."""

import torch


def prepare_indexer_indices_fwd(
    selected: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    output: torch.Tensor,
    lengths: torch.Tensor,
    write_lengths: bool,
) -> None:
    """Filter the ordered top-k picks, sort them ascending and pad with ``-1``.

    ``indices[r, i]`` holds the i-th smallest valid pick of row ``r`` and the
    remaining slots are ``-1``; a pick is valid when ``0 <= pick < (positions[r]
    + 1) // compress_ratio``. ``lengths`` receives the number of valid picks per
    row when ``write_lengths`` is set.
    """
    visible = ((positions + 1) // compress_ratio).unsqueeze(-1)
    valid = (selected >= 0) & (selected < visible)
    sentinel = torch.iinfo(torch.int32).max
    sorted_picks = torch.where(valid, selected, sentinel).sort(dim=-1).values
    indices = torch.where(sorted_picks == sentinel, -1, sorted_picks)
    output.copy_(indices)
    if write_lengths:
        lengths.copy_(torch.sum(indices >= 0, dim=-1, keepdim=True, dtype=torch.int32))
