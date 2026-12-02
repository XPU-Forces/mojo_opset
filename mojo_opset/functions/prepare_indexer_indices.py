"""Index post-processing for the DeepSeek V4.1 sparse-MLA indexer."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def prepare_indexer_indices(
    selected: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    output: Optional[torch.Tensor] = None,
    *,
    lengths_output: Optional[torch.Tensor] = None,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Filter, sort and pad the indexer's ordered top-k picks.

    ``output[r]`` holds the valid picks of row ``r`` in ascending order followed
    by ``-1`` padding; a pick is valid when ``0 <= pick < (positions[r] + 1) //
    compress_ratio``. ``selected`` is an int32 ``[num_tokens, top_k]`` tensor
    (graph-stable buffer in production) and is not modified; ``positions`` is a
    1D int32/int64 ``[num_tokens]`` tensor. ``compress_ratio`` is 1 or 2 and
    ``top_k`` must not exceed 2048. Every valid pick is returned, so the row
    requires ``visible = (positions + 1) // compress_ratio <= 2**31 - 1`` —
    beyond that the row padding would count toward the lengths output.
    ``output`` is an optional int32 ``[num_tokens, top_k]`` contiguous buffer on
    the same device that is written in place and returned; ``lengths_output``
    is an optional int32 ``[num_tokens, 1]`` contiguous buffer that receives
    the number of valid picks per row.
    """
    _require_inference("prepare_indexer_indices", selected, positions)
    if selected.dtype != torch.int32 or selected.ndim != 2:
        raise ValueError("selected must be an int32 [num_tokens, top_k] tensor")
    num_rows, top_k = selected.shape
    if not 1 <= top_k <= 2048:
        raise ValueError("top_k must be within [1, 2048]")
    if compress_ratio not in (1, 2):
        raise ValueError("compress_ratio must be 1 or 2")
    if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("positions must be a 1D int32/int64 tensor")
    if positions.numel() != num_rows:
        raise ValueError("positions must hold one entry per token")
    if positions.device != selected.device:
        raise ValueError("positions and selected must be on the same device")
    if output is not None:
        if output.dtype != torch.int32 or output.shape != selected.shape:
            raise ValueError("output must be an int32 [num_tokens, top_k] tensor")
        if not output.is_contiguous():
            raise ValueError("output must be contiguous")
        if output.device != selected.device:
            raise ValueError("output and selected must be on the same device")
    if lengths_output is not None:
        if lengths_output.dtype != torch.int32 or lengths_output.shape != (num_rows, 1):
            raise ValueError("lengths_output must be an int32 [num_tokens, 1] tensor")
        if not lengths_output.is_contiguous():
            raise ValueError("lengths_output must be contiguous")
        if lengths_output.device != selected.device:
            raise ValueError("lengths_output and selected must be on the same device")
    if output is None:
        output = torch.empty_like(selected)
    lengths = output if lengths_output is None else lengths_output
    write_lengths = lengths_output is not None
    forward, _ = load_impl("prepare_indexer_indices", implementation)
    forward(selected, positions, int(compress_ratio), output, lengths, write_lengths)
    return output
