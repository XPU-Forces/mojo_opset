"""Fold freshly written A5 index-cache rows into their eight-row groups."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_FOLDED_GROUP_ROWS = 8
_INDEX_KEY_BYTES = 64
_INDEX_SCALE_BYTES = 4
_FOLDED_ROW_BYTES = _FOLDED_GROUP_ROWS * (_INDEX_KEY_BYTES + _INDEX_SCALE_BYTES)


def fold_indexer_cache_rows(
    cache: tuple[torch.Tensor, torch.Tensor],
    folded: torch.Tensor,
    slots: torch.Tensor,
    *,
    implementation: Optional[str] = None,
) -> None:
    """Copy ``[page, row]`` rows of ``cache`` into the folded group view, in place.

    ``cache`` is a ``(key, scale)`` pair of uint8 ``[P, R, 1, 64]`` / ``[P, R, 1, 4]``
    planes; ``slots`` is contiguous int32 ``[T, 2]`` where negative entries are
    skipped. ``folded`` is uint8 ``[P, R // 8, 1, 544]`` (eight 64-byte keys then
    eight 4-byte scales per group) and is updated in place.
    """
    key, scale = cache
    if slots.ndim != 2 or slots.shape[1] != 2 or slots.dtype != torch.int32:
        raise ValueError("folded A5 index cache requires int32 [T,2] page/row slots")
    if not slots.is_contiguous():
        raise ValueError("folded A5 index cache requires contiguous slots")
    if key.shape[-1] != _INDEX_KEY_BYTES or scale.shape[-1] != _INDEX_SCALE_BYTES:
        raise ValueError("A5 index cache must contain 64 key and 4 scale bytes per token")
    if key.shape[1] % _FOLDED_GROUP_ROWS:
        raise ValueError("A5 index page size must be divisible by eight")
    expected_folded = (key.shape[0], key.shape[1] // _FOLDED_GROUP_ROWS, 1, _FOLDED_ROW_BYTES)
    if folded.shape != expected_folded:
        raise ValueError("A5 folded index cache has incompatible shape")
    if slots.shape[0] == 0:
        return None
    _require_inference("fold_indexer_cache_rows", key, scale, folded)
    forward, _ = load_impl("fold_indexer_cache_rows", implementation)
    forward(cache, folded, slots)
    return None
