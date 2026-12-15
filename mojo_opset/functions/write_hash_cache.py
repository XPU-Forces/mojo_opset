"""In-place Engram hash-cache slot writes."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def write_hash_cache(
    input_ids: torch.Tensor,
    token_map: torch.Tensor,
    dead_mask: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache: torch.Tensor,
    *,
    dead_id: int = -1,
    implementation: Optional[str] = None,
):
    """Write the compressed id of each token into its slot cache entry.

    For every row ``i`` with ``slot_mapping[i] >= 0``, stores
    ``token_map[input_ids[i]]`` (or ``dead_id`` when ``dead_mask[i]`` is true)
    into ``cache[slot_mapping[i]]``. Rows with a negative slot (graph padding)
    are neither read nor written. Slots must be unique: a physical KV slot is
    written at most once per forward. The cache is updated in place and returned.

    Args:
        input_ids: ``[num_tokens]`` int32/int64 token ids (any stride).
        token_map: ``[vocab]`` int32 compressed-vocab lookup table.
        dead_mask: ``[num_tokens]`` bool, True for tokens that break n-grams.
        slot_mapping: at least ``num_tokens`` int32/int64 slots into ``cache``;
            -1 skips the row.
        cache: contiguous 1-D int32 slot-keyed history, updated in place.
        dead_id: Value stored for dead tokens.
        implementation: Optional provider override.
    """
    if input_ids.ndim != 1:
        raise ValueError("input_ids must be 1-D")
    num_tokens = input_ids.shape[0]
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must be int32 or int64")
    if token_map.ndim != 1 or token_map.dtype != torch.int32:
        raise ValueError("token_map must be 1-D int32")
    if token_map.numel() == 0:
        raise ValueError("token_map must be non-empty")
    if not token_map.is_contiguous():
        raise ValueError("token_map must be contiguous")
    if dead_mask.ndim != 1 or dead_mask.shape[0] != num_tokens:
        raise ValueError("dead_mask must be 1-D with length num_tokens")
    if dead_mask.dtype != torch.bool:
        raise ValueError("dead_mask must be bool")
    if slot_mapping.ndim != 1:
        raise ValueError("slot_mapping must be 1-D")
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError("slot_mapping must be int32 or int64")
    if slot_mapping.numel() < num_tokens:
        raise ValueError("slot_mapping must have at least num_tokens elements")
    if cache.dtype != torch.int32 or cache.ndim != 1 or not cache.is_contiguous():
        raise ValueError("cache must be a contiguous 1-D int32 tensor")
    device = input_ids.device
    if any(t.device != device for t in (token_map, dead_mask, slot_mapping, cache)):
        raise ValueError("all tensors must be on the same device")
    _require_inference("write_hash_cache", input_ids, token_map, dead_mask, slot_mapping, cache)
    forward, _ = load_impl("write_hash_cache", implementation)
    forward(input_ids, token_map, dead_mask, slot_mapping, cache, dead_id)
    return cache
