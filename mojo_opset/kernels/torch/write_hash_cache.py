import torch


def write_hash_cache_fwd(
    input_ids: torch.Tensor,
    token_map: torch.Tensor,
    dead_mask: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache: torch.Tensor,
    dead_id: int,
) -> None:
    """Update ``cache`` in place: ``cache[slot] = dead_id if dead else token_map[id]``.

    Only rows with ``slot_mapping[i] >= 0`` are written; skipped rows are never
    read, so their ids may be junk (graph padding).
    """
    num_tokens = input_ids.shape[0]
    if num_tokens == 0:
        return
    slots = slot_mapping[:num_tokens].to(torch.int64)
    valid = slots >= 0
    # Skipped rows are never read by the kernel; clamp junk ids before the gather.
    ids = input_ids[:num_tokens].to(torch.int64).clamp(0, token_map.numel() - 1)
    values = torch.where(dead_mask[:num_tokens], dead_id, token_map[ids])
    cache[slots[valid]] = values[valid].to(cache.dtype)
