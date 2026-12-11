"""Eager reference for the decode-step key-pool tail update and pool compression.

The pooling follows the reference model: a per-channel softmax over the pool's
gates plus the learned position bias, computed in FP32 and cast back to the
storage dtype before the weighted sum, so every product is rounded to that dtype
and the sum accumulates in FP32.
"""

import torch


def kpool_decode_update_and_maybe_write_cache_batched_fwd(
    key,
    slot_score,
    ape,
    pool_cache,
    tail_cache,
    tail_slot_mapping,
    slot_mapping,
    positions,
    pool_size,
):
    num_requests, next_n, _ = key.shape
    if num_requests == 0 or next_n == 0:
        return None
    ring = tail_cache.shape[2]
    block = pool_cache.shape[1]
    for t in range(next_n):
        pos = positions[:, t].to(torch.int64)
        loc = slot_mapping[:, t].to(torch.int64)
        tail_slot = tail_slot_mapping[:, t].to(torch.int64)
        safe_pos = pos.clamp_min(0)
        slot = safe_pos % pool_size
        phys = safe_pos % ring
        tail_block = tail_slot.clamp_min(0) // ring

        completes = (pos >= 0) & (loc >= 0) & (slot == pool_size - 1)
        rows = completes.nonzero().flatten()
        if rows.numel():
            start = safe_pos[rows] - slot[rows]
            keys = []
            gates = []
            for i in range(pool_size):
                ring_slot = (start + i) % ring
                current = (i == slot[rows]).unsqueeze(-1)
                keys.append(torch.where(current, key[rows, t], tail_cache[tail_block[rows], 0, ring_slot]))
                gates.append(
                    torch.where(current, slot_score[rows, t], tail_cache[tail_block[rows], 1, ring_slot])
                )
            keys = torch.stack(keys, dim=1)
            gates = torch.stack(gates, dim=1)
            probs = torch.softmax(gates.float() + ape.float().unsqueeze(0), dim=1).to(key.dtype)
            pooled = (probs * keys).sum(dim=1)
            pool_cache[loc[rows] // block, loc[rows] % block] = pooled

        rows = ((pos >= 0) & (tail_slot >= 0)).nonzero().flatten()
        if rows.numel():
            tail_cache[tail_block[rows], 0, phys[rows]] = key[rows, t]
            tail_cache[tail_block[rows], 1, phys[rows]] = slot_score[rows, t]
    return None
