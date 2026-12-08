"""Decode-step key-pool update: roll the tail ring and compress completed pools."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_OP = "kpool_decode_update_and_maybe_write_cache_batched"
_ACT_DTYPES = (torch.bfloat16, torch.float16)
_INDEX_DTYPES = (torch.int32, torch.int64)


def kpool_decode_update_and_maybe_write_cache_batched(
    key: torch.Tensor,
    slot_score: torch.Tensor,
    ape: torch.Tensor,
    pool_cache: torch.Tensor,
    tail_cache: torch.Tensor,
    tail_slot_mapping: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    pool_size: int,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Roll one decode step of the key-pool tail ring and compress completed pools.

    Every token stashes its key and gate into its request's tail ring; a pool is
    compressed and written to ``pool_cache`` only when its last token arrives, so
    the pool cache is written at most once per ``pool_size`` tokens.

    Shapes and dtypes:

    * ``key`` / ``slot_score``: ``[requests, next_n, head_dim]`` bf16 or fp16,
      unit stride in the last dimension; ``head_dim`` must be positive.
      ``slot_score`` is the learned pool gate.
    * ``ape``: ``[pool_size, head_dim]`` fp32, the learned per-slot position bias.
    * ``pool_cache``: ``[pages, block, head_dim]``, same dtype as ``key``.
    * ``tail_cache``: ``[pages, 2, ring, head_dim]``, same dtype as ``key``; half 0
      holds keys, half 1 holds gates. ``ring`` must be a multiple of ``pool_size``
      and at least ``pool_size``, so that the ring splits into ``pool_size``-wide
      segments and each pool stays inside one segment instead of straddling two.
    * ``tail_slot_mapping`` / ``slot_mapping`` / ``positions``: ``[requests, next_n]``
      int32 or int64. ``tail_slot_mapping`` is token granular
      (``block * ring + position % ring``); the call consumes only its high bits
      (``// ring``) and takes the in-ring offset from ``positions % ring``.
      ``slot_mapping`` is pool granular. A negative entry disables part of the
      step for that token: ``positions == -1`` makes it fully inactive (no pool
      completion and no tail write), ``tail_slot_mapping == -1`` skips only the
      tail write, and ``slot_mapping == -1`` skips only the pool write.

    Per request, tokens are visited in ``next_n`` index order; correctness
    requires ``positions`` to advance by 1 per token:

    1. when ``position % pool_size == pool_size - 1`` and ``slot_mapping >= 0``,
       the pool's ``pool_size`` tokens are read back (the current token from the
       arguments, the others from the tail ring), weighted by a per-channel
       softmax of ``slot_score + ape``, and the weighted sum is written to
       ``pool_cache`` at ``slot_mapping``;
    2. the current token's key and gate are then stashed into the tail ring at
       ``position % ring``.

    Slots and ring positions must stay inside the caches; they are a precondition
    rather than a checked invariant. Within one launch, a pool row must be written
    by a single ``(request, token)`` and a tail block must be written by a single
    request's token stream; sharing a physical slot across requests violates the
    caller's invariant and races across programs. ``tail_cache`` is state across
    calls: a pool completing at a launch's first tokens reads the
    ``pool_size - 1`` ring slots the previous launch stashed, so a tail block must
    keep serving one active request stream. A token that completes a pool must
    carry a valid ``tail_slot_mapping`` entry for its own request's tail block,
    because the pool's other tokens are read back from that block. Both caches are
    written in place and ``pool_cache`` is returned.
    """
    _require_inference(_OP, key, slot_score, ape, pool_cache, tail_cache)
    if not isinstance(pool_size, int) or isinstance(pool_size, bool) or pool_size < 1:
        raise ValueError("pool_size must be a positive int")
    if key.ndim != 3 or key.dtype not in _ACT_DTYPES:
        raise ValueError("key must be a [requests, next_n, head_dim] bf16/fp16 tensor")
    if key.stride(-1) != 1:
        raise ValueError("key must have unit stride in the last dimension")
    head_dim = key.shape[-1]
    if head_dim < 1:
        raise ValueError("head_dim must be positive")
    if slot_score.shape != key.shape or slot_score.dtype != key.dtype:
        raise ValueError("slot_score must match key in shape and dtype")
    if slot_score.stride(-1) != 1:
        raise ValueError("slot_score must have unit stride in the last dimension")
    if ape.shape != (pool_size, head_dim) or ape.dtype != torch.float32:
        raise ValueError("ape must be an fp32 [pool_size, head_dim] tensor")
    if ape.stride(-1) != 1:
        raise ValueError("ape must have unit stride in the last dimension")
    if pool_cache.ndim != 3 or pool_cache.shape[-1] != head_dim or pool_cache.dtype != key.dtype:
        raise ValueError("pool_cache must be a [pages, block, head_dim] tensor with key's dtype")
    if pool_cache.stride(-1) != 1:
        raise ValueError("pool_cache must have unit stride in the last dimension")
    if tail_cache.ndim != 4 or tail_cache.shape[1] != 2 or tail_cache.shape[3] != head_dim:
        raise ValueError("tail_cache must be a [pages, 2, ring, head_dim] tensor")
    if tail_cache.dtype != key.dtype:
        raise ValueError("tail_cache must have key's dtype")
    if tail_cache.stride(-1) != 1:
        raise ValueError("tail_cache must have unit stride in the last dimension")
    ring = tail_cache.shape[2]
    if ring < pool_size or ring % pool_size != 0:
        raise ValueError("tail_cache ring must be a multiple of pool_size and at least pool_size")
    if pool_cache.shape[0] < 1 or pool_cache.shape[1] < 1 or tail_cache.shape[0] < 1:
        raise ValueError("pool_cache pages/block and tail_cache pages must be at least 1")
    for name, tensor in (
        ("tail_slot_mapping", tail_slot_mapping),
        ("slot_mapping", slot_mapping),
        ("positions", positions),
    ):
        if tensor.shape != key.shape[:2] or tensor.dtype not in _INDEX_DTYPES:
            raise ValueError(f"{name} must be a [requests, next_n] int32/int64 tensor")
    for name, tensor in (
        ("slot_score", slot_score),
        ("ape", ape),
        ("pool_cache", pool_cache),
        ("tail_cache", tail_cache),
        ("tail_slot_mapping", tail_slot_mapping),
        ("slot_mapping", slot_mapping),
        ("positions", positions),
    ):
        if tensor.device != key.device:
            raise ValueError(f"{name} must be on the key device")
    forward, _ = load_impl(_OP, implementation)
    forward(
        key,
        slot_score,
        ape,
        pool_cache,
        tail_cache,
        tail_slot_mapping,
        slot_mapping,
        positions,
        pool_size,
    )
    return pool_cache
