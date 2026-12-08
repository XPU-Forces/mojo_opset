"""Ascend A2 (910B) Triton decode-step key-pool tail update and pool compression.

One program per request walks that request's ``next_n`` tokens in index order:
the order is part of the semantics, because a pool completing at token ``t``
reads the ring slots that tokens ``< t`` of the same request stashed during the
same launch. Correctness requires ``positions`` to advance by 1 per token.
Requests are independent, so the grid is the request count.

The pool is gathered as one ``[POOL_POW2, head_dim]`` tile, so the per-channel
softmax and the weighted sum are reductions over the tile's first axis. Lanes
past ``pool_size`` are masked to ``-inf`` and drop out of both reductions.
"""

import torch
import triton
import triton.language as tl
from mojo_opset.kernels._npu_triton_utils import libentry


@libentry()
@triton.jit
def _kpool_decode_update_kernel(
    key_ptr,
    score_ptr,
    ape_ptr,
    pool_ptr,
    tail_ptr,
    tail_slot_ptr,
    slot_ptr,
    pos_ptr,
    key_stride_b,
    key_stride_t,
    score_stride_b,
    score_stride_t,
    ape_stride_p,
    pool_stride_page,
    pool_stride_row,
    tail_stride_block,
    tail_stride_half,
    tail_stride_ring,
    tail_slot_stride_b,
    tail_slot_stride_t,
    slot_stride_b,
    slot_stride_t,
    pos_stride_b,
    pos_stride_t,
    NEXT_N,
    POOL_SIZE: tl.constexpr,
    POOL_POW2: tl.constexpr,
    RING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    dim_mask = offs < HEAD_DIM
    dtype = key_ptr.dtype.element_ty

    for t in tl.range(0, NEXT_N):
        step = t.to(tl.int64)
        key = tl.load(key_ptr + req * key_stride_b + step * key_stride_t + offs, mask=dim_mask, other=0.0)
        score = tl.load(score_ptr + req * score_stride_b + step * score_stride_t + offs, mask=dim_mask, other=0.0)

        cache_loc = tl.load(slot_ptr + req * slot_stride_b + step * slot_stride_t).to(tl.int64)
        pos = tl.load(pos_ptr + req * pos_stride_b + step * pos_stride_t).to(tl.int64)
        tail_slot = tl.load(tail_slot_ptr + req * tail_slot_stride_b + step * tail_slot_stride_t).to(tl.int64)

        safe_pos = tl.maximum(pos, 0)
        slot = safe_pos % POOL_SIZE
        phys = safe_pos % RING
        block_base = (tl.maximum(tail_slot, 0) // RING) * tail_stride_block

        if (cache_loc >= 0) & (pos >= 0) & (slot == POOL_SIZE - 1):
            pool_offs = tl.arange(0, POOL_POW2)
            pool_valid = pool_offs < POOL_SIZE
            ring_slot = ((safe_pos - slot) + pool_offs) % RING
            row_offs = ring_slot[:, None] * tail_stride_ring + offs[None, :]
            tile_mask = pool_valid[:, None] & dim_mask[None, :]
            current = (pool_offs == slot)[:, None]

            gates = tl.load(tail_ptr + block_base + tail_stride_half + row_offs, mask=tile_mask, other=0.0)
            gates = tl.where(current, score[None, :], gates).to(tl.float32)
            bias = tl.load(ape_ptr + pool_offs[:, None] * ape_stride_p + offs[None, :], mask=tile_mask, other=0.0)
            logits = tl.where(tile_mask, gates + bias, -float("inf"))

            max_score = tl.max(logits, axis=0)
            weights = tl.exp(logits - max_score[None, :])
            probs = (weights / tl.sum(weights, axis=0)[None, :]).to(dtype).to(tl.float32)

            keys = tl.load(tail_ptr + block_base + row_offs, mask=tile_mask, other=0.0)
            keys = tl.where(current, key[None, :], keys).to(tl.float32)
            pooled = tl.sum((probs * keys).to(dtype).to(tl.float32), axis=0)

            page = cache_loc // BLOCK_SIZE
            row = cache_loc % BLOCK_SIZE
            tl.store(pool_ptr + page * pool_stride_page + row * pool_stride_row + offs, pooled.to(dtype), mask=dim_mask)

        # Stash after the completion read, so the ring keeps this token for the
        # next pool without the read above depending on its own store.
        update_mask = dim_mask & (pos >= 0) & (tail_slot >= 0)
        tl.store(tail_ptr + block_base + phys * tail_stride_ring + offs, key, mask=update_mask)
        tl.store(tail_ptr + block_base + tail_stride_half + phys * tail_stride_ring + offs, score, mask=update_mask)


def _kpool_decode_update_impl(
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
    num_requests, next_n, head_dim = key.shape
    if num_requests == 0 or next_n == 0:
        return
    _kpool_decode_update_kernel[(num_requests,)](
        key,
        slot_score,
        ape,
        pool_cache,
        tail_cache,
        tail_slot_mapping,
        slot_mapping,
        positions,
        key.stride(0),
        key.stride(1),
        slot_score.stride(0),
        slot_score.stride(1),
        ape.stride(0),
        pool_cache.stride(0),
        pool_cache.stride(1),
        tail_cache.stride(0),
        tail_cache.stride(1),
        tail_cache.stride(2),
        tail_slot_mapping.stride(0),
        tail_slot_mapping.stride(1),
        slot_mapping.stride(0),
        slot_mapping.stride(1),
        positions.stride(0),
        positions.stride(1),
        next_n,
        POOL_SIZE=pool_size,
        POOL_POW2=triton.next_power_of_2(pool_size),
        RING=tail_cache.shape[2],
        BLOCK_SIZE=pool_cache.shape[1],
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
    )


@torch.library.custom_op(
    "mojo_npu_triton_a2::kpool_decode_update_and_maybe_write_cache_batched_fwd",
    mutates_args=("pool_cache", "tail_cache"),
)
def kpool_decode_update_and_maybe_write_cache_batched_fwd(
    key: torch.Tensor,
    slot_score: torch.Tensor,
    ape: torch.Tensor,
    pool_cache: torch.Tensor,
    tail_cache: torch.Tensor,
    tail_slot_mapping: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    pool_size: int,
) -> None:
    _kpool_decode_update_impl(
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


@kpool_decode_update_and_maybe_write_cache_batched_fwd.register_fake
def _kpool_decode_update_fake(
    key, slot_score, ape, pool_cache, tail_cache, tail_slot_mapping, slot_mapping, positions, pool_size
) -> None:
    return None
