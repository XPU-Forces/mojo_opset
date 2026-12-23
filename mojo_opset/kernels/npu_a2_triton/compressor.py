"""Token-aligned C2 pooling and ring upkeep for Ascend A2 (Triton).

Ported from the vllm-ascend PCP path with the vllm-ascend facilities removed:
`triton` is imported directly, `STATE_RING_ROWS` is defined here, and
`torch_npu` is never required at import time.

Two kernels, launched on one stream in this order:

  K2 `_pool_kernel`         pair tokens by global even position, per-column
                            softmax along the pair, write the BF16 row at the
                            completing (odd) global position;
  K3 `_cache_update_kernel` copy `concat(kv, scores)` for the last
                            `min(used, 32)` tokens into the ring, FP32 verbatim.

K2 must precede K3: a request tail write lands on the same ring slot that its
own odd-start predecessor reads, so every read has to retire first.

Both kernels are blocked. One task owns a run of consecutive pairs (K2) or ring
rows (K3) of a single request, so each DMA moves `rows * HEAD_DIM * 4` bytes
instead of one row at a time. The unblocked form reaches only ~0.22 MBU at
HEAD_DIM 128, where a single row is a 512-byte transaction.
"""

import os

import torch
import triton
import triton.language as tl

STATE_RING_ROWS = 32
# Kernels may only read globals annotated as constexpr; the pairing ratio is
# fixed at 2 by the C2 contract, so bake it in rather than pass it per launch.
RATIO = tl.constexpr(2)

# Rows held by one task, chosen so a tile stays near 64 KB of UB across the two
# FP32 operands and their intermediates. HEAD_DIM is 128 or 512 by contract.
_POOL_PAIRS = {128: 16, 512: 8}
_WRITE_ROWS = {128: 16, 512: 16}


def _tile(table, width, override):
    """Tile height for `width`, overridable while tuning on a new part."""
    value = os.environ.get(override)
    if value:
        return int(value)
    return table.get(width, max(1, 4096 // width))


@triton.jit(do_not_specialize=["total_slots", "slots_per_request", "requests", "ring_blocks"])
def _pool_kernel(
    out_ptr,
    kv_ptr,
    score_ptr,
    cache_ptr,
    prev_rows_ptr,
    prev_index_ptr,
    meta_ptr,
    total_slots,
    slots_per_request,
    requests,
    ring_blocks,
    HEAD_DIM: tl.constexpr,
    CACHE_SIZE: tl.constexpr,
    PAIRS: tl.constexpr,
    HAS_PREV_ROWS: tl.constexpr,
):
    """Pool PAIRS consecutive global pairs per task."""
    pid = tl.program_id(0)
    offs_h = tl.arange(0, HEAD_DIM)
    lane = tl.arange(0, PAIRS)
    for task_id in range(pid, total_slots, tl.num_programs(0)):
        request = task_id // slots_per_request
        tile = task_id - request * slots_per_request
        start = tl.load(meta_ptr + request)
        used = tl.load(meta_ptr + requests + request)
        groups = (start + used) // RATIO - start // RATIO
        # A ring page holds 32 * 2 * HEAD_DIM FP32 elements; at page 65536 with
        # HEAD_DIM 512 the element offset passes INT32_MAX. Widen before use.
        block = tl.load(meta_ptr + 4 * requests + request).to(tl.int64)
        first = tile * PAIRS
        if (first < groups) & (block > 0) & (block < ring_blocks):
            base = tl.load(meta_ptr + 3 * requests + request).to(tl.int64)
            local = first + lane
            live = local < groups
            # The completing token of each pair sits at the odd global position.
            tail_pos = (start // RATIO + local) * RATIO + 1
            tail_row = base + tail_pos - start
            # Dead lanes are masked, but Ascend can form a DMA address before
            # the mask applies, so point them at a row this request owns.
            safe_tail = tl.where(live, tail_row, base)
            # residual == 1 only for the very first pair of an odd-start
            # request; that pair leading row is history, not kv[row - 1].
            residual = start - (start // RATIO) * RATIO
            lead_is_history = live & (local == 0) & (residual > 0)
            safe_lead = tl.where(lead_is_history, safe_tail, safe_tail - 1)

            score_tail = tl.load(score_ptr + safe_tail[:, None] * HEAD_DIM + offs_h[None, :])
            kv_tail = tl.load(kv_ptr + safe_tail[:, None] * HEAD_DIM + offs_h[None, :])
            score_lead = tl.load(score_ptr + safe_lead[:, None] * HEAD_DIM + offs_h[None, :])
            kv_lead = tl.load(kv_ptr + safe_lead[:, None] * HEAD_DIM + offs_h[None, :])

            if (tile == 0) & (residual > 0):
                # One extra row, read once per request rather than per pair.
                slot = (start - 1) % CACHE_SIZE
                ring = cache_ptr + (block * CACHE_SIZE + slot) * 2 * HEAD_DIM
                if HAS_PREV_ROWS:
                    prev_index = tl.load(prev_index_ptr + request).to(tl.int64)
                    if prev_index >= 0:
                        gathered = prev_rows_ptr + prev_index * 2 * HEAD_DIM
                        history_kv = tl.load(gathered + offs_h)
                        history_score = tl.load(gathered + HEAD_DIM + offs_h)
                    else:
                        history_kv = tl.load(ring + offs_h)
                        history_score = tl.load(ring + HEAD_DIM + offs_h)
                else:
                    history_kv = tl.load(ring + offs_h)
                    history_score = tl.load(ring + HEAD_DIM + offs_h)
                kv_lead = tl.where(lead_is_history[:, None], history_kv[None, :], kv_lead)
                score_lead = tl.where(lead_is_history[:, None], history_score[None, :], score_lead)

            # Softmax over a pair needs no reduction: two lanes, elementwise.
            peak = tl.maximum(score_lead, score_tail)
            weight_lead = tl.exp(score_lead - peak)
            weight_tail = tl.exp(score_tail - peak)
            pooled = (weight_lead * kv_lead + weight_tail * kv_tail) / (weight_lead + weight_tail)
            tl.store(
                out_ptr + tail_row[:, None] * HEAD_DIM + offs_h[None, :],
                pooled.to(tl.bfloat16),
                mask=live[:, None],
            )


@triton.jit(do_not_specialize=["total_slots", "slots_per_request", "requests", "ring_blocks"])
def _cache_update_kernel(
    kv_ptr,
    score_ptr,
    cache_ptr,
    meta_ptr,
    total_slots,
    slots_per_request,
    requests,
    ring_blocks,
    HEAD_DIM: tl.constexpr,
    CACHE_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Copy ROWS tail rows per task into the ring, FP32 verbatim."""
    pid = tl.program_id(0)
    offs_h = tl.arange(0, HEAD_DIM)
    lane = tl.arange(0, ROWS)
    for task_id in range(pid, total_slots, tl.num_programs(0)):
        request = task_id // slots_per_request
        tile = task_id - request * slots_per_request
        used = tl.load(meta_ptr + requests + request)
        tail = used if used < CACHE_SIZE else CACHE_SIZE
        block = tl.load(meta_ptr + 4 * requests + request).to(tl.int64)
        first = tile * ROWS
        if (first < tail) & (block > 0) & (block < ring_blocks):
            base = tl.load(meta_ptr + 3 * requests + request).to(tl.int64)
            start = tl.load(meta_ptr + request)
            index = first + lane
            live = index < tail
            offset = used - tail + index
            row = tl.where(live, base + offset, base)
            slot = (start + offset) % CACHE_SIZE
            target = cache_ptr + (block * CACHE_SIZE + slot)[:, None] * 2 * HEAD_DIM
            # A ring row is concat(kv_row, scores_row), so the two halves of one
            # slot are 2*HEAD_DIM apart and each store is HEAD_DIM*4 bytes. An
            # alternative that indexes lanes by (slot, half) makes the
            # destination run contiguous, but it has to read both operands for
            # every lane and that variant tripped 507034 (vector core timeout)
            # on the 256x128 and 512x128 shapes. Stability wins over the
            # transaction size; see the K3 section of the design note.
            tl.store(
                target + offs_h[None, :],
                tl.load(kv_ptr + row[:, None] * HEAD_DIM + offs_h[None, :]),
                mask=live[:, None],
            )
            tl.store(
                target + HEAD_DIM + offs_h[None, :],
                tl.load(score_ptr + row[:, None] * HEAD_DIM + offs_h[None, :]),
                mask=live[:, None],
            )


def compressor_from_projected_fwd(
    kv: torch.Tensor,
    scores: torch.Tensor,
    state_cache: torch.Tensor,
    metadata: torch.Tensor,
    out: torch.Tensor,
    max_query_len: int,
    num_cores: int,
    prev_rows,
    prev_row_indices,
) -> torch.Tensor:
    """Zero out, pool the completed pairs and, off the gathered path, age the ring."""
    out.zero_()
    tokens, width = kv.shape
    requests = metadata.shape[1]
    if tokens == 0 or requests == 0 or max_query_len == 0:
        return out
    ring_blocks = state_cache.shape[0]

    pairs = _tile(_POOL_PAIRS, width, "MOJO_COMPRESSOR_PAIRS")
    groups = triton.cdiv((max_query_len + 1) // 2, pairs)
    _pool_kernel[(min(num_cores, requests * groups),)](
        out,
        kv,
        scores,
        state_cache,
        prev_rows,
        prev_row_indices,
        metadata,
        requests * groups,
        groups,
        requests,
        ring_blocks,
        HEAD_DIM=width,
        CACHE_SIZE=STATE_RING_ROWS,
        PAIRS=pairs,
        HAS_PREV_ROWS=prev_rows is not None,
    )
    if prev_rows is not None:
        return out

    rows = _tile(_WRITE_ROWS, width, "MOJO_COMPRESSOR_ROWS")
    writes = triton.cdiv(min(max_query_len, STATE_RING_ROWS), rows)
    _cache_update_kernel[(min(num_cores, requests * writes),)](
        kv,
        scores,
        state_cache,
        metadata,
        requests * writes,
        writes,
        requests,
        ring_blocks,
        HEAD_DIM=width,
        CACHE_SIZE=STATE_RING_ROWS,
        ROWS=rows,
    )
    return out
