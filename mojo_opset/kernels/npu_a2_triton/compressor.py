"""Triton-Ascend implementation of token-aligned C2 compressor pooling.

The operator keeps the exact interface and numerical semantics of vllm-ascend's
projected compressor entry point while removing its vllm-ascend-only imports.
Two kernels are launched on the ring path:

* ``_pool_kernel`` (K2) pools completed global pairs into token-aligned BF16 rows.
* ``_cache_update_kernel`` (K3) copies the last ``min(used, 32)`` token rows per
  request into the FP32 ring state.  On the gathered predecessor path K2 is the
  only kernel and the ring state stays read-only.

Both kernels process a multi-row chunk per program so each program issues large
contiguous transfers.  Ring destinations use a scalar pivot plus an affine row
offset: a vector ``% 32`` in the address expression forces the Ascend backend to
scalarize the DMA descriptors and is several times slower.  Runtime extent
scalars are listed in ``do_not_specialize`` so shape changes do not produce
value-specialized kernel variants.
"""

import torch
import triton
import triton.language as tl

STATE_RING_ROWS = 32


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _pool_chunk_pairs(width: int, total_pairs: int, num_cores: int) -> int:
    """Pick a power-of-two pair chunk size for K2."""
    pairs = 8 if width <= 128 else 4
    # Keep enough programs to occupy the vector cores on small problems.
    while pairs > 1 and _cdiv(total_pairs, pairs) < num_cores:
        pairs //= 2
    return pairs


def _write_chunk_slots(width: int, total_slots: int, num_cores: int) -> int:
    """Pick a power-of-two ring-tail chunk size for K3."""
    slots = 32 if width <= 128 else 16
    while slots > 1 and _cdiv(total_slots, slots) < num_cores:
        slots //= 2
    return slots


@triton.jit
def _pool_tile_compute(score, kv_vals, PAIRS_PER_CHUNK: tl.constexpr, RATIO: tl.constexpr, HEAD_DIM: tl.constexpr):
    score_pairs = tl.reshape(score, (PAIRS_PER_CHUNK, RATIO, HEAD_DIM))
    kv_pairs = tl.reshape(kv_vals, (PAIRS_PER_CHUNK, RATIO, HEAD_DIM))
    score_max = tl.max(score_pairs, axis=1)
    weights = tl.exp(score_pairs - score_max[:, None, :])
    denom = tl.sum(weights, axis=1)
    return tl.sum((weights / denom[:, None, :]) * kv_pairs, axis=1)


@triton.jit(
    do_not_specialize=[
        "total_group_tasks",
        "chunks_per_batch",
        "num_batch",
        "num_cache_blocks",
        "num_tokens",
        "max_query_len",
    ]
)
def _pool_kernel(
    out_ptr,
    kv_ptr,
    score_ptr,
    cache_ptr,
    prev_rows_ptr,
    prev_row_indices_ptr,
    meta_ptr,  # Packed [start | used | out_base | seg_row_base | block]
    total_group_tasks,
    chunks_per_batch,
    num_batch,
    num_cache_blocks,
    num_tokens,
    max_query_len,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    RATIO: tl.constexpr,
    PAIRS_PER_CHUNK: tl.constexpr,
    HAS_PREV_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_h = tl.arange(0, HEAD_DIM)
    rows = tl.arange(0, RATIO * PAIRS_PER_CHUNK)
    pairs = tl.arange(0, PAIRS_PER_CHUNK)
    for task_id in range(pid, total_group_tasks, tl.num_programs(0)):
        batch = task_id // chunks_per_batch
        chunk_idx = task_id - batch * chunks_per_batch
        start_pos = tl.load(meta_ptr + batch)
        used_len = tl.load(meta_ptr + num_batch + batch)
        # A ring page is 32 * 2 * HEAD_DIM FP32 elements. At page 65536 the
        # element offset exceeds INT32_MAX; widen before pointer arithmetic.
        cache_row = tl.load(meta_ptr + 4 * num_batch + batch).to(tl.int64)
        valid_page = (cache_row > 0) & (cache_row < num_cache_blocks)
        residual = start_pos - (start_pos // RATIO) * RATIO
        groups_in_batch = (start_pos + used_len) // RATIO - start_pos // RATIO
        first_pair = chunk_idx * PAIRS_PER_CHUNK
        if valid_page & (first_pair < groups_in_batch):
            seg_row_base = tl.load(meta_ptr + 3 * num_batch + batch)
            valid_pairs = tl.minimum(PAIRS_PER_CHUNK, groups_in_batch - first_pair)
            pair_valid = pairs < valid_pairs

            if residual > 0 and first_pair == 0:
                # Odd start: the first pair reads one predecessor row from the
                # gathered rows or the ring, then the remaining pairs of this
                # chunk are ordinary in-segment pairs.
                if HAS_PREV_ROWS:
                    prev_row_idx = tl.load(prev_row_indices_ptr + batch).to(tl.int64)
                else:
                    prev_row_idx = -1
                for pair in tl.static_range(PAIRS_PER_CHUNK):
                    if pair < valid_pairs:
                        token_off = pair * RATIO
                        if pair == 0:
                            prev_slot = (start_pos - 1) % CACHE_SIZE
                            hist_ptr = cache_ptr + (cache_row * CACHE_SIZE + prev_slot) * 2 * HEAD_DIM
                            if HAS_PREV_ROWS:
                                if prev_row_idx >= 0:
                                    hist_ptr = prev_rows_ptr + prev_row_idx * 2 * HEAD_DIM
                            s0 = tl.load(hist_ptr + HEAD_DIM + offs_h)
                            k0 = tl.load(hist_ptr + offs_h)
                        else:
                            s0 = tl.load(score_ptr + (seg_row_base + token_off - 1) * HEAD_DIM + offs_h)
                            k0 = tl.load(kv_ptr + (seg_row_base + token_off - 1) * HEAD_DIM + offs_h)
                        s1 = tl.load(score_ptr + (seg_row_base + token_off) * HEAD_DIM + offs_h)
                        k1 = tl.load(kv_ptr + (seg_row_base + token_off) * HEAD_DIM + offs_h)
                        score_max = tl.maximum(s0, s1)
                        e0 = tl.exp(s0 - score_max)
                        e1 = tl.exp(s1 - score_max)
                        denom = e0 + e1
                        pooled = (e0 / denom) * k0 + (e1 / denom) * k1
                        out_row = seg_row_base + token_off
                        tl.store(out_ptr + out_row * HEAD_DIM + offs_h, pooled.to(tl.bfloat16))
            else:
                # All rows of this chunk are consecutive in KV/SCORES.
                src = seg_row_base + first_pair * RATIO - residual + rows
                out_off = (first_pair + pairs) * RATIO + 1 - residual
                if valid_pairs == PAIRS_PER_CHUNK:
                    # Full chunk: keep loads/stores unmasked so the backend emits
                    # large contiguous DMAs instead of scalarizing masked lanes.
                    score = tl.load(score_ptr + src[:, None] * HEAD_DIM + offs_h[None, :])
                    kv_vals = tl.load(kv_ptr + src[:, None] * HEAD_DIM + offs_h[None, :])
                    pooled = _pool_tile_compute(score, kv_vals, PAIRS_PER_CHUNK, RATIO, HEAD_DIM)
                    tl.store(
                        out_ptr + (seg_row_base + out_off)[:, None] * HEAD_DIM + offs_h[None, :],
                        pooled.to(tl.bfloat16),
                    )
                else:
                    row_valid = rows < valid_pairs * RATIO
                    # Ascend may form a DMA address for a masked lane before
                    # applying the load mask; keep unused rows inside the input.
                    src_safe = tl.where(row_valid, src, seg_row_base)
                    score = tl.load(
                        score_ptr + src_safe[:, None] * HEAD_DIM + offs_h[None, :],
                        mask=row_valid[:, None],
                        other=0.0,
                    )
                    kv_vals = tl.load(
                        kv_ptr + src_safe[:, None] * HEAD_DIM + offs_h[None, :],
                        mask=row_valid[:, None],
                        other=0.0,
                    )
                    pooled = _pool_tile_compute(score, kv_vals, PAIRS_PER_CHUNK, RATIO, HEAD_DIM)
                    out_rows = tl.where(pair_valid, seg_row_base + out_off, seg_row_base)
                    tl.store(
                        out_ptr + out_rows[:, None] * HEAD_DIM + offs_h[None, :],
                        pooled.to(tl.bfloat16),
                        mask=pair_valid[:, None],
                    )


@triton.jit
def _write_ring_segment(
    kv_ptr,
    score_ptr,
    cache_ptr,
    seg_row_base,
    used_len,
    tail_count,
    token_start,
    slot_base,
    length,
    cache_row,
    offs_h,
    slot_offsets,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SLOTS_PER_CHUNK: tl.constexpr,
):
    valid = slot_offsets < length
    token_in_seg = token_start + slot_offsets
    # Masked lanes must still name an in-range address on Ascend.
    proj_row = tl.where(valid, seg_row_base + token_in_seg, seg_row_base)
    slots = slot_base + slot_offsets.to(tl.int64)
    slots = tl.where(valid, slots, 0)
    kv_vals = tl.load(
        kv_ptr + proj_row[:, None] * HEAD_DIM + offs_h[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    score_vals = tl.load(
        score_ptr + proj_row[:, None] * HEAD_DIM + offs_h[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    dst = cache_ptr + (cache_row * CACHE_SIZE + slots[:, None]) * 2 * HEAD_DIM + offs_h[None, :]
    tl.store(dst, kv_vals, mask=valid[:, None])
    tl.store(dst + HEAD_DIM, score_vals, mask=valid[:, None])


@triton.jit
def _write_ring_segment_full(
    kv_ptr,
    score_ptr,
    cache_ptr,
    seg_row_base,
    used_len,
    tail_count,
    token_start,
    slot_base,
    cache_row,
    offs_h,
    slot_offsets,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    token_in_seg = token_start + slot_offsets
    proj_row = seg_row_base + token_in_seg
    slots = slot_base + slot_offsets.to(tl.int64)
    kv_vals = tl.load(kv_ptr + proj_row[:, None] * HEAD_DIM + offs_h[None, :])
    score_vals = tl.load(score_ptr + proj_row[:, None] * HEAD_DIM + offs_h[None, :])
    dst = cache_ptr + (cache_row * CACHE_SIZE + slots[:, None]) * 2 * HEAD_DIM + offs_h[None, :]
    tl.store(dst, kv_vals)
    tl.store(dst + HEAD_DIM, score_vals)


@triton.jit(
    do_not_specialize=[
        "total_write_tasks",
        "chunks_per_batch",
        "num_batch",
        "num_cache_blocks",
        "num_tokens",
        "max_query_len",
    ]
)
def _cache_update_kernel(
    kv_ptr,
    score_ptr,
    cache_ptr,
    meta_ptr,
    total_write_tasks,
    chunks_per_batch,
    num_batch,
    num_cache_blocks,
    num_tokens,
    max_query_len,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SLOTS_PER_CHUNK: tl.constexpr,
    PROTECT_NULL: tl.constexpr = True,
):
    pid = tl.program_id(0)
    offs_h = tl.arange(0, HEAD_DIM)
    slot_offsets = tl.arange(0, SLOTS_PER_CHUNK)
    for task_id in range(pid, total_write_tasks, tl.num_programs(0)):
        batch = task_id // chunks_per_batch
        chunk_idx = task_id - batch * chunks_per_batch
        used_len = tl.load(meta_ptr + num_batch + batch)
        tail_count = tl.minimum(used_len, CACHE_SIZE)
        chunk_start = chunk_idx * SLOTS_PER_CHUNK
        # Keep the cache element offset 64-bit for high physical page IDs.
        cache_row = tl.load(meta_ptr + 4 * num_batch + batch).to(tl.int64)
        valid_page = (cache_row > 0) & (cache_row < num_cache_blocks)
        if PROTECT_NULL:
            valid_page = valid_page & (chunk_start < tail_count)
        else:
            valid_page = chunk_start < tail_count
        if valid_page:
            seg_row_base = tl.load(meta_ptr + 3 * num_batch + batch)
            start_pos = tl.load(meta_ptr + batch)
            chunk_len = tl.minimum(SLOTS_PER_CHUNK, tail_count - chunk_start)
            token_start = used_len - tail_count + chunk_start
            # Scalar pivot: each wrapped segment then uses affine row offsets.
            slot_base = ((start_pos + token_start) % CACHE_SIZE).to(tl.int64)
            first_len = tl.minimum(chunk_len, CACHE_SIZE - slot_base)
            if (chunk_len == SLOTS_PER_CHUNK) & (first_len == SLOTS_PER_CHUNK):
                _write_ring_segment_full(
                    kv_ptr,
                    score_ptr,
                    cache_ptr,
                    seg_row_base,
                    used_len,
                    tail_count,
                    token_start,
                    slot_base,
                    cache_row,
                    offs_h,
                    slot_offsets,
                    CACHE_SIZE,
                    HEAD_DIM,
                )
            else:
                _write_ring_segment(
                    kv_ptr,
                    score_ptr,
                    cache_ptr,
                    seg_row_base,
                    used_len,
                    tail_count,
                    token_start,
                    slot_base,
                    first_len,
                    cache_row,
                    offs_h,
                    slot_offsets,
                    CACHE_SIZE,
                    HEAD_DIM,
                    SLOTS_PER_CHUNK,
                )
                rest_len = chunk_len - first_len
                if rest_len > 0:
                    _write_ring_segment(
                        kv_ptr,
                        score_ptr,
                        cache_ptr,
                        seg_row_base,
                        used_len,
                        tail_count,
                        token_start + first_len,
                        0,
                        rest_len,
                        cache_row,
                        offs_h,
                        slot_offsets,
                        CACHE_SIZE,
                        HEAD_DIM,
                        SLOTS_PER_CHUNK,
                    )


def compressor_from_projected_fwd(
    kv,
    scores,
    state_cache,
    metadata,
    out,
    max_query_len,
    num_cores,
    prev_rows,
    prev_row_indices,
):
    """Pool completed pairs into ``out`` and update the ring unless gathered."""
    if kv.device.type != "npu":
        raise ValueError("Projected Triton compressor requires an NPU")
    out.zero_()
    tokens, width = kv.shape
    requests = metadata.shape[1]
    if tokens == 0 or requests == 0 or max_query_len == 0:
        return out

    max_groups = (max_query_len + 1) // 2
    total_pairs = requests * max_groups
    pairs_per_chunk = _pool_chunk_pairs(width, total_pairs, num_cores)
    chunks_per_batch = _cdiv(max_groups, pairs_per_chunk)
    total_group_tasks = requests * chunks_per_batch
    num_blocks = state_cache.shape[0]
    # Same-stream launch order is required: residual reads precede ring writes.
    _pool_kernel[(min(num_cores, total_group_tasks),)](
        out,
        kv,
        scores,
        state_cache,
        prev_rows,
        prev_row_indices,
        metadata,
        total_group_tasks,
        chunks_per_batch,
        requests,
        num_blocks,
        tokens,
        max_query_len,
        CACHE_SIZE=STATE_RING_ROWS,
        HEAD_DIM=width,
        RATIO=2,
        PAIRS_PER_CHUNK=pairs_per_chunk,
        HAS_PREV_ROWS=prev_rows is not None,
    )
    if prev_rows is not None:
        return out

    max_write_slots = min(max_query_len, STATE_RING_ROWS)
    total_slots = requests * max_write_slots
    slots_per_chunk = _write_chunk_slots(width, total_slots, num_cores)
    write_chunks_per_batch = _cdiv(max_write_slots, slots_per_chunk)
    total_write_tasks = requests * write_chunks_per_batch
    _cache_update_kernel[(min(num_cores, total_write_tasks),)](
        kv,
        scores,
        state_cache,
        metadata,
        total_write_tasks,
        write_chunks_per_batch,
        requests,
        num_blocks,
        tokens,
        max_query_len,
        CACHE_SIZE=STATE_RING_ROWS,
        HEAD_DIM=width,
        SLOTS_PER_CHUNK=slots_per_chunk,
        PROTECT_NULL=True,
    )
    return out
