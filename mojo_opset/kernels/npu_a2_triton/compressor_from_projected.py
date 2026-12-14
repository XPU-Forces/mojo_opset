"""Vector kernels for token-aligned C2 pooling and projected ring updates."""

import triton
import triton.language as tl

STATE_RING_ROWS = 32
RATIO = 2


@triton.jit
def _pool_pair(k0, k1, s0, s1):
    score_max = tl.maximum(s0, s1)
    e0 = tl.exp(s0 - score_max)
    e1 = tl.exp(s1 - score_max)
    denominator = e0 + e1
    weight0 = e0 / denominator
    weight1 = e1 / denominator
    return (weight0 * k0 + weight1 * k1).to(tl.bfloat16)


@triton.jit(do_not_specialize=["R", "B", "tiles_per_program", "programs_per_request"])
def _pool_kernel(
    kv,
    scores,
    ring,
    metadata,
    out,
    prev_rows,
    prev_indices,
    R,
    B,
    tiles_per_program,
    programs_per_request,
    D: tl.constexpr,
    RING_ROWS: tl.constexpr,
    PAIR: tl.constexpr,
    CHUNK_PAIRS: tl.constexpr,
    GATHERED: tl.constexpr,
    write_pages,
    PLAN_REQUEST_TILE: tl.constexpr,
):
    cols = tl.arange(0, D)
    pid = tl.program_id(0)
    partition = pid % programs_per_request
    if PLAN_REQUEST_TILE:
        request_lanes = tl.arange(0, PLAN_REQUEST_TILE)
        all_pages = tl.load(metadata + 4 * R + request_lanes, request_lanes < R, other=0)
    for request in range(pid // programs_per_request, R, tl.num_programs(0) // programs_per_request):
        page = tl.load(metadata + 4 * R + request)
        used = tl.load(metadata + R + request)
        valid_request = (page > 0) & (page < B) & (used > 0)
        if PLAN_REQUEST_TILE:
            if partition == 0:
                # Encode shared pages as negative to keep the common K3 path
                # free of a vector page-table scan.
                later = (request_lanes > request) & (all_pages == page)
                shared = tl.sum(later.to(tl.int32), 0) != 0
                encoded = tl.where(shared, -page, page)
                tl.store(write_pages + request, tl.where(valid_request, encoded, 0))
        if valid_request:
            start = tl.load(metadata + request)
            base = tl.load(metadata + 3 * R + request).to(tl.int64) * D
            residual = start % PAIR
            if (partition == 0) & (residual != 0):
                slot = (start - 1) & (RING_ROWS - 1)
                history = (page.to(tl.int64) * RING_ROWS + slot) * (2 * D)
                history_cols = tl.arange(0, 2 * D)
                if GATHERED:
                    predecessor = tl.load(prev_indices + request)
                    if predecessor >= 0:
                        previous = tl.load(prev_rows + predecessor * (2 * D) + history_cols)
                    else:
                        previous = tl.load(ring + history + history_cols)
                else:
                    previous = tl.load(ring + history + history_cols)
                k0 = tl.gather(previous, cols, 0)
                s0 = tl.gather(previous, D + cols, 0)
                k1 = tl.load(kv + base + cols)
                s1 = tl.load(scores + base + cols)
                tl.store(out + base + cols, _pool_pair(k0, k1, s0, s1))

            # Load the request's metadata once and give each program adjacent
            # tiles so it can advance through contiguous spans of KV and scores.
            first_tile = partition * tiles_per_program
            complete_pairs = (used - residual) // PAIR
            last_tile = tl.minimum(first_tile + tiles_per_program, tl.cdiv(complete_pairs, CHUNK_PAIRS))
            paired_base = base + residual * D
            for tile in range(first_tile, last_tile):
                shape = (complete_pairs, D)
                strides = (PAIR * D, 1)
                offsets = (tile * CHUNK_PAIRS, 0)
                block_shape: tl.constexpr = (CHUNK_PAIRS, D)
                order: tl.constexpr = (1, 0)
                score_left = tl.make_block_ptr(scores + paired_base, shape, strides, offsets, block_shape, order)
                score_right = tl.make_block_ptr(scores + paired_base + D, shape, strides, offsets, block_shape, order)
                kv_left = tl.make_block_ptr(kv + paired_base, shape, strides, offsets, block_shape, order)
                kv_right = tl.make_block_ptr(kv + paired_base + D, shape, strides, offsets, block_shape, order)
                output = tl.make_block_ptr(out + paired_base + D, shape, strides, offsets, block_shape, order)
                s0 = tl.load(score_left, boundary_check=(0,))
                s1 = tl.load(score_right, boundary_check=(0,))
                k0 = tl.load(kv_left, boundary_check=(0,))
                k1 = tl.load(kv_right, boundary_check=(0,))
                tl.store(output, _pool_pair(k0, k1, s0, s1), boundary_check=(0,))


@triton.jit
def _copy_run(kv, scores, ring, source_row, target_row, count, D: tl.constexpr, ROWS: tl.constexpr):
    # This run is contiguous on both sides. Splitting at the wrap keeps the
    # row mask rectangular and the NPU DMA address affine.
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    source = source_row * D + rows[:, None] * D + cols[None, :]
    target = target_row * (2 * D) + rows[:, None] * (2 * D) + cols[None, :]
    valid = (rows < count)[:, None]
    k = tl.load(kv + source, valid)
    tl.store(ring + target, k, valid)
    s = tl.load(scores + source, valid)
    tl.store(ring + target + D, s, valid)


@triton.jit(do_not_specialize=["R", "B", "tiles_per_request"])
def _cache_update_kernel(
    kv,
    scores,
    ring,
    metadata,
    R,
    B,
    tiles_per_request,
    D: tl.constexpr,
    RING_ROWS: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    REQUEST_TILE: tl.constexpr,
):
    request_lanes = tl.arange(0, REQUEST_TILE)
    for task in range(tl.program_id(0), R * tiles_per_request, tl.num_programs(0)):
        request = task // tiles_per_request
        tile = task % tiles_per_request
        page = tl.load(metadata + 4 * R + request)
        used = tl.load(metadata + R + request)
        tail = tl.minimum(used, RING_ROWS)
        first = tile * CHUNK_ROWS
        if (page > 0) & (page < B) & (first < tail):
            start = tl.load(metadata + request)
            base = tl.load(metadata + 3 * R + request).to(tl.int64)
            offset = used - tail + first
            count = tl.minimum(CHUNK_ROWS, tail - first)
            slot = ((start & (RING_ROWS - 1)) + offset) & (RING_ROWS - 1)
            page_base = page.to(tl.int64) * RING_ROWS

            duplicate = False
            for later in range(request // REQUEST_TILE * REQUEST_TILE, R, REQUEST_TILE):
                others = later + request_lanes
                other_pages = tl.load(metadata + 4 * R + others, others < R, other=0)
                match = (other_pages == page) & (others > request)
                duplicate = duplicate | (tl.sum(match.to(tl.int32), 0) > 0)

            if duplicate:
                # Resolve shared pages per slot using scalar predicates. An A2
                # DMA cannot use a loop-carried vector mask on indirect stores.
                for row in range(count):
                    target = (slot + row) & (RING_ROWS - 1)
                    overwritten = False
                    for later in range(request // REQUEST_TILE * REQUEST_TILE, R, REQUEST_TILE):
                        others = later + request_lanes
                        other_pages = tl.load(metadata + 4 * R + others, others < R, other=0)
                        match = (other_pages == page) & (others > request)
                        starts = tl.load(metadata + others, others < R, other=0)
                        lengths = tl.load(metadata + R + others, others < R, other=0)
                        distance = ((starts & (RING_ROWS - 1)) + lengths - 1 - target) & (RING_ROWS - 1)
                        covered = match & (distance < tl.minimum(lengths, RING_ROWS))
                        overwritten = overwritten | (tl.sum(covered.to(tl.int32), 0) > 0)
                    if not overwritten:
                        _copy_run(kv, scores, ring, base + offset + row, page_base + target, 1, D, 1)
            else:
                run = tl.minimum(count, RING_ROWS - slot)
                _copy_run(kv, scores, ring, base + offset, page_base + slot, run, D, CHUNK_ROWS)
                if run < count:
                    _copy_run(kv, scores, ring, base + offset + run, page_base, count - run, D, CHUNK_ROWS)


def compressor_from_projected_fwd(
    kv, scores, state_cache, metadata, out, max_query_len, num_cores, prev_rows, prev_row_indices
):
    """Launch pooling before updating its history on the same stream."""
    _, width = kv.shape
    requests = metadata.shape[1]
    blocks = state_cache.shape[0]
    pair_slots = triton.cdiv(max_query_len, RATIO)
    pool_chunk = min(4096 // width or 1, triton.next_power_of_2(triton.cdiv(requests * pair_slots, num_cores)))
    pool_tiles = triton.cdiv(pair_slots, pool_chunk)
    programs_per_request = max(1, min(pool_tiles, num_cores // requests))
    tiles_per_program = triton.cdiv(pool_tiles, programs_per_request)
    _pool_kernel[(min(num_cores, requests * programs_per_request),)](
        kv,
        scores,
        state_cache,
        metadata,
        out,
        prev_rows,
        prev_row_indices,
        requests,
        blocks,
        tiles_per_program,
        programs_per_request,
        width,
        STATE_RING_ROWS,
        RATIO,
        pool_chunk,
        prev_rows is not None,
        None,
        0,
        enable_fp_fusion=False,
    )
    if prev_rows is None:
        write_slots = min(max_query_len, STATE_RING_ROWS)
        rows_per_core = triton.cdiv(requests * write_slots, num_cores)
        write_chunk = min(8192 // width or 1, triton.next_power_of_2(min(write_slots, rows_per_core)))
        write_tiles = triton.cdiv(write_slots, write_chunk)
        request_tile = min(512, triton.next_power_of_2(requests))
        _cache_update_kernel[(min(num_cores, requests * write_tiles),)](
            kv,
            scores,
            state_cache,
            metadata,
            requests,
            blocks,
            write_tiles,
            width,
            STATE_RING_ROWS,
            write_chunk,
            request_tile,
        )
    return out
