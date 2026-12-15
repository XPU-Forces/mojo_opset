"""A5 Triton implementation for projected C2 pooling and ring upkeep.

The pool kernel processes full pair tiles in two-dimensional contiguous loads.
The cache kernel moves contiguous runs of tail rows per request and splits a
tile at the ring boundary, preserving exact FP32 copies without a gather path.
"""

import triton
import triton.language as tl


STATE_RING_ROWS = 32
POOL_RATIO = 2


@triton.jit
def _pool_pair(k0, k1, s0, s1):
    score_max = tl.maximum(s0, s1)
    e0 = tl.exp(s0 - score_max)
    e1 = tl.exp(s1 - score_max)
    denom = e0 + e1
    return ((e0 / denom) * k0 + (e1 / denom) * k1).to(tl.bfloat16)


@triton.jit(do_not_specialize=["requests", "pages", "tiles"])
def _pool_kernel(
    kv_ptr,
    scores_ptr,
    state_ptr,
    metadata_ptr,
    out_ptr,
    prev_rows_ptr,
    prev_indices_ptr,
    requests,
    pages,
    tiles,
    HEAD_DIM: tl.constexpr,
    RING_ROWS: tl.constexpr,
    PAIRS: tl.constexpr,
    GATHERED: tl.constexpr,
):
    cols = tl.arange(0, HEAD_DIM)
    # Requests advance together so their tails are consumed just before K3.
    for task in range(tl.program_id(0), requests * tiles, tl.num_programs(0)):
        request = task % requests
        first = ((task // requests) * PAIRS).to(tl.int64)
        raw_block = tl.load(metadata_ptr + 4 * requests + request).to(tl.int64)
        used = tl.load(metadata_ptr + requests + request).to(tl.int64)
        block_valid = (raw_block > 0) & (raw_block < pages)
        if block_valid & (2 * first < used):
            start = tl.load(metadata_ptr + request)
            base = tl.load(metadata_ptr + 3 * requests + request).to(tl.int64) * HEAD_DIM
            odd = (start & 1).to(tl.int64)

            # Only the first tile can need a row before this request segment.
            if (first == 0) & (odd != 0):
                slot = (start - 1) % RING_ROWS
                history = state_ptr + (raw_block * RING_ROWS + slot) * (2 * HEAD_DIM)
                if GATHERED:
                    prev_index = tl.load(prev_indices_ptr + request)
                    if prev_index >= 0:
                        history = prev_rows_ptr + prev_index * (2 * HEAD_DIM)
                history_kv = tl.load(history + cols)
                history_score = tl.load(history + HEAD_DIM + cols)
                current_kv = tl.load(kv_ptr + base + cols)
                current_score = tl.load(scores_ptr + base + cols)
                pooled = _pool_pair(history_kv, current_kv, history_score, current_score)
                tl.store(out_ptr + base + cols, pooled)

            # All subsequent pairs are local, including for an odd global start.
            local_start = odd + 2 * first
            if local_start + 2 * PAIRS <= used:
                segment = base + local_start * HEAD_DIM
                pair_offsets = (
                    segment
                    + tl.arange(0, PAIRS)[:, None] * (2 * HEAD_DIM)
                    + cols[None, :]
                )
                kv0 = tl.load(kv_ptr + pair_offsets)
                kv1 = tl.load(kv_ptr + pair_offsets + HEAD_DIM)
                score0 = tl.load(scores_ptr + pair_offsets)
                score1 = tl.load(scores_ptr + pair_offsets + HEAD_DIM)
                tl.store(
                    out_ptr + pair_offsets + HEAD_DIM,
                    _pool_pair(kv0, kv1, score0, score1),
                )
            else:
                for row in range(local_start, used - 1, 2):
                    addr = base + row * HEAD_DIM + cols
                    kv0 = tl.load(kv_ptr + addr)
                    kv1 = tl.load(kv_ptr + addr + HEAD_DIM)
                    score0 = tl.load(scores_ptr + addr)
                    score1 = tl.load(scores_ptr + addr + HEAD_DIM)
                    tl.store(out_ptr + addr + HEAD_DIM, _pool_pair(kv0, kv1, score0, score1))


@triton.jit(do_not_specialize=["requests", "pages"])
def _cache_update_kernel(
    kv_ptr,
    scores_ptr,
    state_ptr,
    metadata_ptr,
    requests,
    pages,
    HEAD_DIM: tl.constexpr,
    RING_ROWS: tl.constexpr,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    MULTI_GROUP: tl.constexpr,
):
    cols = tl.arange(0, HEAD_DIM)
    pid = tl.program_id(0).to(tl.int64)
    programs = tl.num_programs(0).to(tl.int64)
    rows = tl.arange(0, ROWS)
    if MULTI_GROUP:
        # Each program owns one physical slot group for every block it hashes
        # to. Shared-page writers therefore meet in one program and run in
        # ascending request order, while disjoint slot groups stay parallel.
        for request in range(0, requests):
            raw_block = tl.load(metadata_ptr + 4 * requests + request).to(tl.int64)
            block_valid = (raw_block > 0) & (raw_block < pages)
            if block_valid:
                base_owner = (raw_block * GROUPS) % programs
                group = (pid - base_owner + programs) % programs
                if group < GROUPS:
                    used = tl.load(metadata_ptr + requests + request).to(tl.int64)
                    start = tl.load(metadata_ptr + request).to(tl.int64)
                    base = tl.load(metadata_ptr + 3 * requests + request).to(tl.int64)
                    tail = tl.minimum(used, RING_ROWS)
                    if tail > 0:
                        tail_start = start + used - tail
                        group_slot = group * ROWS
                        offset = (group_slot - tail_start) & (RING_ROWS - 1)
                        first_count = tl.minimum(ROWS, RING_ROWS - offset)
                        covered1 = tl.minimum(
                            first_count,
                            tl.maximum(tail - offset, 0),
                        )
                        if covered1 > 0:
                            output_rows = group_slot + rows
                            source_base = (base + used - tail + offset) * HEAD_DIM
                            source_offsets = (
                                source_base + rows[:, None] * HEAD_DIM + cols[None, :]
                            )
                            state_base = raw_block * (RING_ROWS * 2 * HEAD_DIM)
                            state_offsets = (
                                state_base
                                + output_rows[:, None] * (2 * HEAD_DIM)
                                + cols[None, :]
                            )
                            mask = (rows < covered1)[:, None]
                            kv_values = tl.load(kv_ptr + source_offsets, mask)
                            score_values = tl.load(scores_ptr + source_offsets, mask)
                            tl.store(state_ptr + state_offsets, kv_values, mask)
                            tl.store(state_ptr + state_offsets + HEAD_DIM, score_values, mask)
                        if first_count < ROWS:
                            covered2 = tl.minimum(ROWS - first_count, tail)
                            if covered2 > 0:
                                output_rows = group_slot + first_count + rows
                                source_base = (base + used - tail) * HEAD_DIM
                                source_offsets = (
                                    source_base + rows[:, None] * HEAD_DIM + cols[None, :]
                                )
                                state_base = raw_block * (RING_ROWS * 2 * HEAD_DIM)
                                state_offsets = (
                                    state_base
                                    + output_rows[:, None] * (2 * HEAD_DIM)
                                    + cols[None, :]
                                )
                                mask = (rows < covered2)[:, None]
                                kv_values = tl.load(kv_ptr + source_offsets, mask)
                                score_values = tl.load(scores_ptr + source_offsets, mask)
                                tl.store(state_ptr + state_offsets, kv_values, mask)
                                tl.store(
                                    state_ptr + state_offsets + HEAD_DIM,
                                    score_values,
                                    mask,
                                )
    else:
        outputs = rows[:, None] * (2 * HEAD_DIM) + cols[None, :]
        inputs = rows[:, None] * HEAD_DIM + cols[None, :]
        for request in range(0, requests):
            raw_block = tl.load(metadata_ptr + 4 * requests + request).to(tl.int64)
            block_valid = (raw_block > 0) & (raw_block < pages)
            if block_valid & ((raw_block % programs) == pid):
                used = tl.load(metadata_ptr + requests + request).to(tl.int64)
                start = tl.load(metadata_ptr + request).to(tl.int64)
                base = tl.load(metadata_ptr + 3 * requests + request).to(tl.int64)
                tail = tl.minimum(used, RING_ROWS)
                for first in range(0, tail, ROWS):
                    offset = used - tail + first
                    slot = (start + offset) & (RING_ROWS - 1)
                    kv_src = kv_ptr + (base + offset) * HEAD_DIM
                    scores_src = scores_ptr + (base + offset) * HEAD_DIM
                    state_base = state_ptr + raw_block * (RING_ROWS * 2 * HEAD_DIM)
                    count = tl.minimum(ROWS, tail - first)
                    first_count = tl.minimum(count, RING_ROWS - slot)
                    first_state = state_base + slot * (2 * HEAD_DIM)
                    first_mask = (rows < first_count)[:, None]
                    kv_values = tl.load(kv_src + inputs, first_mask)
                    score_values = tl.load(scores_src + inputs, first_mask)
                    tl.store(first_state + outputs, kv_values, first_mask)
                    tl.store(first_state + outputs + HEAD_DIM, score_values, first_mask)
                    if first_count < count:
                        rest_mask = (rows < count - first_count)[:, None]
                        kv_values = tl.load(kv_src + first_count * HEAD_DIM + inputs, rest_mask)
                        score_values = tl.load(
                            scores_src + first_count * HEAD_DIM + inputs,
                            rest_mask,
                        )
                        tl.store(state_base + outputs, kv_values, rest_mask)
                        tl.store(state_base + outputs + HEAD_DIM, score_values, rest_mask)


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
    out.zero_()
    tokens, width = kv.shape
    requests = metadata.shape[1]
    if tokens == 0 or requests == 0 or max_query_len == 0:
        return out

    pages = state_cache.shape[0]
    pairs_in_request = max(1, max_query_len // POOL_RATIO)
    # Keep each live FP32 tile bounded while retaining enough tiles for all cores.
    max_tile_pairs = 4 if width >= 512 else 32
    balanced_pairs = triton.next_power_of_2(
        triton.cdiv(requests * pairs_in_request, num_cores)
    )
    pair_tile = min(max_tile_pairs, balanced_pairs)
    tiles = triton.cdiv(pairs_in_request, pair_tile)
    gathered = prev_rows is not None
    prev_rows_arg = prev_rows if gathered else kv
    prev_indices_arg = prev_row_indices if gathered else metadata
    _pool_kernel[(min(num_cores, requests * tiles),)](
        kv,
        scores,
        state_cache,
        metadata,
        out,
        prev_rows_arg,
        prev_indices_arg,
        requests,
        pages,
        tiles,
        HEAD_DIM=width,
        RING_ROWS=STATE_RING_ROWS,
        PAIRS=pair_tile,
        GATHERED=gathered,
    )

    # Same stream: K2 consumes old predecessors before K3 overwrites ring slots.
    if not gathered:
        tail = min(max_query_len, STATE_RING_ROWS)
        write_tile = min(16, triton.next_power_of_2(tail))
        if requests > num_cores and width >= 512:
            write_tile = min(write_tile, 8)
        groups = STATE_RING_ROWS // write_tile
        multi_group = (
            width >= 512
            and requests < num_cores
            and num_cores >= groups
            and requests * groups <= num_cores
        )
        if multi_group:
            grid = (min(num_cores, requests * groups),)
        else:
            grid = (min(num_cores, requests),)
        _cache_update_kernel[grid](
            kv,
            scores,
            state_cache,
            metadata,
            requests,
            pages,
            HEAD_DIM=width,
            RING_ROWS=STATE_RING_ROWS,
            ROWS=write_tile,
            GROUPS=groups,
            MULTI_GROUP=multi_group,
        )
    return out
