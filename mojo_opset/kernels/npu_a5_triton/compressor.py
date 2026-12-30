"""Ascend 950 vector kernels for projected, token-aligned C2 pooling."""

from math import gcd

import torch
import triton
import triton.language as tl

STATE_RING_ROWS = 32
_RATIO = 2


@triton.jit
def _weighted_pair(s0, s1, k0, k1):
    # Normalize BOTH FP32 weights before either product. Folding the denominator
    # into the final sum or using a sigmoid changes rounding and Inf behaviour.
    peak = tl.maximum(s0, s1)
    e0 = tl.exp(s0 - peak)
    e1 = tl.exp(s1 - peak)
    denom = e0 + e1
    p0 = e0 / denom
    p1 = e1 / denom
    return (p0 * k0 + p1 * k1).to(tl.bfloat16)


@triton.jit
def _read_pairs(ptr, PAIRS: tl.constexpr, D: tl.constexpr):
    # Fetch consecutive token pairs in one transfer, then split in UB.
    rows = tl.arange(0, PAIRS)
    columns = tl.arange(0, 2 * D)
    packed = tl.load(ptr + rows[:, None] * (2 * D) + columns[None, :])
    even = tl.extra.cann.extension.extract_slice(packed, [0, 0], [PAIRS, D], [1, 1])
    odd = tl.extra.cann.extension.extract_slice(packed, [0, D], [PAIRS, D], [1, 1])
    return even, odd


@triton.jit
def _load_predecessor(row, cols, D: tl.constexpr):
    return tl.load(row + D + cols), tl.load(row + cols)


@triton.jit
def _request(meta, r, requests, tokens, blocks, max_query_len):
    # Row 2 is reserved. Keep indices local to a tile in i32, but widen BEFORE
    # computing any global row address or adding a length to a carrier base.
    pitch = requests.to(tl.int64)
    start = tl.load(meta + r)
    used = tl.load(meta + pitch + r)
    base = tl.load(meta + 3 * pitch + r).to(tl.int64)
    block = tl.load(meta + 4 * pitch + r).to(tl.int64)
    active = (block > 0) & (block < blocks) & (used > 0) & (used <= max_query_len)
    active = active & (start >= 0) & (base >= 0) & (base + used <= tokens)
    return start, used, base, block, active


@triton.jit
def _ordered_pages(meta, requests):
    CHECK: tl.constexpr = 256
    # A sufficient uniqueness proof, evaluated once per launch. An arbitrary
    # permutation (including duplicate pages) uses the page-owner path below.
    pages = meta + 4 * requests.to(tl.int64)
    disorder = 0
    for first in range(0, requests - 1, CHECK):
        i = first + tl.arange(0, CHECK)
        valid = i < requests - 1
        a = tl.load(pages + i, valid, 0)
        b = tl.load(pages + 1 + i, valid, 1)
        disorder = disorder | tl.max((a >= b).to(tl.int32), axis=0)
    return disorder == 0


@triton.jit(do_not_specialize=["tokens", "requests", "blocks", "max_query_len", "gathered_rows", "stripes"])
def _pool_kernel(
    kv,
    scores,
    state,
    meta,
    out,
    prev,
    indices,
    tail_plan,
    tokens,
    requests,
    blocks,
    max_query_len,
    gathered_rows,
    stripes,
    D: tl.constexpr,
    RING: tl.constexpr,
    RATIO: tl.constexpr,
    PAIRS: tl.constexpr,
    GATHERED: tl.constexpr,
):
    cols = tl.arange(0, D)
    lanes = tl.arange(0, PAIRS)
    left = lanes[:, None] * (RATIO * D) + cols[None, :]
    for job in range(tl.program_id(0), requests * stripes, tl.num_programs(0)):
        r = job // stripes
        stripe = job - r * stripes
        start, used, base, block, active = _request(meta, r, requests, tokens, blocks, max_query_len)
        if not GATHERED:
            if stripe == 0:
                # The first stripe owns this request's descriptor. A zero
                # count makes invalid pages and empty requests inert in K3.
                plan = tail_plan + 1 + 4 * r.to(tl.int64)
                count = tl.where(active, tl.minimum(used, RING), 0)
                tail = used - count
                tl.store(plan, base + tail)
                tl.store(plan + 1, tl.where(active, block, 0))
                tl.store(plan + 2, (start % RING + tail % RING) % RING)
                tl.store(plan + 3, count)
        if active:
            lead = start % RATIO
            if (lead != 0) & (stripe == 0):
                # One pair straddles the boundary. Never form a projection
                # pointer to base-1, even for the first token of the carrier.
                history = state + (block * RING + (start - 1) % RING) * (2 * D)
                if GATHERED:
                    # Load inside each branch. Triton-Ascend 3.2.1 can
                    # miscompile a pointer selected from two allocations.
                    index = tl.load(indices + r)
                    if (index >= 0) & (index < gathered_rows):
                        s0, k0 = _load_predecessor(prev + index * (2 * D), cols, D)
                    else:
                        s0, k0 = _load_predecessor(history, cols, D)
                else:
                    s0, k0 = _load_predecessor(history, cols, D)
                row = base * D + cols
                s1 = tl.load(scores + row)
                k1 = tl.load(kv + row)
                tl.store(out + row, _weighted_pair(s0, s1, k0, k1))

            # After the possible singleton, each tile is two interleaved
            # planes of complete pairs. Each plane has contiguous D-wide rows.
            pairs = (used - lead) // RATIO
            full = pairs // PAIRS
            for tile in range(stripe, full, stripes):
                origin = (base + lead + tile * (PAIRS * RATIO)) * D
                s0, s1 = _read_pairs(scores + origin, PAIRS, D)
                k0, k1 = _read_pairs(kv + origin, PAIRS, D)
                tl.store(out + origin + D + left, _weighted_pair(s0, s1, k0, k1))
            if PAIRS > 1:
                remaining = pairs - full * PAIRS
                if (remaining > 0) & (stripe == full % stripes):
                    # Both bases are valid. An affine prefix mask lowers to
                    # bounded DMA subviews, without an indirect row gather.
                    origin = (base + lead + full * (PAIRS * RATIO)) * D
                    mask = (lanes < remaining)[:, None]
                    s0 = tl.load(scores + origin + left, mask, 0.0)
                    s1 = tl.load(scores + origin + D + left, mask, 0.0)
                    k0 = tl.load(kv + origin + left, mask, 0.0)
                    k1 = tl.load(kv + origin + D + left, mask, 0.0)
                    tl.store(out + origin + D + left, _weighted_pair(s0, s1, k0, k1), mask)

    if not GATHERED:
        # One producer, after its own input reads. The next launch on the same
        # stream sees this result and all other programs' completed pooling.
        if tl.program_id(0) == tl.num_programs(0) - 1:
            tl.store(tail_plan, _ordered_pages(meta, requests).to(tl.int32))


@triton.jit
def _copy_partial(kv, scores, dest, n, D: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    valid = (rows < n)[:, None]
    src = rows[:, None] * D + cols[None, :]
    dst = rows[:, None] * (2 * D) + cols[None, :]
    k = tl.load(kv + src, valid, 0.0)
    s = tl.load(scores + src, valid, 0.0)
    tl.store(dest + dst, k, valid)
    tl.store(dest + D + dst, s, valid)


@triton.jit
def _copy_tail(kv, scores, state, plan, block, stripe, splits, D: tl.constexpr, RING: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    base = tl.load(plan)
    phase = tl.load(plan + 2).to(tl.int32)
    count = tl.load(plan + 3).to(tl.int32)
    page = state + block * (RING * 2 * D)
    for first in range(stripe * ROWS, count, splits * ROWS):
        source = (base + first) * D
        slot = (phase + first) % RING
        if (count - first >= ROWS) & (slot + ROWS <= RING):
            src = rows[:, None] * D + cols[None, :]
            dst = (slot + rows[:, None]) * (2 * D) + cols[None, :]
            k = tl.load(kv + source + src)
            s = tl.load(scores + source + src)
            tl.store(page + dst, k)
            tl.store(page + D + dst, s)
        else:
            # At most two contiguous runs, each clipped to its page.
            n = tl.minimum(count - first, ROWS)
            run = tl.minimum(n, RING - slot)
            _copy_partial(kv + source, scores + source, page + slot * (2 * D), run, D, ROWS)
            if run < n:
                rest = source + run * D
                _copy_partial(kv + rest, scores + rest, page, n - run, D, ROWS)


@triton.jit(do_not_specialize=["requests", "stripes"])
def _cache_update_kernel(
    kv,
    scores,
    state,
    tail_plan,
    requests,
    stripes,
    D: tl.constexpr,
    RING: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    ordered = tl.load(tail_plan) != 0
    if ordered:
        for job in range(pid, requests * stripes, programs):
            r = job // stripes
            stripe = job - r * stripes
            plan = tail_plan + 1 + 4 * r.to(tl.int64)
            block = tl.load(plan + 1)
            _copy_tail(kv, scores, state, plan, block, stripe, stripes, D, RING, ROWS)
    else:
        # A single owner visits the requests for its pages in metadata order.
        # Later requests win only for slots they actually touch.
        for r in range(requests):
            plan = tail_plan + 1 + 4 * r.to(tl.int64)
            block = tl.load(plan + 1)
            if block.to(tl.int32) % programs == pid:
                _copy_tail(kv, scores, state, plan, block, 0, 1, D, RING, ROWS)


def _plan(requests, items, cores, limit):
    """Bound tile size by UB and split long requests across the vector cores."""
    per_core = requests * items // cores
    # Keep only three buckets per width, even when the launch bound changes.
    chunk = limit if per_core >= limit else (4 if per_core >= 4 else 1)
    tiles = (items + chunk - 1) // chunk
    # The smallest stripe count filling whole waves of cores is cores/gcd.
    # Cap metadata reloads at roughly four waves for relatively prime sizes.
    stripes = min(tiles, cores // gcd(cores, requests), (4 * cores + requests - 1) // requests)
    return min(cores, requests * stripes), stripes, chunk


def _tail_schedule(requests, max_query_len, cores, width):
    """Return grid, stripes per request and rows per transfer for K3."""
    tail = min(max_query_len, STATE_RING_ROWS)
    limit = min(STATE_RING_ROWS, max(1, 8192 // width))
    if cores < requests < 2 * cores:
        # A partial second wave otherwise gives a few cores two entire
        # rings. Stripe the work, keeping at most four waves in flight.
        chunk = min(1 << (tail - 1).bit_length(), max(1, 4096 // width))
        stripes = min((tail + chunk - 1) // chunk, 4 * cores // requests)
        return cores, stripes, chunk
    if requests * 2 >= cores:
        return min(cores, requests), 1, min(limit, 1 << (tail - 1).bit_length())

    # Cover each short request in one wave if its share of cores permits.
    per_request = cores // requests
    if tail <= limit * per_request:
        need = (tail + per_request - 1) // per_request
        chunk = 1 << (need - 1).bit_length()
        stripes = (tail + chunk - 1) // chunk
        return requests * stripes, stripes, chunk
    return _plan(requests, tail, cores, limit)


def compressor_from_projected_fwd(
    kv, scores, state_cache, metadata, out, max_query_len, num_cores, prev_rows, prev_row_indices
):
    """The public functions wrapper validates all arguments before dispatch."""
    tokens, width = kv.shape
    requests = metadata.shape[1]
    blocks = state_cache.shape[0]
    out.zero_()
    if not tokens or not requests or not max_query_len or blocks <= 1:
        return out

    gathered = prev_rows is not None
    gathered_rows = prev_rows.shape[0] if gathered else 0
    pairs = (max_query_len + _RATIO - 1) // _RATIO
    # Up to 8 KiB per live FP32 plane in K2 and 32 KiB per input in K3.
    # Skip double buffering on short K2 loops and large K3 tiles to limit UB use.
    grid, stripes, chunk = _plan(requests, pairs, num_cores, max(1, 2048 // width))
    # K2 produces one order flag followed by [source row, block, first
    # slot, count] per request. The gathered specialization never uses it.
    tail_plan = metadata if gathered else metadata.new_empty((1 + 4 * requests,), dtype=torch.int64)
    _pool_kernel[(grid,)](
        kv,
        scores,
        state_cache,
        metadata,
        out,
        prev_rows if gathered_rows else state_cache,
        prev_row_indices,
        tail_plan,
        tokens,
        requests,
        blocks,
        max_query_len,
        gathered_rows,
        stripes,
        D=width,
        RING=STATE_RING_ROWS,
        RATIO=_RATIO,
        PAIRS=chunk,
        GATHERED=gathered,
        multibuffer=pairs > 2 * stripes * chunk,
    )
    if not gathered:
        # Same stream: all reads of the old ring must finish before any writes.
        grid, stripes, chunk = _tail_schedule(requests, max_query_len, num_cores, width)
        _cache_update_kernel[(grid,)](
            kv,
            scores,
            state_cache,
            tail_plan,
            requests,
            stripes,
            D=width,
            RING=STATE_RING_ROWS,
            ROWS=chunk,
            multibuffer=chunk * width <= 4096,
        )
    return out
