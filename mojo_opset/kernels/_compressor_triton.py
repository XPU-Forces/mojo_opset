"""Shared Ascend Triton kernels for projected C2 pooling and ring updates."""

import triton
import triton.language as tl

STATE_RING_ROWS = 32


@triton.jit
def _weight_pair(k0, k1, s0, s1):
    maximum = tl.maximum(s0, s1)
    e0 = tl.exp(s0 - maximum)
    e1 = tl.exp(s1 - maximum)
    normalizer = e0 + e1
    return ((e0 / normalizer) * k0 + (e1 / normalizer) * k1).to(tl.bfloat16)


@triton.jit(do_not_specialize=["total_group_slots", "group_slots_per_batch", "num_batch", "num_cache_blocks"])
def _pool_kernel(
    out,
    kv,
    scores,
    state,
    metadata,
    prev_rows,
    prev_row_indices,
    total_group_slots,
    group_slots_per_batch,
    num_batch,
    num_cache_blocks,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    HAS_PREV: tl.constexpr,
    RING: tl.constexpr,
):
    col = tl.arange(0, D)
    for task in range(tl.program_id(0), total_group_slots, tl.num_programs(0)):
        request = (task // group_slots_per_batch).to(tl.int64)
        chunk = task % group_slots_per_batch
        stride = num_batch.to(tl.int64)
        block = tl.load(metadata + 4 * stride + request).to(tl.int64)
        used = tl.load(metadata + stride + request)
        if (block > 0) & (block < num_cache_blocks) & (used > 0):
            start = tl.load(metadata + request).to(tl.int64)
            base = tl.load(metadata + 3 * stride + request).to(tl.int64)
            # An odd start completes a pair at offset zero using a historical row.
            first = chunk.to(tl.int64) * (2 * CHUNK) + 1 - start % 2
            rows = 2 * tl.arange(0, CHUNK)
            remaining = tl.maximum(0, tl.minimum(used - first, 2 * CHUNK)).to(tl.int32)
            active = rows < remaining
            leading = (first == 0) & (rows == 0)
            # Only the tile base needs wide arithmetic; all per-lane offsets are bounded.
            tile = (base + first) * D
            current = rows[:, None] * D + col[None, :]
            if (CHUNK > 1) & (first > 0) & (first + 2 * (CHUNK - 1) < used):
                k1 = tl.load(tl.make_block_ptr(kv + tile, (CHUNK, D), (2 * D, 1), (0, 0), (CHUNK, D), (1, 0)))
                s1 = tl.load(tl.make_block_ptr(scores + tile, (CHUNK, D), (2 * D, 1), (0, 0), (CHUNK, D), (1, 0)))
                k0 = tl.load(tl.make_block_ptr(kv + tile - D, (CHUNK, D), (2 * D, 1), (0, 0), (CHUNK, D), (1, 0)))
                s0 = tl.load(tl.make_block_ptr(scores + tile - D, (CHUNK, D), (2 * D, 1), (0, 0), (CHUNK, D), (1, 0)))
                tl.store(
                    tl.make_block_ptr(out + tile, (CHUNK, D), (2 * D, 1), (0, 0), (CHUNK, D), (1, 0)),
                    _weight_pair(k0, k1, s0, s1),
                )
            else:
                k1 = tl.load(kv + tile + current, mask=active[:, None], other=0.0)
                s1 = tl.load(scores + tile + current, mask=active[:, None], other=0.0)
                in_segment = (active & ~leading)[:, None]
                k0 = tl.load(kv + tile - D + current, mask=in_segment, other=0.0)
                s0 = tl.load(scores + tile - D + current, mask=in_segment, other=0.0)
                if (chunk == 0) & (start % 2 == 1):
                    history = (block * RING + (start - 1) % RING) * (2 * D)
                    if HAS_PREV:
                        previous = tl.load(prev_row_indices + request)
                        if previous >= 0:
                            old_k = tl.load(prev_rows + previous * (2 * D) + col)
                            old_s = tl.load(prev_rows + previous * (2 * D) + D + col)
                        else:
                            old_k = tl.load(state + history + col)
                            old_s = tl.load(state + history + D + col)
                    else:
                        old_k = tl.load(state + history + col)
                        old_s = tl.load(state + history + D + col)
                    k0 = tl.where(leading[:, None], old_k[None, :], k0)
                    s0 = tl.where(leading[:, None], old_s[None, :], s0)
                tl.store(out + tile + current, _weight_pair(k0, k1, s0, s1), mask=active[:, None])


@triton.jit(do_not_specialize=["total_write_slots", "write_slots_per_batch", "num_batch", "num_cache_blocks"])
def _cache_update_kernel(
    kv,
    scores,
    state,
    metadata,
    total_write_slots,
    write_slots_per_batch,
    num_batch,
    num_cache_blocks,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    RING: tl.constexpr,
):
    col = tl.arange(0, D)
    for task in range(tl.program_id(0), total_write_slots, tl.num_programs(0)):
        request = (task // write_slots_per_batch).to(tl.int64)
        chunk = task % write_slots_per_batch
        stride = num_batch.to(tl.int64)
        block = tl.load(metadata + 4 * stride + request).to(tl.int64)
        used = tl.load(metadata + stride + request)
        if (block > 0) & (block < num_cache_blocks) & (used > 0):
            start = tl.load(metadata + request).to(tl.int64)
            base = tl.load(metadata + 3 * stride + request).to(tl.int64)
            tail = tl.minimum(used, RING)
            first = chunk * CHUNK
            index = first + tl.arange(0, CHUNK)
            offset = used.to(tl.int64) - tail + index
            first_offset = used.to(tl.int64) - tail + first
            slot = (start + first_offset) % RING
            if (first + CHUNK <= tail) & (slot + CHUNK <= RING):
                src_base = (base + first_offset) * D
                dst_base = (block * RING + slot) * (2 * D)
                k = tl.load(tl.make_block_ptr(kv + src_base, (CHUNK, D), (D, 1), (0, 0), (CHUNK, D), (1, 0)))
                s = tl.load(tl.make_block_ptr(scores + src_base, (CHUNK, D), (D, 1), (0, 0), (CHUNK, D), (1, 0)))
                tl.store(tl.make_block_ptr(state + dst_base, (CHUNK, D), (2 * D, 1), (0, 0), (CHUNK, D), (1, 0)), k)
                tl.store(tl.make_block_ptr(state + dst_base + D, (CHUNK, D), (2 * D, 1), (0, 0), (CHUNK, D), (1, 0)), s)
            else:
                active = (index < tail)[:, None]
                src = (base + offset)[:, None] * D + col[None, :]
                dst = (block * RING + (start + offset) % RING)[:, None] * (2 * D) + col[None, :]
                k = tl.load(kv + src, mask=active, other=0.0)
                s = tl.load(scores + src, mask=active, other=0.0)
                tl.store(state + dst, k, mask=active)
                tl.store(state + dst + D, s, mask=active)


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
    if kv.device.type != "npu":
        raise ValueError("Projected Triton compressor requires an NPU")
    out.zero_()
    tokens, width = kv.shape
    requests = metadata.shape[1]
    if tokens == 0 or requests == 0 or max_query_len == 0:
        return out

    groups = (max_query_len + 1) // 2
    group_chunk = 4 if groups >= 16 and max_query_len % 2 == 0 else 1
    group_slots = triton.cdiv(groups, group_chunk)
    has_prev = prev_rows is not None
    # Pass actual pointers in both branches; absent gathered inputs are never loaded.
    _pool_kernel[(min(num_cores, requests * group_slots),)](
        out,
        kv,
        scores,
        state_cache,
        metadata,
        prev_rows if has_prev else kv,
        prev_row_indices if has_prev else metadata,
        requests * group_slots,
        group_slots,
        requests,
        state_cache.shape[0],
        width,
        group_chunk,
        has_prev,
        STATE_RING_ROWS,
        enable_fp_fusion=False,
    )
    if not has_prev:
        # Same-stream ordering protects historical rows consumed by K2.
        writes = min(max_query_len, STATE_RING_ROWS)
        write_chunk = 16 if width <= 128 and writes >= 16 else (8 if writes >= 8 else 1)
        write_slots = triton.cdiv(writes, write_chunk)
        _cache_update_kernel[(min(num_cores, requests * write_slots),)](
            kv,
            scores,
            state_cache,
            metadata,
            requests * write_slots,
            write_slots,
            requests,
            state_cache.shape[0],
            width,
            write_chunk,
            STATE_RING_ROWS,
        )
    return out
