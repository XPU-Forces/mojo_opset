"""Ascend 950 vector kernels for projected C2 pooling."""

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as tle

from ..npu_a2_triton.compressor_from_projected import RATIO
from ..npu_a2_triton.compressor_from_projected import STATE_RING_ROWS
from ..npu_a2_triton.compressor_from_projected import _cache_update_kernel as _cache_update_kernel_many_requests
from ..npu_a2_triton.compressor_from_projected import _pool_kernel


@triton.jit
def _copy_tail_blocks(kv, scores, ring, source_row, target_row, count, D: tl.constexpr, ROWS: tl.constexpr):
    shape = (count, D)
    shape_tile: tl.constexpr = (ROWS, D)
    order: tl.constexpr = (1, 0)
    k_ptr = tl.make_block_ptr(kv + source_row * D, shape, (D, 1), (0, 0), shape_tile, order)
    s_ptr = tl.make_block_ptr(scores + source_row * D, shape, (D, 1), (0, 0), shape_tile, order)
    output = ring + target_row * (2 * D)
    k_out = tl.make_block_ptr(output, shape, (2 * D, 1), (0, 0), shape_tile, order)
    s_out = tl.make_block_ptr(output + D, shape, (2 * D, 1), (0, 0), shape_tile, order)
    if count == ROWS:
        tl.store(k_out, tl.load(k_ptr))
        tl.store(s_out, tl.load(s_ptr))
    else:
        tl.store(k_out, tl.load(k_ptr, boundary_check=(0,)), boundary_check=(0,))
        tl.store(s_out, tl.load(s_ptr, boundary_check=(0,)), boundary_check=(0,))


@triton.jit
def _copy_tail_affine(kv, scores, ring, source_row, target_row, count, D: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    source = source_row * D + rows[:, None] * D + cols[None, :]
    target = target_row * (2 * D) + rows[:, None] * (2 * D) + cols[None, :]
    valid = (rows < count)[:, None]
    k = tl.load(kv + source, valid)
    tl.store(ring + target, k, valid)
    s = tl.load(scores + source, valid)
    tl.store(ring + target + D, s, valid)


@triton.jit
def _copy_tail_packed(kv, scores, ring, source_row, target_row, count, D: tl.constexpr, ROWS: tl.constexpr):
    shape = (count, D)
    shape_tile: tl.constexpr = (ROWS, D)
    order: tl.constexpr = (1, 0)
    k_ptr = tl.make_block_ptr(kv + source_row * D, shape, (D, 1), (0, 0), shape_tile, order)
    s_ptr = tl.make_block_ptr(scores + source_row * D, shape, (D, 1), (0, 0), shape_tile, order)
    output = tl.make_block_ptr(ring + target_row * (2 * D), (count, 2 * D), (2 * D, 1), (0, 0), (ROWS, 2 * D), (1, 0))
    if count == ROWS:
        k = tl.load(k_ptr)
        s = tl.load(s_ptr)
    else:
        k = tl.load(k_ptr, boundary_check=(0,))
        s = tl.load(s_ptr, boundary_check=(0,))
    packed = tl.full((ROWS, 2 * D), 0.0, tl.float32)
    packed = tle.insert_slice(packed, k, (0, 0), (ROWS, D), (1, 1))
    packed = tle.insert_slice(packed, s, (0, D), (ROWS, D), (1, 1))
    tl.store(output, packed, boundary_check=(0,))


@triton.jit
def _copy_tail_run(
    kv,
    scores,
    ring,
    source_row,
    target_row,
    count,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    PACK: tl.constexpr,
    BLOCK_DMA: tl.constexpr,
):
    if PACK:
        _copy_tail_packed(kv, scores, ring, source_row, target_row, count, D, ROWS)
    elif BLOCK_DMA:
        _copy_tail_blocks(kv, scores, ring, source_row, target_row, count, D, ROWS)
    else:
        _copy_tail_affine(kv, scores, ring, source_row, target_row, count, D, ROWS)


@triton.jit
def _update_request_tile(
    task,
    kv,
    scores,
    ring,
    metadata,
    write_pages,
    R,
    B,
    tiles_per_request,
    D: tl.constexpr,
    RING_ROWS: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    REQUEST_TILE: tl.constexpr,
    PACK: tl.constexpr,
    BALANCED: tl.constexpr,
):
    request = task // tiles_per_request
    tile = task % tiles_per_request
    used = tl.load(metadata + R + request)
    encoded = tl.load(write_pages + request)
    page = tl.abs(encoded)
    tail = tl.minimum(used, RING_ROWS)
    if BALANCED:
        first = tile * tail // tiles_per_request
        last = (tile + 1) * tail // tiles_per_request
    else:
        first = tile * CHUNK_ROWS
        last = tl.minimum(first + CHUNK_ROWS, tail)
    if (page > 0) & (page < B) & (first < last):
        start = tl.load(metadata + request)
        base = tl.load(metadata + 3 * R + request).to(tl.int64)
        offset = used - tail + first
        count = last - first
        slot = ((start & (RING_ROWS - 1)) + offset) & (RING_ROWS - 1)
        page_base = page.to(tl.int64) * RING_ROWS
        if encoded < 0:
            request_lanes = tl.arange(0, REQUEST_TILE)
            all_pages = tl.load(metadata + 4 * R + request_lanes, request_lanes < R, other=0)
            later = (request_lanes > request) & (all_pages == page)
            starts = tl.load(metadata + request_lanes, later, other=0)
            lengths = tl.load(metadata + R + request_lanes, later, other=0)
            last_slot = (starts + lengths - 1) & (RING_ROWS - 1)
            for row in range(count):
                destination = (slot + row) & (RING_ROWS - 1)
                distance = (last_slot - destination) & (RING_ROWS - 1)
                covered = later & (distance < tl.minimum(lengths, RING_ROWS))
                if tl.sum(covered.to(tl.int32), 0) == 0:
                    _copy_tail_run(
                        kv, scores, ring, base + offset + row, page_base + destination, 1, D, 1, False, False
                    )
        else:
            # Write two affine spans when the tail wraps around the ring.
            run = tl.minimum(count, RING_ROWS - slot)
            _copy_tail_run(kv, scores, ring, base + offset, page_base + slot, run, D, CHUNK_ROWS, PACK, BALANCED)
            if run < count:
                _copy_tail_run(
                    kv, scores, ring, base + offset + run, page_base, count - run, D, CHUNK_ROWS, PACK, BALANCED
                )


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
    SINGLE_WAVE: tl.constexpr,
    PACK: tl.constexpr,
    BALANCED: tl.constexpr,
    write_pages,
):
    pid = tl.program_id(0)
    if SINGLE_WAVE:
        _update_request_tile(
            pid,
            kv,
            scores,
            ring,
            metadata,
            write_pages,
            R,
            B,
            tiles_per_request,
            D,
            RING_ROWS,
            CHUNK_ROWS,
            REQUEST_TILE,
            PACK,
            BALANCED,
        )
    else:
        for task in range(pid, R * tiles_per_request, tl.num_programs(0)):
            _update_request_tile(
                task,
                kv,
                scores,
                ring,
                metadata,
                write_pages,
                R,
                B,
                tiles_per_request,
                D,
                RING_ROWS,
                CHUNK_ROWS,
                REQUEST_TILE,
                PACK,
                BALANCED,
            )


def compressor_from_projected_fwd(
    kv, scores, state_cache, metadata, out, max_query_len, num_cores, prev_rows, prev_row_indices
):
    """Launch pooling before updating its history on the same stream."""
    _, width = kv.shape
    requests = metadata.shape[1]
    blocks = state_cache.shape[0]
    pair_slots = triton.cdiv(max_query_len, RATIO)
    pool_chunk = min(4096 // width or 1, triton.next_power_of_2(triton.cdiv(requests * pair_slots, num_cores)))
    share_plan = prev_rows is None and requests <= 512
    request_tile = min(512, triton.next_power_of_2(requests))
    write_pages = torch.empty(requests, dtype=torch.int32, device=metadata.device) if share_plan else None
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
        write_pages,
        request_tile if share_plan else 0,
        enable_fp_fusion=False,
    )
    if prev_rows is None:
        write_slots = min(max_query_len, STATE_RING_ROWS)
        rows_per_core = triton.cdiv(requests * write_slots, num_cores)
        desired_rows = write_slots if write_slots <= 16 else min(write_slots, rows_per_core)
        # With many requests, pack small rows or potentially wrapped tails
        # into contiguous writes while leaving room for both FP32 inputs in UB.
        pack = share_plan and requests > num_cores and (width <= 128 or max_query_len % STATE_RING_ROWS != 0)
        copy_elements = 4096 if pack else 8192
        write_chunk = min(copy_elements // width or 1, triton.next_power_of_2(desired_rows))
        write_tiles = triton.cdiv(write_slots, write_chunk)
        tasks = requests * write_tiles
        if share_plan:
            _cache_update_kernel[(min(num_cores, tasks),)](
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
                tasks <= num_cores,
                pack,
                requests <= num_cores < tasks,
                write_pages,
                enable_preload=pack,
            )
        else:
            _cache_update_kernel_many_requests[(min(num_cores, tasks),)](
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
