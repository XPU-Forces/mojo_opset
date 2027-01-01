# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for Ascend NPU by the mojo_opset contributors.
# Portions derived from vllm-ascend (Apache-2.0):
# https://github.com/vllm-project/vllm-ascend/blob/fc871e304c2440be79a880d5f83cd0fd8f47e6f6/vllm_ascend/ops/triton/compressor/compressor_triton.py
# (vllm-ascend 0.28.0rc1 snapshot; see vllm-ascend LICENSE).
"""Triton-Ascend implementation of compressor_from_projected (A2/A3).

Port of the production Triton kernels from vllm-ascend (Apache-2.0):
(https://github.com/vllm-project/vllm-ascend/blob/fc871e304c2440be79a880d5f83cd0fd8f47e6f6/vllm_ascend/ops/triton/compressor/compressor_triton.py):
  K2 `_pool_kernel`        :217-350  (token-aligned branch)
  pooled helper            :88-214
  K3 `_cache_update_kernel`:358-401

Differences from the vllm copy (task-book requirements):
  * `triton` / `triton.language` imported directly (no `vllm.triton_utils`);
  * `STATE_RING_ROWS = 32` defined locally (no vllm cache_config import);
  * `torch_npu` is never imported at module import time;
  * metadata is the task-book [5, R] INT32 table (rows: start / used /
    reserved / base / block) addressed directly instead of a separate block table;
  * token-aligned only: no RMSNorm fusion, no projection (K1) kernel.
"""

import torch
import triton
import triton.language as tl

STATE_RING_ROWS = 32
MAX_CHUNK_ROWS = 8


@triton.jit
def _pooled_blocked(
    group_idx,
    start_pos,
    seg_row_base,
    cache_row,
    kv_ptr,
    score_ptr,
    cache_ptr,
    prev_rows_ptr,
    prev_row_idx,
    offs_h,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    RATIO: tl.constexpr,
    RATIO_PAD: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_PREV_ROWS: tl.constexpr,
):
    """Pool one group in chunks with three passes: max, denominator, weighted sum.

    HAS_RES=1 means the group carries a leading residual; the residual rows come
    from the gathered predecessor row (prev_row_idx >= 0) or the ring history.
    """
    # Keep masked history lanes inside the projection allocation. Ascend may
    # form a DMA address for a masked lane before applying the load mask.
    history_ptr = cache_ptr + cache_row * CACHE_SIZE * 2 * HEAD_DIM
    history_slot_stride = 2 * HEAD_DIM
    if HAS_PREV_ROWS:
        if prev_row_idx >= 0:
            history_ptr = prev_rows_ptr + prev_row_idx * 2 * HEAD_DIM
            history_slot_stride = 0
    score_max = tl.full((HEAD_DIM,), -float("inf"), dtype=tl.float32)
    for chunk0 in range(0, RATIO_PAD, CHUNK_ROWS):
        rows = chunk0 + tl.arange(0, CHUNK_ROWS)
        row_valid = rows < RATIO
        token_pos = group_idx * RATIO + rows
        seg_off = token_pos - start_pos
        in_seg = seg_off >= 0
        score_seg = tl.load(
            score_ptr + (seg_row_base + tl.maximum(seg_off, 0))[:, None] * HEAD_DIM + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        if HAS_RES:
            slot = token_pos % CACHE_SIZE
            score_cache = tl.load(
                history_ptr + slot[:, None] * history_slot_stride + HEAD_DIM + offs_h[None, :],
                mask=(row_valid & (seg_off < 0))[:, None],
                other=0.0,
            )
            score = tl.where(in_seg[:, None], score_seg, score_cache)
        else:
            score = score_seg
        score = tl.where(row_valid[:, None], score, -float("inf"))
        score_max = tl.maximum(score_max, tl.max(score, axis=0))
    exp_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for chunk0 in range(0, RATIO_PAD, CHUNK_ROWS):
        rows = chunk0 + tl.arange(0, CHUNK_ROWS)
        row_valid = rows < RATIO
        token_pos = group_idx * RATIO + rows
        seg_off = token_pos - start_pos
        in_seg = seg_off >= 0
        score_seg = tl.load(
            score_ptr + (seg_row_base + tl.maximum(seg_off, 0))[:, None] * HEAD_DIM + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        if HAS_RES:
            slot = token_pos % CACHE_SIZE
            score_cache = tl.load(
                history_ptr + slot[:, None] * history_slot_stride + HEAD_DIM + offs_h[None, :],
                mask=(row_valid & (seg_off < 0))[:, None],
                other=0.0,
            )
            score = tl.where(in_seg[:, None], score_seg, score_cache)
        else:
            score = score_seg
        score = tl.where(row_valid[:, None], score, -float("inf"))
        exp_sum += tl.sum(tl.exp(score - score_max[None, :]), axis=0)
    pooled = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for chunk0 in range(0, RATIO_PAD, CHUNK_ROWS):
        rows = chunk0 + tl.arange(0, CHUNK_ROWS)
        row_valid = rows < RATIO
        token_pos = group_idx * RATIO + rows
        seg_off = token_pos - start_pos
        in_seg = seg_off >= 0
        score_seg = tl.load(
            score_ptr + (seg_row_base + tl.maximum(seg_off, 0))[:, None] * HEAD_DIM + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        if HAS_RES:
            slot = token_pos % CACHE_SIZE
            score_cache = tl.load(
                history_ptr + slot[:, None] * history_slot_stride + HEAD_DIM + offs_h[None, :],
                mask=(row_valid & (seg_off < 0))[:, None],
                other=0.0,
            )
            score = tl.where(in_seg[:, None], score_seg, score_cache)
        else:
            score = score_seg
        score = tl.where(row_valid[:, None], score, -float("inf"))
        prob = tl.exp(score - score_max[None, :]) / exp_sum[None, :]
        kv_seg = tl.load(
            kv_ptr + (seg_row_base + tl.maximum(seg_off, 0))[:, None] * HEAD_DIM + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        if HAS_RES:
            slot = token_pos % CACHE_SIZE
            kv_cache = tl.load(
                history_ptr + slot[:, None] * history_slot_stride + offs_h[None, :],
                mask=(row_valid & (seg_off < 0))[:, None],
                other=0.0,
            )
            kv_vals = tl.where(in_seg[:, None], kv_seg, kv_cache)
        else:
            kv_vals = kv_seg
        pooled += tl.sum(prob * kv_vals, axis=0)
    return pooled


@triton.jit(do_not_specialize=["total_group_tiles", "tiles_per_request", "num_requests", "num_cache_blocks"])
def _pool_kernel(
    out_ptr,
    kv_ptr,
    score_ptr,
    cache_ptr,
    prev_rows_ptr,
    prev_row_indices_ptr,
    meta_ptr,
    total_group_tiles,
    tiles_per_request,
    num_requests,
    num_cache_blocks,
    HEAD_DIM: tl.constexpr,
    CACHE_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    RATIO_PAD: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    TILE_GROUPS: tl.constexpr,
    HAS_PREV_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_h = tl.arange(0, HEAD_DIM)
    gidx = tl.arange(0, TILE_GROUPS)
    for tile_id in range(pid, total_group_tiles, tl.num_programs(0)):
        request = tile_id // tiles_per_request
        local_tile = tile_id - request * tiles_per_request
        start_pos = tl.load(meta_ptr + request)
        used_len = tl.load(meta_ptr + num_requests + request)
        groups_in_request = (start_pos + used_len) // RATIO - start_pos // RATIO
        cache_row = tl.load(meta_ptr + 4 * num_requests + request).to(tl.int64)
        valid_block = (cache_row > 0) & (cache_row < num_cache_blocks)
        if valid_block:
            seg_row_base = tl.load(meta_ptr + 3 * num_requests + request)
            gbase = local_tile * TILE_GROUPS
            first_group_idx = start_pos // RATIO + gbase
            residual_first = start_pos - first_group_idx * RATIO
            tile_full = gbase + TILE_GROUPS <= groups_in_request
            if (RATIO == 2) & tile_full & (residual_first <= 0):
                g_local = gbase + gidx
                group_idx = start_pos // RATIO + g_local
                row0 = seg_row_base + group_idx * RATIO - start_pos
                s0 = tl.load(score_ptr + row0[:, None] * HEAD_DIM + offs_h[None, :])
                s1 = tl.load(score_ptr + (row0 + 1)[:, None] * HEAD_DIM + offs_h[None, :])
                k0 = tl.load(kv_ptr + row0[:, None] * HEAD_DIM + offs_h[None, :])
                k1 = tl.load(kv_ptr + (row0 + 1)[:, None] * HEAD_DIM + offs_h[None, :])
                p1 = 1.0 / (1.0 + tl.exp(s0 - s1))
                pooled = k0 + p1 * (k1 - k0)
                out_rows = seg_row_base + (group_idx + 1) * RATIO - 1 - start_pos
                tl.store(out_ptr + out_rows[:, None] * HEAD_DIM + offs_h[None, :], pooled.to(tl.bfloat16))
            else:
                for j in range(0, TILE_GROUPS):
                    local_group = gbase + j
                    if local_group < groups_in_request:
                        group_idx = start_pos // RATIO + local_group
                        rows = tl.arange(0, CHUNK_ROWS)
                        token_pos = group_idx * RATIO + rows
                        seg_off = token_pos - start_pos
                        residual = start_pos - group_idx * RATIO
                        if residual > 0:
                            prev_row_idx = -1
                            if HAS_PREV_ROWS:
                                prev_row_idx = tl.load(prev_row_indices_ptr + request).to(tl.int64)
                            pooled = _pooled_blocked(
                                group_idx,
                                start_pos,
                                seg_row_base,
                                cache_row,
                                kv_ptr,
                                score_ptr,
                                cache_ptr,
                                prev_rows_ptr,
                                prev_row_idx,
                                offs_h,
                                CACHE_SIZE,
                                HEAD_DIM,
                                RATIO,
                                RATIO_PAD,
                                CHUNK_ROWS,
                                True,
                                HAS_PREV_ROWS,
                            )
                        else:
                            score = tl.load(score_ptr + (seg_row_base + seg_off)[:, None] * HEAD_DIM + offs_h[None, :])
                            score_max = tl.max(score, axis=0)
                            e = tl.exp(score - score_max[None, :])
                            exp_sum = tl.sum(e, axis=0)
                            prob = e / exp_sum[None, :]
                            kv_vals = tl.load(kv_ptr + (seg_row_base + seg_off)[:, None] * HEAD_DIM + offs_h[None, :])
                            pooled = tl.sum(prob * kv_vals, axis=0)
                        out_row = seg_row_base + (group_idx + 1) * RATIO - 1 - start_pos
                        tl.store(out_ptr + out_row * HEAD_DIM + offs_h, pooled.to(tl.bfloat16))


@triton.jit(do_not_specialize=["num_requests", "num_cache_blocks"])
def _cache_update_kernel(
    kv_ptr,
    score_ptr,
    cache_ptr,
    meta_ptr,
    num_requests,
    num_cache_blocks,
    HEAD_DIM: tl.constexpr,
    CACHE_SIZE: tl.constexpr,
):
    """Update the last min(used, CACHE_SIZE) ring rows per request.

    Full 32-row tails are copied as one contiguous [CACHE_SIZE, HEAD_DIM] tile
    (this was ~10x faster than per-row task loops in the floor control), while
    partial tails keep the safe per-row loop and the wrapped-slot case uses the
    same vector tile with modulo slot addressing.
    """
    pid = tl.program_id(0)
    offs_h = tl.arange(0, HEAD_DIM)
    rows = tl.arange(0, CACHE_SIZE)
    for request in range(pid, num_requests, tl.num_programs(0)):
        used_len = tl.load(meta_ptr + num_requests + request)
        tail_count = used_len if used_len < CACHE_SIZE else CACHE_SIZE
        cache_row = tl.load(meta_ptr + 4 * num_requests + request).to(tl.int64)
        if (cache_row > 0) & (cache_row < num_cache_blocks):
            if tail_count == CACHE_SIZE:
                start_pos = tl.load(meta_ptr + request)
                base_row = tl.load(meta_ptr + 3 * num_requests + request)
                tail_base = used_len - CACHE_SIZE
                src_rows = base_row + tail_base + rows
                kv_vals = tl.load(kv_ptr + src_rows[:, None] * HEAD_DIM + offs_h[None, :])
                score_vals = tl.load(score_ptr + src_rows[:, None] * HEAD_DIM + offs_h[None, :])
                slot_start = (start_pos + tail_base) % CACHE_SIZE
                if slot_start == 0:
                    dst = (cache_row * CACHE_SIZE + rows)[:, None] * (2 * HEAD_DIM)
                    tl.store(cache_ptr + dst + offs_h[None, :], kv_vals)
                    tl.store(cache_ptr + dst + HEAD_DIM + offs_h[None, :], score_vals)
                else:
                    slot = (slot_start + rows) % CACHE_SIZE
                    dst = (cache_row * CACHE_SIZE + slot)[:, None] * (2 * HEAD_DIM)
                    tl.store(cache_ptr + dst + offs_h[None, :], kv_vals)
                    tl.store(cache_ptr + dst + HEAD_DIM + offs_h[None, :], score_vals)
            else:
                if tail_count > 0:
                    start_pos = tl.load(meta_ptr + request)
                    base_row = tl.load(meta_ptr + 3 * num_requests + request)
                    for i in range(0, tail_count):
                        row = base_row + used_len - tail_count + i
                        slot = (start_pos + used_len - tail_count + i) % CACHE_SIZE
                        kv_vals = tl.load(kv_ptr + row * HEAD_DIM + offs_h)
                        score_vals = tl.load(score_ptr + row * HEAD_DIM + offs_h)
                        base = (cache_row * CACHE_SIZE + slot) * 2 * HEAD_DIM
                        tl.store(cache_ptr + base + offs_h, kv_vals)
                        tl.store(cache_ptr + base + HEAD_DIM + offs_h, score_vals)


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
    """Forward wrapper bound as ``compressor_from_projected_fwd``."""
    out.zero_()
    tokens, width = kv.shape
    requests = metadata.shape[1]
    if tokens == 0 or requests == 0 or max_query_len == 0:
        return out

    num_blocks = state_cache.shape[0]
    groups = (max_query_len + 1) // 2
    tile_groups = 8
    tiles_per_request = (groups + tile_groups - 1) // tile_groups
    total_group_tiles = requests * tiles_per_request
    # Same-stream launch order is required: residual reads precede ring writes.
    _pool_kernel[(min(num_cores, total_group_tiles),)](
        out,
        kv,
        scores,
        state_cache,
        prev_rows,
        prev_row_indices,
        metadata,
        total_group_tiles,
        tiles_per_request,
        requests,
        num_blocks,
        HEAD_DIM=width,
        CACHE_SIZE=STATE_RING_ROWS,
        RATIO=2,
        RATIO_PAD=2,
        CHUNK_ROWS=2,
        TILE_GROUPS=tile_groups,
        HAS_PREV_ROWS=prev_rows is not None,
    )
    if prev_rows is not None:
        return out
    _cache_update_kernel[(min(num_cores, requests),)](
        kv,
        scores,
        state_cache,
        metadata,
        requests,
        num_blocks,
        HEAD_DIM=width,
        CACHE_SIZE=STATE_RING_ROWS,
    )
    return out
