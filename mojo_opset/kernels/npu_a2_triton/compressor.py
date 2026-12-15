# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for Ascend NPU by the mojo_opset contributors.
"""Ascend A2/A3 Triton kernels for token-aligned C2 pooling and ring-state upkeep."""

from typing import Optional

import torch
import triton
import triton.language as tl

try:
    from triton.runtime.libentry import libentry
except ImportError:

    def libentry():
        def _decorator(fn):
            return fn

        return _decorator


STATE_RING_ROWS = 32
_RATIO = 2


@libentry()
@triton.jit(
    do_not_specialize=[
        "total_tasks",
        "tasks_per_batch",
        "num_batch",
        "num_cache_blocks",
    ]
)
def _pool_kernel(
    out_ptr,
    kv_ptr,
    score_ptr,
    cache_ptr,
    prev_rows_ptr,
    prev_row_indices_ptr,
    meta_ptr,
    block_table_ptr,
    total_tasks,
    tasks_per_batch,
    num_batch,
    num_cache_blocks,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    RATIO: tl.constexpr,
    GROUPS_TILE: tl.constexpr,
    HAS_PREV_ROWS: tl.constexpr,
):
    """Pool completed global even/odd token pairs into BF16 rows at completion-token positions."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_h = tl.arange(0, HEAD_DIM)
    offs_g = tl.arange(0, GROUPS_TILE)
    # Hoist invariant 2D tile offsets outside the persistent loop to minimize scalar overhead.
    row_offs = (2 * offs_g).to(tl.int64)[:, None] * HEAD_DIM + offs_h[None, :]

    for task_id in range(pid, total_tasks, num_progs):
        batch = task_id // tasks_per_batch
        task = task_id - batch * tasks_per_batch
        # Widen page index to INT64 before offset math to prevent INT32 overflow at block=65536, D=512.
        cache_row = tl.load(block_table_ptr + batch).to(tl.int64)
        valid_page = (cache_row > 0) & (cache_row < num_cache_blocks)
        if valid_page:
            start_pos = tl.load(meta_ptr + batch)
            used_len = tl.load(meta_ptr + num_batch + batch)
            first_group = start_pos // RATIO
            groups_in_batch = (start_pos + used_len) // RATIO - first_group
            g_lo = task * GROUPS_TILE
            if g_lo < groups_in_batch:
                seg_row_base = tl.load(meta_ptr + 3 * num_batch + batch).to(tl.int64)
                residual = start_pos - first_group * RATIO
                has_res = residual > 0
                is_res_task = (task == 0) & has_res

                if (~is_res_task) & (g_lo + GROUPS_TILE <= groups_in_batch):
                    # Fast path: full unmasked clean tile with hoisted affine offsets and pipelined loads.
                    row0_base = (seg_row_base + (2 * g_lo - residual).to(tl.int64)) * HEAD_DIM
                    addr0 = row0_base + row_offs
                    addr1 = addr0 + HEAD_DIM
                    s0_t = tl.load(score_ptr + addr0)
                    s1_t = tl.load(score_ptr + addr1)
                    k0_t = tl.load(kv_ptr + addr0)
                    k1_t = tl.load(kv_ptr + addr1)
                    m_t = tl.maximum(s0_t, s1_t)
                    e0_t = tl.exp(s0_t - m_t)
                    e1_t = tl.exp(s1_t - m_t)
                    inv_denom = 1.0 / (e0_t + e1_t)
                    pooled_t = (e0_t * inv_denom) * k0_t + (e1_t * inv_denom) * k1_t
                    tl.store(out_ptr + addr1, pooled_t.to(tl.bfloat16))
                elif is_res_task:
                    # Leading residual pair at local offset 0: predecessor from gathered row or ring cache.
                    use_prev = False
                    prev_row_idx = tl.cast(-1, tl.int64)
                    if HAS_PREV_ROWS:
                        prev_row_idx = tl.load(prev_row_indices_ptr + batch).to(tl.int64)
                        use_prev = prev_row_idx >= 0
                    if use_prev:
                        prev_base = prev_row_idx * (2 * HEAD_DIM)
                        k0 = tl.load(prev_rows_ptr + prev_base + offs_h)
                        s0 = tl.load(prev_rows_ptr + prev_base + HEAD_DIM + offs_h)
                    else:
                        slot = ((start_pos - 1) % CACHE_SIZE).to(tl.int64)
                        hist_base = (cache_row * CACHE_SIZE + slot) * (2 * HEAD_DIM)
                        k0 = tl.load(cache_ptr + hist_base + offs_h)
                        s0 = tl.load(cache_ptr + hist_base + HEAD_DIM + offs_h)

                    row1_base = seg_row_base * HEAD_DIM
                    s1 = tl.load(score_ptr + row1_base + offs_h)
                    k1 = tl.load(kv_ptr + row1_base + offs_h)
                    m0 = tl.maximum(s0, s1)
                    e0 = tl.exp(s0 - m0)
                    e1 = tl.exp(s1 - m0)
                    inv_denom0 = 1.0 / (e0 + e1)
                    pooled0 = (e0 * inv_denom0) * k0 + (e1 * inv_denom0) * k1
                    tl.store(out_ptr + row1_base + offs_h, pooled0.to(tl.bfloat16))

                    # Remaining clean pairs in task 0: groups [1, min(GROUPS_TILE, groups_in_batch)).
                    if GROUPS_TILE > 1:
                        if groups_in_batch > 1:
                            g_valid = (offs_g >= 1) & (offs_g < groups_in_batch)
                            safe_g = tl.where(g_valid, offs_g, 1)
                            seg_first = (2 * safe_g - 1).to(tl.int64)
                            addr0 = (seg_row_base + seg_first)[:, None] * HEAD_DIM + offs_h[None, :]
                            addr1 = addr0 + HEAD_DIM
                            s0_t = tl.load(score_ptr + addr0, mask=g_valid[:, None], other=0.0)
                            s1_t = tl.load(score_ptr + addr1, mask=g_valid[:, None], other=0.0)
                            k0_t = tl.load(kv_ptr + addr0, mask=g_valid[:, None], other=0.0)
                            k1_t = tl.load(kv_ptr + addr1, mask=g_valid[:, None], other=0.0)
                            m_t = tl.maximum(s0_t, s1_t)
                            e0_t = tl.exp(s0_t - m_t)
                            e1_t = tl.exp(s1_t - m_t)
                            inv_denom = 1.0 / (e0_t + e1_t)
                            pooled_t = (e0_t * inv_denom) * k0_t + (e1_t * inv_denom) * k1_t
                            tl.store(out_ptr + addr1, pooled_t.to(tl.bfloat16), mask=g_valid[:, None])
                else:
                    # Partial tail tile: clamp masked lane indices to stay strictly in-bounds.
                    g_idx = g_lo + offs_g
                    g_valid = g_idx < groups_in_batch
                    safe_g = tl.minimum(g_idx, groups_in_batch - 1)
                    seg_first = (2 * safe_g - residual).to(tl.int64)
                    addr0 = (seg_row_base + seg_first)[:, None] * HEAD_DIM + offs_h[None, :]
                    addr1 = addr0 + HEAD_DIM
                    s0_t = tl.load(score_ptr + addr0, mask=g_valid[:, None], other=0.0)
                    s1_t = tl.load(score_ptr + addr1, mask=g_valid[:, None], other=0.0)
                    k0_t = tl.load(kv_ptr + addr0, mask=g_valid[:, None], other=0.0)
                    k1_t = tl.load(kv_ptr + addr1, mask=g_valid[:, None], other=0.0)
                    m_t = tl.maximum(s0_t, s1_t)
                    e0_t = tl.exp(s0_t - m_t)
                    e1_t = tl.exp(s1_t - m_t)
                    inv_denom = 1.0 / (e0_t + e1_t)
                    pooled_t = (e0_t * inv_denom) * k0_t + (e1_t * inv_denom) * k1_t
                    tl.store(out_ptr + addr1, pooled_t.to(tl.bfloat16), mask=g_valid[:, None])


@libentry()
@triton.jit(
    do_not_specialize=[
        "total_tasks",
        "tasks_per_batch",
        "num_batch",
        "num_cache_blocks",
    ]
)
def _cache_update_kernel(
    kv_ptr,
    score_ptr,
    cache_ptr,
    meta_ptr,
    block_table_ptr,
    total_tasks,
    tasks_per_batch,
    num_batch,
    num_cache_blocks,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CHUNK_W: tl.constexpr,
):
    """Copy the last min(used_len, CACHE_SIZE) projected rows per request into the ring cache."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_w = tl.arange(0, CHUNK_W)
    offs_h = tl.arange(0, HEAD_DIM)
    # Hoist invariant 2D DMA offsets outside the persistent loop.
    src_offs_full = offs_w.to(tl.int64)[:, None] * HEAD_DIM + offs_h[None, :]
    dst_offs_full = offs_w.to(tl.int64)[:, None] * (2 * HEAD_DIM) + offs_h[None, :]

    for task_id in range(pid, total_tasks, num_progs):
        batch = task_id // tasks_per_batch
        task = task_id - batch * tasks_per_batch
        cache_row = tl.load(block_table_ptr + batch).to(tl.int64)
        valid_page = (cache_row > 0) & (cache_row < num_cache_blocks)
        if valid_page:
            used_len = tl.load(meta_ptr + num_batch + batch)
            tail_count = tl.minimum(used_len, CACHE_SIZE)
            write_lo = task * CHUNK_W
            if write_lo < tail_count:
                start_pos = tl.load(meta_ptr + batch)
                seg_row_base = tl.load(meta_ptr + 3 * num_batch + batch).to(tl.int64)
                token_lo = used_len - tail_count + write_lo
                n_valid = tl.minimum(CHUNK_W, tail_count - write_lo)
                slot0 = (start_pos + token_lo) % CACHE_SIZE
                n1 = tl.minimum(n_valid, CACHE_SIZE - slot0)
                n2 = n_valid - n1

                if n1 == CHUNK_W:
                    # Unmasked contiguous 2D affine DMA path (zero wrap, full chunk).
                    src_base = (seg_row_base + token_lo) * HEAD_DIM
                    kv_vals = tl.load(kv_ptr + src_base + src_offs_full)
                    sc_vals = tl.load(score_ptr + src_base + src_offs_full)
                    dst_base = (cache_row * CACHE_SIZE + slot0.to(tl.int64)) * (2 * HEAD_DIM)
                    tl.store(cache_ptr + dst_base + dst_offs_full, kv_vals)
                    tl.store(cache_ptr + dst_base + dst_offs_full + HEAD_DIM, sc_vals)
                else:
                    # Pre-wrap linear segment [slot0, slot0 + n1).
                    mask1 = offs_w < n1
                    safe_w1 = tl.minimum(offs_w, n1 - 1).to(tl.int64)
                    src_base1 = (seg_row_base + token_lo) * HEAD_DIM
                    src_offs1 = safe_w1[:, None] * HEAD_DIM + offs_h[None, :]
                    kv1 = tl.load(kv_ptr + src_base1 + src_offs1, mask=mask1[:, None], other=0.0)
                    sc1 = tl.load(score_ptr + src_base1 + src_offs1, mask=mask1[:, None], other=0.0)
                    dst_base1 = (cache_row * CACHE_SIZE + slot0.to(tl.int64)) * (2 * HEAD_DIM)
                    dst_offs1 = safe_w1[:, None] * (2 * HEAD_DIM) + offs_h[None, :]
                    tl.store(cache_ptr + dst_base1 + dst_offs1, kv1, mask=mask1[:, None])
                    tl.store(cache_ptr + dst_base1 + dst_offs1 + HEAD_DIM, sc1, mask=mask1[:, None])

                    # Post-wrap linear segment [0, n2).
                    if n2 > 0:
                        mask2 = offs_w < n2
                        safe_w2 = tl.minimum(offs_w, n2 - 1).to(tl.int64)
                        src_base2 = (seg_row_base + token_lo + n1) * HEAD_DIM
                        src_offs2 = safe_w2[:, None] * HEAD_DIM + offs_h[None, :]
                        kv2 = tl.load(kv_ptr + src_base2 + src_offs2, mask=mask2[:, None], other=0.0)
                        sc2 = tl.load(score_ptr + src_base2 + src_offs2, mask=mask2[:, None], other=0.0)
                        dst_base2 = (cache_row * CACHE_SIZE) * (2 * HEAD_DIM)
                        dst_offs2 = safe_w2[:, None] * (2 * HEAD_DIM) + offs_h[None, :]
                        tl.store(cache_ptr + dst_base2 + dst_offs2, kv2, mask=mask2[:, None])
                        tl.store(cache_ptr + dst_base2 + dst_offs2 + HEAD_DIM, sc2, mask=mask2[:, None])


def _select_pool_tile(batches: int, max_groups: int, width: int, num_cores: int) -> int:
    """Choose a power-of-two GROUPS_TILE that fits UB and saturates vector cores."""
    tile = min(32, max(1, 4096 // width))
    while tile > 1 and batches * ((max_groups + tile - 1) // tile) < num_cores:
        tile //= 2
    return tile


def _select_cache_chunk(batches: int, writes: int, width: int, num_cores: int) -> int:
    """Choose a power-of-two CHUNK_W for ring tail writes."""
    chunk = min(32, max(1, 8192 // width))
    while chunk > 1 and (chunk > writes or batches * ((writes + chunk - 1) // chunk) < num_cores):
        chunk //= 2
    return max(1, chunk)


def compressor_from_projected_fwd(
    kv: torch.Tensor,
    scores: torch.Tensor,
    state_cache: torch.Tensor,
    metadata: torch.Tensor,
    out: torch.Tensor,
    max_query_len: int,
    num_cores: int,
    prev_rows: Optional[torch.Tensor] = None,
    prev_row_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero `out`, launch K2 pooling kernel and (on ring path) K3 cache update kernel."""
    out.zero_()
    tokens, width = kv.shape
    batches = metadata.shape[1]
    if tokens == 0 or batches == 0 or max_query_len == 0:
        return out
    if kv.device.type != "npu":
        raise ValueError("Projected Triton compressor requires an NPU")

    max_groups = (max_query_len + 1) // _RATIO
    groups_tile = _select_pool_tile(batches, max_groups, width, num_cores)
    pool_tasks_per_batch = (max_groups + groups_tile - 1) // groups_tile
    total_pool_tasks = batches * pool_tasks_per_batch

    # Same-stream launch order is required: residual reads in K2 precede ring writes in K3.
    _pool_kernel[(min(num_cores, total_pool_tasks),)](
        out,
        kv,
        scores,
        state_cache,
        prev_rows if prev_rows is not None else kv,
        prev_row_indices if prev_row_indices is not None else metadata,
        metadata,
        metadata[4],
        total_pool_tasks,
        pool_tasks_per_batch,
        batches,
        state_cache.shape[0],
        CACHE_SIZE=STATE_RING_ROWS,
        HEAD_DIM=width,
        RATIO=_RATIO,
        GROUPS_TILE=groups_tile,
        HAS_PREV_ROWS=prev_rows is not None,
    )

    if prev_rows is not None:
        return out

    writes = min(max_query_len, STATE_RING_ROWS)
    chunk_w = _select_cache_chunk(batches, writes, width, num_cores)
    cache_tasks_per_batch = (writes + chunk_w - 1) // chunk_w
    total_cache_tasks = batches * cache_tasks_per_batch

    _cache_update_kernel[(min(num_cores, total_cache_tasks),)](
        kv,
        scores,
        state_cache,
        metadata,
        metadata[4],
        total_cache_tasks,
        cache_tasks_per_batch,
        batches,
        state_cache.shape[0],
        CACHE_SIZE=STATE_RING_ROWS,
        HEAD_DIM=width,
        CHUNK_W=chunk_w,
    )
    return out
