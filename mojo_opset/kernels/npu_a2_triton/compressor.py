"""Ascend Triton implementation of compressor_from_projected (K2 pooling + K3 ring update).

Decoupled from vllm-ascend: imports triton directly, defines STATE_RING_ROWS locally,
and avoids module-import-time torch_npu dependency.

Ascend Vector Core optimizations & correctness guarantees:
- K2 (`_pool_kernel`):
  * Exact upstream 2-row softmax pooling arithmetic order: `den = e0 + e1; p0 = e0 / den;
    p1 = e1 / den; pooled = p0 * k0 + p1 * k1` (prevents intermediate overflow on large-magnitude
    `kv` inputs such as `kv = 2^127, scores = 0`).
  * Chunk-major scheduling (`chunk_idx = task_id // num_batch; batch = task_id % num_batch`):
    all requests advance in lockstep from chunk 0 to the final tail chunk so that every
    request's last 32 rows (`kv` & `scores`) are read LAST by K2 and remain 100% L2-resident
    when K3 launches immediately afterward (eliminating L2 eviction on large prefill shapes
    such as `8x8192-prefill` 335 MB and `256x128-requests` 168 MB).
  * Multi-pair `BLOCK_G` chunking (32 pairs for D=128, 16 for D=256, 8 for D=512) with
    pure-affine 2D strided loads/stores and single-pass odd-start leading residual path.
  * INT64 widening of `start_pos`, `used_len`, `seg_row_base`, `cache_row`, and `prev_row_idx`
    before any addition or pointer arithmetic (`start_pos = INT32_MAX` and `page = 65536, D = 512`).
  * On the ring path (`not HAS_PREV_ROWS`), core 0 records a 1-element on-device monotonicity
    flag (`dup_flag`) at the end of K2 so it stays L2-resident for K3 with zero host sync.
- K3 (`_cache_update_kernel`):
  * Chunk-aligned unmasked 2D DMA bursts (`BLOCK_W = 32` for D=128, `16` for D=512) with
    constexpr `CPB` (eliminates runtime division), `SINGLE_PASS` constant step=1 on small grids,
    parity-swizzled chunk scheduling for balanced wrap distribution across even core counts,
    INT32 intra-tile offsets on INT64 base pointers, hoisted back-to-back metadata loads,
    bitwise ring modulo (`& 31`), and a 1D single-row wrap fast path (`seg1_len == 1`).
  * Deterministic cross-request same-page serialization: when `dup_flag != 0` (duplicate or
    non-monotonic `block_table`), core 0 executes all chunks in strictly ascending batch and
    slot order (bit-exact with sequential Torch reference) while other cores exit cleanly.
- Zero host reads of `metadata`; `@libentry()` + `do_not_specialize` keeps JIT cache minimal.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import libentry

STATE_RING_ROWS = 32


@libentry()
@triton.jit(
    do_not_specialize=[
        "total_chunks",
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
    dup_flag_ptr,
    total_chunks,
    num_batch,
    num_cache_blocks,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
    HAS_PREV_ROWS: tl.constexpr,
):
    """Token-aligned 2-row softmax pooling (K2) with exact upstream arithmetic order."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_h = tl.arange(0, HEAD_DIM)
    offs_g = tl.arange(0, BLOCK_G)
    stride_2 = 2 * HEAD_DIM

    for task_id in range(pid, total_chunks, num_progs):
        # Chunk-major schedule: all batches finish their tail chunks last -> tail rows stay L2-hot for K3.
        chunk_idx = task_id // num_batch
        batch = task_id - chunk_idx * num_batch

        # Widen start_pos, used_len, and cache_row to INT64 before any arithmetic.
        start_pos = tl.load(meta_ptr + batch).to(tl.int64)
        used_len = tl.load(meta_ptr + num_batch + batch).to(tl.int64)
        cache_row = tl.load(block_table_ptr + batch).to(tl.int64)
        groups_in_batch = (start_pos + used_len) // 2 - start_pos // 2
        residual = start_pos - 2 * (start_pos // 2)
        interior_groups = groups_in_batch - residual
        i_start = (chunk_idx * BLOCK_G).to(tl.int64)

        has_lead = (chunk_idx == 0) & (residual == 1) & (groups_in_batch > 0)
        has_interior = i_start < interior_groups
        valid_req = (cache_row > 0) & (cache_row < num_cache_blocks) & (has_lead | has_interior)

        if valid_req:
            seg_row_base = tl.load(meta_ptr + 3 * num_batch + batch).to(tl.int64)

            if has_lead:
                slot = (start_pos - 1) & (CACHE_SIZE - 1)
                hist_base = cache_ptr + (cache_row * CACHE_SIZE + slot) * stride_2
                if HAS_PREV_ROWS:
                    prev_row_idx = tl.load(prev_row_indices_ptr + batch).to(tl.int64)
                    if prev_row_idx >= 0:
                        hist_base = prev_rows_ptr + prev_row_idx * stride_2

                row_off = seg_row_base * HEAD_DIM
                s0_r = tl.load(hist_base + HEAD_DIM + offs_h)
                s1_r = tl.load(score_ptr + row_off + offs_h)
                m_r = tl.maximum(s0_r, s1_r)
                e0_r = tl.exp(s0_r - m_r)
                e1_r = tl.exp(s1_r - m_r)
                den_r = e0_r + e1_r
                p0_r = e0_r / den_r
                p1_r = e1_r / den_r
                k0_r = tl.load(hist_base + offs_h)
                k1_r = tl.load(kv_ptr + row_off + offs_h)
                pooled_r = p0_r * k0_r + p1_r * k1_r
                tl.store(out_ptr + row_off + offs_h, pooled_r.to(tl.bfloat16))

            if has_interior:
                rem = interior_groups - i_start
                g_mask = offs_g.to(tl.int64) < rem
                row_base = seg_row_base + residual + 2 * i_start
                base_off = row_base * HEAD_DIM
                offs_2d = offs_g[:, None] * stride_2 + offs_h[None, :]

                s0 = tl.load(score_ptr + base_off + offs_2d, mask=g_mask[:, None], other=0.0)
                s1 = tl.load(score_ptr + base_off + HEAD_DIM + offs_2d, mask=g_mask[:, None], other=0.0)
                m = tl.maximum(s0, s1)
                e0 = tl.exp(s0 - m)
                e1 = tl.exp(s1 - m)
                den = e0 + e1
                p0 = e0 / den
                p1 = e1 / den

                k0 = tl.load(kv_ptr + base_off + offs_2d, mask=g_mask[:, None], other=0.0)
                k1 = tl.load(kv_ptr + base_off + HEAD_DIM + offs_2d, mask=g_mask[:, None], other=0.0)
                pooled = p0 * k0 + p1 * k1
                tl.store(
                    out_ptr + base_off + HEAD_DIM + offs_2d,
                    pooled.to(tl.bfloat16),
                    mask=g_mask[:, None],
                )

    # Record block_table strict-monotonicity flag on device at end of K2 (L2-hot for K3).
    if not HAS_PREV_ROWS:
        if pid == 0:
            offs_chk = tl.arange(0, 64)
            non_inc = 0
            for c0 in range(0, num_batch - 1, 64):
                ci = c0 + offs_chk
                cm = ci < (num_batch - 1)
                a = tl.load(block_table_ptr + ci, mask=cm, other=0)
                b = tl.load(block_table_ptr + ci + 1, mask=cm, other=1)
                non_inc += tl.sum(((a >= b) & cm).to(tl.int32))
            tl.store(dup_flag_ptr, non_inc)


@libentry()
@triton.jit(
    do_not_specialize=[
        "total_chunks",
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
    dup_flag_ptr,
    total_chunks,
    num_batch,
    num_cache_blocks,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_W: tl.constexpr,
    CPB: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """Bit-exact FP32 ring-tail update (K3) with unmasked DMA bursts & deterministic conflict safety."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_h = tl.arange(0, HEAD_DIM)
    offs_w = tl.arange(0, BLOCK_W)
    stride_2 = 2 * HEAD_DIM
    src_offs_2d = offs_w[:, None] * HEAD_DIM + offs_h[None, :]
    dst_offs_2d = offs_w[:, None] * stride_2 + offs_h[None, :]

    all_unique = tl.load(dup_flag_ptr) == 0
    if SINGLE_PASS:
        # Compile-time step=1 for small grids (total_chunks <= num_cores) eliminates dynamic-stride overhead.
        t_start = pid if all_unique else 0
        t_stop = (pid + 1) if all_unique else (total_chunks if pid == 0 else 0)
        t_step = 1
    else:
        t_start = pid if all_unique else 0
        t_stop = total_chunks if (all_unique | (pid == 0)) else 0
        t_step = num_progs if all_unique else 1
        can_swizzle = all_unique & ((num_progs & 1) == 0)
        iter_idx = 0

    for task_id in range(t_start, t_stop, t_step):
        if CPB == 1:
            batch = task_id
            w_start = 0
        else:
            batch = task_id // CPB
            chunk_idx = task_id - batch * CPB
            if not SINGLE_PASS:
                if CPB == 2:
                    # Parity swizzle balances wrap chunks across even/odd cores when num_progs is even.
                    swizzle = iter_idx if can_swizzle else 0
                    chunk_idx = (chunk_idx ^ swizzle) & 1
            w_start = chunk_idx * BLOCK_W
        if not SINGLE_PASS:
            iter_idx += 1

        # Hoist all 4 scalar metadata loads back-to-back before branching to hide GM RTT.
        start_pos = tl.load(meta_ptr + batch).to(tl.int64)
        used_len = tl.load(meta_ptr + num_batch + batch).to(tl.int64)
        seg_row_base = tl.load(meta_ptr + 3 * num_batch + batch).to(tl.int64)
        cache_row = tl.load(block_table_ptr + batch).to(tl.int64)

        tail_count = tl.minimum(used_len, CACHE_SIZE)
        valid_req = (cache_row > 0) & (cache_row < num_cache_blocks) & (w_start < tail_count)

        if valid_req:
            tail_off = used_len - tail_count + w_start
            proj_base = seg_row_base + tail_off
            rem = tail_count - w_start
            chunk_n = tl.minimum(rem, BLOCK_W)

            slot0 = (start_pos + tail_off) & (CACHE_SIZE - 1)
            seg1_len = CACHE_SIZE - slot0
            cache_page_ptr = cache_ptr + cache_row * CACHE_SIZE * stride_2

            if chunk_n <= seg1_len:
                src_base = proj_base * HEAD_DIM
                dst_base_ptr = cache_page_ptr + slot0 * stride_2
                if chunk_n == BLOCK_W:
                    kv_vals = tl.load(kv_ptr + src_base + src_offs_2d)
                    score_vals = tl.load(score_ptr + src_base + src_offs_2d)
                    tl.store(dst_base_ptr + dst_offs_2d, kv_vals)
                    tl.store(dst_base_ptr + HEAD_DIM + dst_offs_2d, score_vals)
                else:
                    w_mask = offs_w < chunk_n
                    kv_vals = tl.load(kv_ptr + src_base + src_offs_2d, mask=w_mask[:, None], other=0.0)
                    score_vals = tl.load(score_ptr + src_base + src_offs_2d, mask=w_mask[:, None], other=0.0)
                    tl.store(dst_base_ptr + dst_offs_2d, kv_vals, mask=w_mask[:, None])
                    tl.store(dst_base_ptr + HEAD_DIM + dst_offs_2d, score_vals, mask=w_mask[:, None])
            else:
                src_base1 = proj_base * HEAD_DIM
                dst_base1 = cache_page_ptr + slot0 * stride_2
                if seg1_len == 1:
                    kv1s = tl.load(kv_ptr + src_base1 + offs_h)
                    sc1s = tl.load(score_ptr + src_base1 + offs_h)
                    tl.store(dst_base1 + offs_h, kv1s)
                    tl.store(dst_base1 + HEAD_DIM + offs_h, sc1s)
                else:
                    m1 = offs_w < seg1_len
                    kv1 = tl.load(kv_ptr + src_base1 + src_offs_2d, mask=m1[:, None], other=0.0)
                    sc1 = tl.load(score_ptr + src_base1 + src_offs_2d, mask=m1[:, None], other=0.0)
                    tl.store(dst_base1 + dst_offs_2d, kv1, mask=m1[:, None])
                    tl.store(dst_base1 + HEAD_DIM + dst_offs_2d, sc1, mask=m1[:, None])

                n2 = chunk_n - seg1_len
                m2 = offs_w < n2
                src_base2 = (proj_base + seg1_len) * HEAD_DIM
                kv2 = tl.load(kv_ptr + src_base2 + src_offs_2d, mask=m2[:, None], other=0.0)
                sc2 = tl.load(score_ptr + src_base2 + src_offs_2d, mask=m2[:, None], other=0.0)
                tl.store(cache_page_ptr + dst_offs_2d, kv2, mask=m2[:, None])
                tl.store(cache_page_ptr + HEAD_DIM + dst_offs_2d, sc2, mask=m2[:, None])


def _select_block_g(width: int) -> int:
    if width <= 128:
        return 32
    if width <= 256:
        return 16
    if width <= 512:
        return 8
    return max(1, 4096 // width)


def _select_block_w(width: int) -> int:
    if width <= 128:
        return 32
    if width <= 512:
        return 16
    return max(1, 4096 // width)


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
    """Zero `out`, launch K2 pooling kernel and (on ring path) K3 cache-update kernel."""
    out.zero_()
    tokens, width = kv.shape
    batches = metadata.shape[1]
    if tokens == 0 or batches == 0 or max_query_len == 0:
        return out
    if kv.device.type != "npu":
        raise ValueError("Projected Triton compressor requires an NPU")

    groups = (max_query_len + 1) // 2
    block_g = _select_block_g(width)
    chunks_per_batch_k2 = (groups + block_g - 1) // block_g
    total_chunks_k2 = batches * chunks_per_batch_k2

    has_prev = prev_rows is not None
    dup_flag = metadata if has_prev else torch.empty((1,), dtype=torch.int32, device=kv.device)

    # Same-stream launch order: K2 residual reads precede K3 ring writes.
    _pool_kernel[(min(num_cores, total_chunks_k2),)](
        out,
        kv,
        scores,
        state_cache,
        prev_rows if has_prev else kv,
        prev_row_indices if has_prev else metadata,
        metadata,
        metadata[4],
        dup_flag,
        total_chunks_k2,
        batches,
        state_cache.shape[0],
        CACHE_SIZE=STATE_RING_ROWS,
        HEAD_DIM=width,
        BLOCK_G=block_g,
        HAS_PREV_ROWS=has_prev,
    )
    if has_prev:
        return out

    writes = min(max_query_len, STATE_RING_ROWS)
    block_w = _select_block_w(width)
    chunks_per_batch_k3 = (writes + block_w - 1) // block_w
    total_chunks_k3 = batches * chunks_per_batch_k3
    _cache_update_kernel[(min(num_cores, total_chunks_k3),)](
        kv,
        scores,
        state_cache,
        metadata,
        metadata[4],
        dup_flag,
        total_chunks_k3,
        batches,
        state_cache.shape[0],
        CACHE_SIZE=STATE_RING_ROWS,
        HEAD_DIM=width,
        BLOCK_W=block_w,
        CPB=chunks_per_batch_k3,
        SINGLE_PASS=(total_chunks_k3 <= num_cores),
    )
    return out
