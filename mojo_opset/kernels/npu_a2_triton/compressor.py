"""Triton-Ascend implementation of token-aligned C2 pooling and ring upkeep.

Ported from vllm-ascend's ``vllm_ascend/ops/triton/compressor/compressor_triton.py``
(commit fc871e304) with the vllm-ascend dependencies removed:

* ``vllm.triton_utils`` is replaced by a direct ``triton`` / ``triton.language`` import;
* ``STATE_RING_ROWS`` is defined here instead of ``vllm_ascend.models.deepseek_v41.cache_config``;
* the projection GEMM (K1), the general non-token-aligned entry, the PCP ring-append
  helper and the pure-PyTorch reference are left in vllm-ascend. The device-independent
  reference lives in ``mojo_opset/kernels/torch/compressor.py``.

Kernel stages and ordering:

  K0 ``_zero_bf16_kernel``     clears ``out``. Replaces ``out.zero_()``, whose ACLNN
                               dispatch costs ~280 us per call.
  K2 ``_pool_kernel``          group pooling over global pairs.
  K3 ``_cache_update_kernel``  writes the last ``min(used, 32)`` ring rows as
                               ``concat(kv_row, scores_row)``, FP32 verbatim.

K2 must run before K3 on the same stream: tail writes and leading residual reads may
touch the same slot.

Both kernels launch a ``(request, slice)`` grid and read the per-request metadata once
per program. The pair loop then loads a whole tile as one flat contiguous range and
reshapes it, so a tile is a single DMA rather than one transaction per row; the ring
write is split into the two linear runs a request's tail occupies, for the same reason.
"""

import torch
import triton
import triton.language as tl

STATE_RING_ROWS = 32

# Floats per tile. Keeps a tile near 32 KB of FP32 traffic at either width, which is
# where the vector unit stops being the limit on this operator.
_POOL_FLOAT_BUDGET = 4096
_CACHE_FLOAT_BUDGET = 8192


@triton.jit(do_not_specialize=["n_elems"])
def _zero_bf16_kernel(out_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    n_total = n_elems.to(tl.int64)
    per_core = tl.cdiv(n_total, num_progs)
    per_core = ((per_core + BLOCK - 1) // BLOCK) * BLOCK
    s0 = pid * per_core
    s1 = tl.minimum(s0 + per_core, n_total)
    zeros = tl.zeros((BLOCK,), dtype=tl.bfloat16)
    offs = tl.arange(0, BLOCK).to(tl.int64)
    for off in range(s0, s1, BLOCK):
        idx = off + offs
        if off + BLOCK <= s1:
            tl.store(out_ptr + idx, zeros)
        else:
            tl.store(out_ptr + idx, zeros, mask=idx < s1)


@triton.jit(
    do_not_specialize=[
        "slices_per_batch",
        "num_batches",
        "num_cache_blocks",
        "num_prev_rows",
    ]
)
def _pool_kernel(
    kv_ptr,
    scores_ptr,
    state_cache_ptr,
    metadata_ptr,
    out_ptr,
    prev_rows_ptr,
    prev_row_indices_ptr,
    slices_per_batch,
    num_batches,
    num_cache_blocks,
    num_prev_rows,
    HEAD_DIM: tl.constexpr,
    CACHE_SIZE: tl.constexpr,
    GROUPS_TILE: tl.constexpr,
    HAS_PREV_ROWS: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    slice_idx = tl.program_id(1).to(tl.int64)

    used = tl.load(metadata_ptr + num_batches + batch_idx).to(tl.int64)
    cache_row = tl.load(metadata_ptr + 4 * num_batches + batch_idx).to(tl.int64)
    if (used <= 0) | (cache_row <= 0) | (cache_row >= num_cache_blocks):
        return

    start = tl.load(metadata_ptr + batch_idx).to(tl.int64)
    base = tl.load(metadata_ptr + 3 * num_batches + batch_idx).to(tl.int64)
    residual = start & 1

    # An odd global start leaves one leading token whose partner sits before the
    # request: in the gathered rows, or in the ring slot it was written to last time.
    # One slice owns it, and it is a single pair, so it is pooled directly rather
    # than through the tiled loop.
    if (residual == 1) & (slice_idx == 0):
        d_offs = tl.arange(0, HEAD_DIM).to(tl.int64)
        use_ring = True
        prev_k = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        prev_s = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        if HAS_PREV_ROWS:
            prev_idx = tl.load(prev_row_indices_ptr + batch_idx).to(tl.int64)
            if (prev_idx >= 0) & (prev_idx < num_prev_rows):
                use_ring = False
                prev_base = prev_idx * (2 * HEAD_DIM)
                prev_k = tl.load(prev_rows_ptr + prev_base + d_offs)
                prev_s = tl.load(prev_rows_ptr + prev_base + HEAD_DIM + d_offs)
        if use_ring:
            slot = (start - 1) % CACHE_SIZE
            ring_base = (cache_row * CACHE_SIZE + slot) * (2 * HEAD_DIM)
            prev_k = tl.load(state_cache_ptr + ring_base + d_offs)
            prev_s = tl.load(state_cache_ptr + ring_base + HEAD_DIM + d_offs)

        row_offset = base * HEAD_DIM + d_offs
        cur_k = tl.load(kv_ptr + row_offset)
        cur_s = tl.load(scores_ptr + row_offset)
        score_max = tl.maximum(prev_s, cur_s)
        exp_prev = tl.exp(prev_s - score_max)
        exp_cur = tl.exp(cur_s - score_max)
        denom = exp_prev + exp_cur
        pooled = ((exp_prev / denom) * prev_k + (exp_cur / denom) * cur_k).to(tl.bfloat16)
        tl.store(out_ptr + row_offset, pooled)

    clean_pairs = (used - residual) // 2
    if clean_pairs <= 0:
        return
    total_tiles = tl.cdiv(clean_pairs, GROUPS_TILE)
    if slice_idx >= total_tiles:
        return

    # Hand each slice a contiguous run of tiles, spreading the remainder one tile at a
    # time so the programs stay balanced when tiles do not divide evenly.
    base_t = total_tiles // slices_per_batch
    rem_t = total_tiles % slices_per_batch
    t_start = slice_idx * base_t + tl.minimum(slice_idx, rem_t)
    t_count = base_t + tl.where(slice_idx < rem_t, 1, 0)
    p_start = t_start * GROUPS_TILE
    p_end = tl.minimum(p_start + t_count * GROUPS_TILE, clean_pairs)
    full_end = p_start + ((p_end - p_start) // GROUPS_TILE) * GROUPS_TILE

    d_offs_2d = tl.arange(0, HEAD_DIM).to(tl.int64)[None, :]
    g_local = tl.arange(0, GROUPS_TILE).to(tl.int64)
    flat_arange = tl.arange(0, 2 * GROUPS_TILE * HEAD_DIM).to(tl.int64)
    seg_base = base + residual

    # Full tiles: one flat load covers GROUPS_TILE pairs, so the scores and the KV of
    # a whole tile arrive as a single contiguous transfer each. Indexing the rows
    # instead would make Triton emit one transaction per row.
    for p in range(p_start, full_end, GROUPS_TILE):
        row_start = seg_base + p * 2
        flat_ptrs = row_start * HEAD_DIM + flat_arange
        s_blk = tl.load(scores_ptr + flat_ptrs).reshape((GROUPS_TILE, 2, HEAD_DIM))
        s_max = tl.max(s_blk, axis=1, keep_dims=True)
        weights = tl.exp(s_blk - s_max)
        weights = weights / tl.sum(weights, axis=1, keep_dims=True)
        k_blk = tl.load(kv_ptr + flat_ptrs).reshape((GROUPS_TILE, 2, HEAD_DIM))
        pooled = tl.sum(weights * k_blk, axis=1).to(tl.bfloat16)
        out_ptrs = (row_start + 1 + g_local * 2)[:, None] * HEAD_DIM + d_offs_2d
        tl.store(out_ptr + out_ptrs, pooled)

    # Remainder: the same arithmetic, masked, and only over the rows that exist.
    if full_end < p_end:
        rem = p_end - full_end
        row_start = seg_base + full_end * 2
        r_local = tl.arange(0, 2 * GROUPS_TILE).to(tl.int64)
        row_mask = (r_local < rem * 2)[:, None]
        row_ptrs = (row_start + r_local)[:, None] * HEAD_DIM + d_offs_2d
        s_blk = tl.load(scores_ptr + row_ptrs, mask=row_mask, other=0.0).reshape((GROUPS_TILE, 2, HEAD_DIM))
        s_max = tl.max(s_blk, axis=1, keep_dims=True)
        weights = tl.exp(s_blk - s_max)
        weights = weights / tl.sum(weights, axis=1, keep_dims=True)
        k_blk = tl.load(kv_ptr + row_ptrs, mask=row_mask, other=0.0).reshape((GROUPS_TILE, 2, HEAD_DIM))
        pooled = tl.sum(weights * k_blk, axis=1).to(tl.bfloat16)
        pair_mask = (g_local < rem)[:, None]
        out_ptrs = (row_start + 1 + g_local * 2)[:, None] * HEAD_DIM + d_offs_2d
        tl.store(out_ptr + out_ptrs, pooled, mask=pair_mask)


@triton.jit(
    do_not_specialize=[
        "num_batches",
        "num_cache_blocks",
    ]
)
def _cache_update_kernel(
    kv_ptr,
    scores_ptr,
    state_cache_ptr,
    metadata_ptr,
    num_batches,
    num_cache_blocks,
    HEAD_DIM: tl.constexpr,
    CACHE_SIZE: tl.constexpr,
    WRITE_CHUNK: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)

    used = tl.load(metadata_ptr + num_batches + batch_idx).to(tl.int64)
    cache_row = tl.load(metadata_ptr + 4 * num_batches + batch_idx).to(tl.int64)
    if (used <= 0) | (cache_row <= 0) | (cache_row >= num_cache_blocks):
        return

    tail = tl.minimum(used, CACHE_SIZE)
    chunk_start = chunk_idx * WRITE_CHUNK
    if chunk_start >= tail:
        return

    start = tl.load(metadata_ptr + batch_idx).to(tl.int64)
    base = tl.load(metadata_ptr + 3 * num_batches + batch_idx).to(tl.int64)
    tail_src_base = base + (used - tail)
    slot0 = (start + (used - tail)) % CACHE_SIZE
    seg1_len = tl.minimum(tail, CACHE_SIZE - slot0)

    d_offs = tl.arange(0, HEAD_DIM).to(tl.int64)[None, :]
    chunk_offs = tl.arange(0, WRITE_CHUNK).to(tl.int64)
    flat_arange = tl.arange(0, WRITE_CHUNK * HEAD_DIM).to(tl.int64)
    stride_2d = 2 * HEAD_DIM
    cache_row_base = cache_row * CACHE_SIZE
    chunk_end = tl.minimum(chunk_start + WRITE_CHUNK, tail)

    # A request's tail occupies consecutive ring slots until it wraps, so the write is
    # two linear runs, not one scattered pattern. Writing them separately is what turns
    # 512x128-narrow from a 512-byte-per-transaction store into a contiguous one.
    if chunk_start < seg1_len:
        seg1_end = tl.minimum(chunk_end, seg1_len)
        n1 = seg1_end - chunk_start
        dst1_rows = (cache_row_base + slot0 + chunk_start + chunk_offs)[:, None] * stride_2d + d_offs
        if n1 == WRITE_CHUNK:
            src1_flat = (tail_src_base + chunk_start) * HEAD_DIM + flat_arange
            kv1 = tl.load(kv_ptr + src1_flat).reshape((WRITE_CHUNK, HEAD_DIM))
            sc1 = tl.load(scores_ptr + src1_flat).reshape((WRITE_CHUNK, HEAD_DIM))
            tl.store(state_cache_ptr + dst1_rows, kv1)
            tl.store(state_cache_ptr + dst1_rows + HEAD_DIM, sc1)
        else:
            mask1 = (chunk_offs < n1)[:, None]
            src1_rows = (tail_src_base + chunk_start + chunk_offs)[:, None] * HEAD_DIM + d_offs
            kv1 = tl.load(kv_ptr + src1_rows, mask=mask1, other=0.0)
            sc1 = tl.load(scores_ptr + src1_rows, mask=mask1, other=0.0)
            tl.store(state_cache_ptr + dst1_rows, kv1, mask=mask1)
            tl.store(state_cache_ptr + dst1_rows + HEAD_DIM, sc1, mask=mask1)

    if chunk_end > seg1_len:
        seg2_start = tl.maximum(chunk_start, seg1_len)
        n2 = chunk_end - seg2_start
        mask2 = (chunk_offs < n2)[:, None]
        src2_rows = (tail_src_base + seg2_start + chunk_offs)[:, None] * HEAD_DIM + d_offs
        dst2_rows = (cache_row_base + (seg2_start - seg1_len) + chunk_offs)[:, None] * stride_2d + d_offs
        kv2 = tl.load(kv_ptr + src2_rows, mask=mask2, other=0.0)
        sc2 = tl.load(scores_ptr + src2_rows, mask=mask2, other=0.0)
        tl.store(state_cache_ptr + dst2_rows, kv2, mask=mask2)
        tl.store(state_cache_ptr + dst2_rows + HEAD_DIM, sc2, mask=mask2)


def _select_groups_tile(head_dim: int, max_query_len: int) -> int:
    cap = max(1, min(64, _POOL_FLOAT_BUDGET // max(head_dim, 1)))
    max_pairs = max(1, max_query_len // 2)
    for bound in (4, 8, 16, 32):
        if max_pairs <= bound and cap > bound:
            return bound
    return cap


def _select_slices_per_batch(requests: int, max_query_len: int, groups_tile: int, num_cores: int) -> int:
    if requests >= num_cores:
        return 1
    max_tiles = max(1, triton.cdiv(max(1, max_query_len // 2), groups_tile))
    # Aim for one or two full AIV waves so the programs stay balanced.
    target = num_cores if requests * max_tiles <= num_cores * 2 else num_cores * 2
    return min(max_tiles, max(1, triton.cdiv(target, max(requests, 1))))


def _select_write_chunk(head_dim: int, max_query_len: int, requests: int, num_cores: int) -> int:
    tail_bound = min(max_query_len, STATE_RING_ROWS)
    cap = max(1, min(STATE_RING_ROWS, _CACHE_FLOAT_BUDGET // max(head_dim, 1)))
    target_chunks = max(1, triton.cdiv(max(num_cores, 1), max(requests, 1)))
    ideal = triton.next_power_of_2(max(1, triton.cdiv(tail_bound, target_chunks)))
    return max(1, min(cap, triton.next_power_of_2(max(tail_bound, 1)), ideal))


def compressor_from_projected_fwd(
    kv, scores, state_cache, metadata, out, max_query_len, num_cores, prev_rows, prev_row_indices
):
    """Pool C2 into token-aligned BF16 rows; PCP updates the ring after gathering.

    metadata is contiguous device INT32 [5, requests]: start positions, used
    lengths, output bases (reserved), input bases, and actual global block IDs.
    Controls must be bounded by the input rows and request table; padded requests
    have used length and block ID zero. No tensor contents are read by the host.
    With prev_rows, chunk predecessors come from the gather or the old ring,
    and the caller writes the global request tails after all local reads.
    """
    if kv.dtype != torch.float32 or scores.dtype != torch.float32 or state_cache.dtype != torch.float32:
        raise ValueError("Aurora projections and ring state must be FP32")
    if kv.ndim != 2 or scores.shape != kv.shape:
        raise ValueError("Expected matching [tokens, width] projections")
    tokens, width = kv.shape
    if width < 1 or width & (width - 1):
        raise ValueError("Compressor width must be a positive power of two")
    if state_cache.ndim != 3 or state_cache.shape[1:] != (STATE_RING_ROWS, 2 * width):
        raise ValueError(f"Expected [blocks, {STATE_RING_ROWS}, 2*width] ring state")
    if out.dtype != torch.bfloat16 or out.shape != kv.shape:
        raise ValueError("Expected token-aligned BF16 pooled output")
    if metadata.dtype != torch.int32 or metadata.ndim != 2 or metadata.shape[0] != 5:
        raise ValueError("Expected INT32 [5, requests] device metadata")
    tensors = [kv, scores, state_cache, metadata, out]
    if (prev_rows is None) != (prev_row_indices is None):
        raise ValueError("Expected both gathered rows and predecessor indices, or neither")
    if prev_rows is not None:
        if prev_rows.dtype != torch.float32 or prev_rows.ndim != 2 or prev_rows.shape[1] != 2 * width:
            raise ValueError("Expected FP32 [gathered rows, 2*width] projections")
        if prev_row_indices.dtype != torch.int64 or prev_row_indices.shape != (metadata.shape[1],):
            raise ValueError("Expected one INT64 predecessor index per local chunk")
        tensors.extend((prev_rows, prev_row_indices))
    if not all(t.is_contiguous() for t in tensors):
        raise ValueError("Compressor requires contiguous projections, ring pages and controls")
    if not all(t.device == kv.device for t in tensors):
        raise ValueError("Compressor tensors must share one device")
    if num_cores <= 0 or not 0 <= max_query_len <= tokens:
        raise ValueError("Invalid compressor launch bounds")

    batches = metadata.shape[1]
    num_blocks = state_cache.shape[0]
    if tokens == 0 or batches == 0 or max_query_len == 0:
        out.zero_()
        return out
    if kv.device.type != "npu":
        raise ValueError("Projected Triton compressor requires an NPU")

    _zero_bf16_kernel[(num_cores,)](out, out.numel(), BLOCK=16384)

    groups_tile = _select_groups_tile(width, max_query_len)
    slices = _select_slices_per_batch(batches, max_query_len, groups_tile, num_cores)
    # Same-stream launch order is required: residual reads precede ring writes.
    _pool_kernel[(batches, slices)](
        kv,
        scores,
        state_cache,
        metadata,
        out,
        prev_rows,
        prev_row_indices,
        slices,
        batches,
        num_blocks,
        0 if prev_rows is None else prev_rows.shape[0],
        HEAD_DIM=width,
        CACHE_SIZE=STATE_RING_ROWS,
        GROUPS_TILE=groups_tile,
        HAS_PREV_ROWS=prev_rows is not None,
    )
    if prev_rows is not None:
        return out

    write_chunk = _select_write_chunk(width, max_query_len, batches, num_cores)
    write_chunks = triton.cdiv(min(max_query_len, STATE_RING_ROWS), write_chunk)
    _cache_update_kernel[(batches, write_chunks)](
        kv,
        scores,
        state_cache,
        metadata,
        batches,
        num_blocks,
        HEAD_DIM=width,
        CACHE_SIZE=STATE_RING_ROWS,
        WRITE_CHUNK=write_chunk,
    )
    return out
