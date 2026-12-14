"""Ascend A5 (950) Triton kernels for token-aligned C2 pooling and ring upkeep."""

from typing import Optional

import torch
import triton
import triton.language as tl

from triton.compiler import CompiledKernel
from triton.runtime.driver import driver

_CACHE_SIZE = 32
_ZERO_BLOCK = 16384
_POOL_FLOAT_BUDGET = 4096
_CACHE_FLOAT_BUDGET = 8192

_KERNEL_CACHE: dict = {}


@triton.jit(do_not_specialize=["n_elems"])
def _zero_bf16_kernel(out_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    per_core = tl.cdiv(n_elems, num_progs)
    per_core = ((per_core + BLOCK - 1) // BLOCK) * BLOCK
    s0 = pid * per_core
    s1 = tl.minimum(s0 + per_core, n_elems)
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

    # Odd global start reads the immediately preceding position before clean pairs.
    if (residual == 1) & (slice_idx == 0):
        d_offs = tl.arange(0, HEAD_DIM).to(tl.int64)
        used_ring = True
        prev_k = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        prev_s = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        if HAS_PREV_ROWS:
            prev_idx = tl.load(prev_row_indices_ptr + batch_idx).to(tl.int64)
            if prev_idx >= 0:
                used_ring = False
                prev_base = prev_idx * (2 * HEAD_DIM)
                prev_k = tl.load(prev_rows_ptr + prev_base + d_offs)
                prev_s = tl.load(prev_rows_ptr + prev_base + HEAD_DIM + d_offs)
        if used_ring:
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
    CHUNKS_PER_PROG: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    group_idx = tl.program_id(1).to(tl.int64)

    used = tl.load(metadata_ptr + num_batches + batch_idx).to(tl.int64)
    cache_row = tl.load(metadata_ptr + 4 * num_batches + batch_idx).to(tl.int64)
    if (used <= 0) | (cache_row <= 0) | (cache_row >= num_cache_blocks):
        return

    tail = tl.minimum(used, CACHE_SIZE)
    base_c = group_idx * (CHUNKS_PER_PROG * WRITE_CHUNK)
    if base_c >= tail:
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

    for iter_idx in range(CHUNKS_PER_PROG):
        chunk_start = base_c + iter_idx * WRITE_CHUNK
        if chunk_start < tail:
            chunk_end = tl.minimum(chunk_start + WRITE_CHUNK, tail)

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
    if max_pairs <= 4 and cap > 4:
        return 4
    if max_pairs <= 8 and cap > 8:
        return 8
    if max_pairs <= 16 and cap > 16:
        return 16
    if max_pairs <= 32 and cap > 32:
        return 32
    return cap


def _select_slices_per_batch(requests: int, max_query_len: int, groups_tile: int, num_cores: int) -> int:
    if requests >= num_cores:
        return 1
    max_tiles = max(1, triton.cdiv(max(1, max_query_len // 2), groups_tile))
    target = num_cores if requests * max_tiles <= num_cores * 2 else num_cores * 2
    return min(max_tiles, max(1, triton.cdiv(target, max(requests, 1))))


def _select_cache_schedule(head_dim: int, max_query_len: int, requests: int, num_cores: int) -> tuple[int, int, int]:
    tail_bound = max(1, min(max_query_len, _CACHE_SIZE))
    cap = max(1, min(32, _CACHE_FLOAT_BUDGET // max(head_dim, 1)))
    write_chunk = min(cap, triton.next_power_of_2(tail_bound))
    total_chunks = max(1, triton.cdiv(tail_bound, write_chunk))
    cores = max(num_cores, 1)
    if requests <= cores:
        max_groups = max(1, cores // max(requests, 1))
        if total_chunks > max_groups:
            chunks_per_prog = triton.cdiv(total_chunks, max_groups)
            groups_per_batch = triton.cdiv(total_chunks, chunks_per_prog)
            return write_chunk, chunks_per_prog, groups_per_batch
    return write_chunk, 1, total_chunks


def _align_sig(*tensors: torch.Tensor) -> int:
    mask = 0
    for idx, t in enumerate(tensors):
        if t.data_ptr() % 16 == 0:
            mask |= 1 << idx
    return mask


_PASSES_CONSTEXPR_ARGS = not hasattr(CompiledKernel, "launch_enter_hook")


def _launch_hooks():
    enter_hook = getattr(CompiledKernel, "launch_enter_hook", None)
    exit_hook = getattr(CompiledKernel, "launch_exit_hook", None)
    if enter_hook is None and exit_hook is None:
        runtime_knobs = getattr(getattr(triton, "knobs", None), "runtime", None)
        if runtime_knobs is not None:
            enter_hook = getattr(runtime_knobs, "launch_enter_hook", None)
            exit_hook = getattr(runtime_knobs, "launch_exit_hook", None)
    return enter_hook, exit_hook


def _get_compiled(cache_key, jit_fn, warmup_args, constexprs, grid):
    compiled = _KERNEL_CACHE.get(cache_key)
    if compiled is not None:
        return compiled
    compiled = jit_fn.warmup(*warmup_args, **constexprs, grid=grid)
    compiled._init_handles()
    if hasattr(compiled, "run") and hasattr(compiled.run, "launch"):
        _KERNEL_CACHE[cache_key] = compiled
        return compiled
    return None


def _launch_compiled(compiled, gx, gy, stream, enter_hook, exit_hook, runtime_args, constexpr_vals):
    if _PASSES_CONSTEXPR_ARGS:
        compiled.run(
            gx,
            gy,
            1,
            stream,
            compiled.function,
            compiled.packed_metadata,
            None,
            enter_hook,
            exit_hook,
            *runtime_args,
            *constexpr_vals,
        )
    else:
        compiled.run.launch(
            gx,
            gy,
            1,
            stream,
            compiled.function,
            compiled.packed_metadata,
            None,
            enter_hook,
            exit_hook,
            *runtime_args,
        )


@torch.library.custom_op(
    "mojo_npu_triton_a5::compressor_from_projected",
    mutates_args=("state_cache", "out"),
)
def _compressor_from_projected_op(
    kv: torch.Tensor,
    scores: torch.Tensor,
    state_cache: torch.Tensor,
    metadata: torch.Tensor,
    out: torch.Tensor,
    max_query_len: int,
    num_cores: int,
    prev_rows: Optional[torch.Tensor],
    prev_row_indices: Optional[torch.Tensor],
) -> None:
    tokens, head_dim = kv.shape
    num_batches = metadata.shape[1]
    if tokens == 0 or num_batches == 0 or max_query_len == 0:
        out.zero_()
        return

    dev_idx = out.device.index if out.device.index is not None else torch.npu.current_device()
    num_cache_blocks = state_cache.shape[0]
    groups_tile = _select_groups_tile(head_dim, max_query_len)
    slices_per_batch = _select_slices_per_batch(num_batches, max_query_len, groups_tile, max(num_cores, 1))

    has_prev_rows = prev_rows is not None
    prev_rows_arg = prev_rows if has_prev_rows else kv
    prev_indices_arg = prev_row_indices if has_prev_rows else metadata

    n_out_elems = tokens * head_dim
    zero_grid_x = min(max(num_cores, 1), triton.cdiv(n_out_elems, _ZERO_BLOCK))

    ck_zero = _get_compiled(
        ("zero", dev_idx, _ZERO_BLOCK, _align_sig(out)),
        _zero_bf16_kernel,
        (out, 3),
        {"BLOCK": _ZERO_BLOCK},
        (1,),
    )
    ck_pool = _get_compiled(
        (
            "pool",
            dev_idx,
            head_dim,
            groups_tile,
            has_prev_rows,
            _align_sig(kv, scores, state_cache, metadata, out, prev_rows_arg, prev_indices_arg),
        ),
        _pool_kernel,
        (kv, scores, state_cache, metadata, out, prev_rows_arg, prev_indices_arg, 3, 5, 7),
        {
            "HEAD_DIM": head_dim,
            "CACHE_SIZE": _CACHE_SIZE,
            "GROUPS_TILE": groups_tile,
            "HAS_PREV_ROWS": has_prev_rows,
        },
        (1, 1),
    )

    ck_cache = None
    chunks_per_batch = 1
    write_chunk = 1
    chunks_per_prog = 1
    if not has_prev_rows:
        write_chunk, chunks_per_prog, chunks_per_batch = _select_cache_schedule(
            head_dim, max_query_len, num_batches, num_cores
        )
        ck_cache = _get_compiled(
            ("cache", dev_idx, head_dim, write_chunk, chunks_per_prog, _align_sig(kv, scores, state_cache, metadata)),
            _cache_update_kernel,
            (kv, scores, state_cache, metadata, 5, 7),
            {
                "HEAD_DIM": head_dim,
                "CACHE_SIZE": _CACHE_SIZE,
                "WRITE_CHUNK": write_chunk,
                "CHUNKS_PER_PROG": chunks_per_prog,
            },
            (1, 1),
        )

    stream = driver.active.get_current_stream(dev_idx)
    enter_hook, exit_hook = _launch_hooks()

    if ck_zero is not None:
        _launch_compiled(ck_zero, zero_grid_x, 1, stream, enter_hook, exit_hook, (out, n_out_elems), (_ZERO_BLOCK,))
    else:
        _zero_bf16_kernel[(zero_grid_x,)](out, n_out_elems, BLOCK=_ZERO_BLOCK)

    if ck_pool is not None:
        _launch_compiled(
            ck_pool,
            num_batches,
            slices_per_batch,
            stream,
            enter_hook,
            exit_hook,
            (
                kv,
                scores,
                state_cache,
                metadata,
                out,
                prev_rows_arg,
                prev_indices_arg,
                slices_per_batch,
                num_batches,
                num_cache_blocks,
            ),
            (head_dim, _CACHE_SIZE, groups_tile, has_prev_rows),
        )
    else:
        _pool_kernel[(num_batches, slices_per_batch)](
            kv,
            scores,
            state_cache,
            metadata,
            out,
            prev_rows_arg,
            prev_indices_arg,
            slices_per_batch,
            num_batches,
            num_cache_blocks,
            HEAD_DIM=head_dim,
            CACHE_SIZE=_CACHE_SIZE,
            GROUPS_TILE=groups_tile,
            HAS_PREV_ROWS=has_prev_rows,
        )

    if not has_prev_rows:
        if ck_cache is not None:
            _launch_compiled(
                ck_cache,
                num_batches,
                chunks_per_batch,
                stream,
                enter_hook,
                exit_hook,
                (kv, scores, state_cache, metadata, num_batches, num_cache_blocks),
                (head_dim, _CACHE_SIZE, write_chunk, chunks_per_prog),
            )
        else:
            _cache_update_kernel[(num_batches, chunks_per_batch)](
                kv,
                scores,
                state_cache,
                metadata,
                num_batches,
                num_cache_blocks,
                HEAD_DIM=head_dim,
                CACHE_SIZE=_CACHE_SIZE,
                WRITE_CHUNK=write_chunk,
                CHUNKS_PER_PROG=chunks_per_prog,
            )


@_compressor_from_projected_op.register_fake
def _compressor_from_projected_fake(
    kv: torch.Tensor,
    scores: torch.Tensor,
    state_cache: torch.Tensor,
    metadata: torch.Tensor,
    out: torch.Tensor,
    max_query_len: int,
    num_cores: int,
    prev_rows: Optional[torch.Tensor],
    prev_row_indices: Optional[torch.Tensor],
) -> None:
    return None


def compressor_from_projected_fwd(
    kv: torch.Tensor,
    scores: torch.Tensor,
    state_cache: torch.Tensor,
    metadata: torch.Tensor,
    out: torch.Tensor,
    max_query_len: int,
    num_cores: int,
    prev_rows: Optional[torch.Tensor],
    prev_row_indices: Optional[torch.Tensor],
) -> torch.Tensor:
    _compressor_from_projected_op(
        kv,
        scores,
        state_cache,
        metadata,
        out,
        int(max_query_len),
        int(num_cores),
        prev_rows,
        prev_row_indices,
    )
    return out
