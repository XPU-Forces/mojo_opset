"""Ascend A5 (950) Triton kernels for token-aligned C2 pooling and ring upkeep."""

import math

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


@triton.jit
def _softmax_pair_pool(s0, s1, k0, k1):
    score_max = tl.maximum(s0, s1)
    exp0 = tl.exp(s0 - score_max)
    exp1 = tl.exp(s1 - score_max)
    denom = exp0 + exp1
    return ((exp0 / denom) * k0 + (exp1 / denom) * k1).to(tl.bfloat16)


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

    d_offs = tl.arange(0, HEAD_DIM)
    g_offs = tl.arange(0, GROUPS_TILE)
    pair_stride = 2 * HEAD_DIM
    rel_p0 = g_offs[:, None] * pair_stride + d_offs[None, :]

    # Odd global start reads the immediately preceding token before clean pairs.
    if (residual == 1) & (slice_idx == 0):
        used_ring = True
        prev_k = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        prev_s = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        if HAS_PREV_ROWS:
            prev_idx = tl.load(prev_row_indices_ptr + batch_idx).to(tl.int64)
            if (prev_idx >= 0) & (prev_idx < num_prev_rows):
                used_ring = False
                prev_base = prev_idx * pair_stride
                prev_k = tl.load(prev_rows_ptr + prev_base + d_offs)
                prev_s = tl.load(prev_rows_ptr + prev_base + HEAD_DIM + d_offs)
        if used_ring:
            slot = (start - 1) % CACHE_SIZE
            ring_base = (cache_row * CACHE_SIZE + slot) * pair_stride
            prev_k = tl.load(state_cache_ptr + ring_base + d_offs)
            prev_s = tl.load(state_cache_ptr + ring_base + HEAD_DIM + d_offs)

        row_offset = base * HEAD_DIM + d_offs
        cur_k = tl.load(kv_ptr + row_offset)
        cur_s = tl.load(scores_ptr + row_offset)
        pooled = _softmax_pair_pool(prev_s, cur_s, prev_k, cur_k)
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
    seg_base = base + residual

    for p in range(p_start, full_end, GROUPS_TILE):
        base_elem = (seg_base + p * 2) * HEAD_DIM
        s0_ptr = scores_ptr + base_elem
        k0_ptr = kv_ptr + base_elem
        o_ptr = out_ptr + base_elem + HEAD_DIM
        s0 = tl.load(s0_ptr + rel_p0)
        s1 = tl.load(s0_ptr + HEAD_DIM + rel_p0)
        k0 = tl.load(k0_ptr + rel_p0)
        k1 = tl.load(k0_ptr + HEAD_DIM + rel_p0)
        tl.store(o_ptr + rel_p0, _softmax_pair_pool(s0, s1, k0, k1))

    if full_end < p_end:
        rem = p_end - full_end
        base_elem = (seg_base + full_end * 2) * HEAD_DIM
        pmask = (g_offs < rem)[:, None]
        s0_ptr = scores_ptr + base_elem
        k0_ptr = kv_ptr + base_elem
        o_ptr = out_ptr + base_elem + HEAD_DIM
        s0 = tl.load(s0_ptr + rel_p0, mask=pmask, other=0.0)
        s1 = tl.load(s0_ptr + HEAD_DIM + rel_p0, mask=pmask, other=0.0)
        k0 = tl.load(k0_ptr + rel_p0, mask=pmask, other=0.0)
        k1 = tl.load(k0_ptr + HEAD_DIM + rel_p0, mask=pmask, other=0.0)
        tl.store(o_ptr + rel_p0, _softmax_pair_pool(s0, s1, k0, k1), mask=pmask)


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
    chunk_end = tl.minimum(chunk_start + WRITE_CHUNK, tail)
    n_chunk = chunk_end - chunk_start
    seg1_len = tl.minimum(tail, CACHE_SIZE - slot0)
    stride_2d = 2 * HEAD_DIM
    cache_row_base = cache_row * CACHE_SIZE

    d_offs = tl.arange(0, HEAD_DIM)[None, :]
    chunk_offs = tl.arange(0, WRITE_CHUNK)
    rel_src = chunk_offs[:, None] * HEAD_DIM + d_offs
    rel_dst = chunk_offs[:, None] * stride_2d + d_offs

    if ((chunk_end <= seg1_len) | (chunk_start >= seg1_len)) & (n_chunk == WRITE_CHUNK):
        dst_slot0 = (slot0 + chunk_start) % CACHE_SIZE
        s_base = (tail_src_base + chunk_start) * HEAD_DIM
        d_base = (cache_row_base + dst_slot0) * stride_2d
        kv_blk = tl.load(kv_ptr + s_base + rel_src)
        sc_blk = tl.load(scores_ptr + s_base + rel_src)
        tl.store(state_cache_ptr + d_base + rel_dst, kv_blk)
        tl.store(state_cache_ptr + d_base + HEAD_DIM + rel_dst, sc_blk)
    else:
        if chunk_start < seg1_len:
            seg1_end = tl.minimum(chunk_end, seg1_len)
            n1 = seg1_end - chunk_start
            mask1 = (chunk_offs < n1)[:, None]
            s1_base = (tail_src_base + chunk_start) * HEAD_DIM
            d1_base = (cache_row_base + slot0 + chunk_start) * stride_2d
            kv1 = tl.load(kv_ptr + s1_base + rel_src, mask=mask1, other=0.0)
            sc1 = tl.load(scores_ptr + s1_base + rel_src, mask=mask1, other=0.0)
            tl.store(state_cache_ptr + d1_base + rel_dst, kv1, mask=mask1)
            tl.store(state_cache_ptr + d1_base + HEAD_DIM + rel_dst, sc1, mask=mask1)
        if chunk_end > seg1_len:
            seg2_start = tl.maximum(chunk_start, seg1_len)
            n2 = chunk_end - seg2_start
            mask2 = (chunk_offs < n2)[:, None]
            s2_base = (tail_src_base + seg2_start) * HEAD_DIM
            d2_base = (cache_row_base + (seg2_start - seg1_len)) * stride_2d
            kv2 = tl.load(kv_ptr + s2_base + rel_src, mask=mask2, other=0.0)
            sc2 = tl.load(scores_ptr + s2_base + rel_src, mask=mask2, other=0.0)
            tl.store(state_cache_ptr + d2_base + rel_dst, kv2, mask=mask2)
            tl.store(state_cache_ptr + d2_base + HEAD_DIM + rel_dst, sc2, mask=mask2)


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
    max_pairs = max(1, max_query_len // 2)
    total_tiles = max(1, triton.cdiv(max_pairs, groups_tile))
    cores = max(num_cores, 1)
    if total_tiles <= 1 or requests <= 0:
        return 1
    if requests < cores:
        wave_mult = cores // math.gcd(requests, cores)
        if requests * total_tiles <= cores:
            return total_tiles
        if wave_mult <= max(1, total_tiles // 2):
            return min(total_tiles, max(1, wave_mult))
        return min(total_tiles, max(1, triton.cdiv(cores, requests)))
    if total_tiles >= 8 and requests < cores * 6:
        return min(2, total_tiles // 4)
    if (requests % cores) != 0 and total_tiles >= 4 and requests < cores * 2:
        return min(total_tiles, 4)
    return 1


def _select_cache_schedule(head_dim: int, max_query_len: int) -> tuple[int, int]:
    tail_bound = max(1, min(max_query_len, _CACHE_SIZE))
    cap = max(1, min(32, _CACHE_FLOAT_BUDGET // max(head_dim, 1)))
    write_chunk = min(cap, triton.next_power_of_2(tail_bound))
    chunks_per_batch = max(1, triton.cdiv(tail_bound, write_chunk))
    return write_chunk, chunks_per_batch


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
    cores = max(num_cores, 1)
    groups_tile = _select_groups_tile(head_dim, max_query_len)
    slices_per_batch = _select_slices_per_batch(num_batches, max_query_len, groups_tile, cores)

    has_prev_rows = prev_rows is not None
    prev_rows_arg = prev_rows if has_prev_rows else kv
    prev_indices_arg = prev_row_indices if has_prev_rows else metadata
    num_prev_rows = prev_rows.shape[0] if has_prev_rows else 0

    n_out_elems = tokens * head_dim
    zero_grid_x = min(cores, triton.cdiv(n_out_elems, _ZERO_BLOCK))

    ck_zero = _get_compiled(
        ("zero", dev_idx, _ZERO_BLOCK, _align_sig(out)),
        _zero_bf16_kernel,
        (out, 1 << 31),
        {"BLOCK": _ZERO_BLOCK},
        (1,),
    )
    ck_pool = _get_compiled(
        (
            "pool_v3",
            dev_idx,
            head_dim,
            groups_tile,
            has_prev_rows,
            _align_sig(kv, scores, state_cache, metadata, out, prev_rows_arg, prev_indices_arg),
        ),
        _pool_kernel,
        (kv, scores, state_cache, metadata, out, prev_rows_arg, prev_indices_arg, 3, 5, 7, 1),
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
    if not has_prev_rows:
        write_chunk, chunks_per_batch = _select_cache_schedule(head_dim, max_query_len)
        ck_cache = _get_compiled(
            ("cache_v3", dev_idx, head_dim, write_chunk, _align_sig(kv, scores, state_cache, metadata)),
            _cache_update_kernel,
            (kv, scores, state_cache, metadata, 5, 7),
            {
                "HEAD_DIM": head_dim,
                "CACHE_SIZE": _CACHE_SIZE,
                "WRITE_CHUNK": write_chunk,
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
                num_prev_rows,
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
            num_prev_rows,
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
                (head_dim, _CACHE_SIZE, write_chunk),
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
