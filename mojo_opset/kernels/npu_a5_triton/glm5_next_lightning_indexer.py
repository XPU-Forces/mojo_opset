"""Ascend A5 (950) Triton GLM-5 DSA sparse indexer read side.

Three kernels around a host-side ``torch.topk``: the score kernel fills the ``[T, max_pool_seq_len]``
fp32 score buffer, ``torch.topk`` selects ``index_topk // index_kpool`` pool slots, the mask kernel
writes them as int32 pool ids with sentinel-valued slots at -1, and the expand kernel turns the
selected pools into token indices plus the trailing partial-pool tail.

The score kernel gives one program whole tokens and strides by the program count so the grid never
exceeds the core count; a token visits only the page tiles holding a visible pool, and pools past
them get the sentinel from a store-only tail loop. Tile orientation follows the head count: with
32 or more heads pools lead and the head-weighted sum reduces along the contiguous axis; with
fewer heads the heads lead and the sum runs across the head rows. ``tl.dot`` stays unconditional:
a runtime predicate around it fails to compile on this platform (MLIRCompilationError), so
visibility is applied after the dot with ``tl.where``.
"""

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_triton_utils import libentry

_NEG_SENTINEL = torch.finfo(torch.float32).min
_SCORE_BLOCK_POOL = 128
_SCORE_TAIL_COLS = 2048
_EXPAND_BLOCK_COLS = 256
_MASK_BLOCK = 2048


@libentry()
@triton.jit
def _glm5_next_lightning_indexer_score_kernel(
    query_ptr,
    weights_ptr,
    pool_ptr,
    table_ptr,
    cum_ptr,
    seq_lens_ptr,
    pos_ptr,
    out_ptr,
    query_stride_t,
    query_stride_h,
    weights_stride_t,
    pool_stride_page,
    pool_stride_row,
    table_stride_r,
    out_stride_t,
    T,
    pages,
    table_cols,
    max_pool_seq_len,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    HEADS_POW2: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    TILE_PAGES: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    REQ_POW2: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    neg = -3.4028234663852886e38  # torch.finfo(torch.float32).min
    tail_cols = tl.arange(0, TAIL_BLOCK)
    negs = tl.full([TAIL_BLOCK], neg, tl.float32)

    for token in range(pid, T, num_programs):
        token64 = token.to(tl.int64)

        # Counting cum[1..R] <= token equals searchsorted(cum[1:], token, right=True); zero-length
        # requests own no token even though their duplicated prefix sums count on both sides.
        req_idx = tl.arange(0, REQ_POW2)
        req_mask = req_idx < R
        cum = tl.load(cum_ptr + req_idx + 1, mask=req_mask, other=0)
        req = tl.sum(((cum <= token) & req_mask).to(tl.int32), axis=0)
        req_safe = tl.minimum(req, R - 1)

        pos = tl.load(pos_ptr + token64).to(tl.int32)
        seq_len = tl.load(seq_lens_ptr + req_safe).to(tl.int32)
        # A negative position or seq_len would drive visible below zero and point the tail loop at
        # offsets before the row; a seq_len past the buffer cap would grow the tile loop with it.
        # Both clamp into [0, max_pool_seq_len].
        visible = tl.maximum(tl.minimum((pos + 1) // POOL_SIZE, seq_len), 0)
        visible = tl.minimum(visible, max_pool_seq_len)
        visible = tl.where(req < R, visible, 0)

        # A tile is TILE_PAGES whole cache pages, each read with one contiguous 2D load keyed by the page id.
        page_rows = tl.arange(0, PAGE_ROWS)
        real_row = page_rows < BLOCK

        head_idx = tl.arange(0, HEADS_POW2)
        dim_idx = tl.arange(0, BLOCK_D)
        head_mask = head_idx < H
        dim_mask = dim_idx < D
        q = tl.load(
            query_ptr + token64 * query_stride_t + head_idx[:, None].to(tl.int64) * query_stride_h + dim_idx[None, :],
            mask=head_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        w = tl.load(weights_ptr + token64 * weights_stride_t + head_idx, mask=head_mask, other=0.0).to(tl.float32)

        tiles = (visible + TILE_ROWS - 1) // TILE_ROWS
        for tile in range(tiles):
            first_page = tile * TILE_PAGES
            for page_i in range(TILE_PAGES):
                slot = first_page + page_i
                # A slot past the table width reads its last column (lower pools keep the true
                # slot) and the loaded page id clamps into [0, pages-1], so the row load stays
                # in-bounds; rows of a missing page are masked out at the store.
                slot_load = tl.minimum(slot, table_cols - 1)
                page = tl.load(table_ptr + req_safe.to(tl.int64) * table_stride_r + slot_load).to(tl.int64)
                page = tl.minimum(tl.maximum(page, 0), pages - 1)
                k = tl.load(
                    pool_ptr
                    + page * pool_stride_page
                    + page_rows[:, None].to(tl.int64) * pool_stride_row
                    + dim_idx[None, :].to(tl.int64),
                    mask=real_row[:, None] & dim_mask[None, :],
                    other=0.0,
                )

                # Unconditional dot: a runtime predicate around tl.dot does not compile on this
                # platform (MLIRCompilationError), so a partial last tile runs the dot and its
                # rows past the visible range are forced to the sentinel.
                if HEADS_POW2 >= 32:
                    scores = tl.dot(k, tl.trans(q))
                    scores = tl.maximum(scores, 0.0)
                    merged = tl.sum(scores * w[None, :], axis=1)
                else:
                    scores = tl.dot(q, tl.trans(k))
                    scores = tl.maximum(scores, 0.0)
                    merged = tl.sum(scores * w[:, None], axis=0)
                merged = tl.where(merged == merged, merged, neg)
                pools = slot * BLOCK + page_rows
                valid = real_row & (pools < visible)
                merged = tl.where(valid, merged, neg)
                tl.store(
                    out_ptr + token64 * out_stride_t + pools.to(tl.int64),
                    merged,
                    mask=real_row & (pools < max_pool_seq_len),
                )

        # Pools past the visited tiles must still carry the sentinel into topk.
        for tail in range(tiles * TILE_ROWS, max_pool_seq_len, TAIL_BLOCK):
            cols = tail + tail_cols
            tl.store(
                out_ptr + token64 * out_stride_t + cols.to(tl.int64),
                negs,
                mask=(cols >= 0) & (cols < max_pool_seq_len),
            )


@libentry()
@triton.jit
def _glm5_next_lightning_indexer_expand_kernel(
    ids_ptr,
    cum_ptr,
    pos_ptr,
    out_ptr,
    ids_stride_t,
    out_stride_t,
    T,
    R,
    index_topk,
    select_k,
    PACK_TAIL: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    width = index_topk + POOL_SIZE - 1
    tiles = tl.cdiv(width, BLOCK_COLS)
    total = T * tiles

    for tile in range(pid, total, num_programs):
        token = tile // tiles
        col_tile = tile - token * tiles
        token64 = token.to(tl.int64)
        cols = col_tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)

        slot = cols // POOL_SIZE
        in_pool = cols - slot * POOL_SIZE
        # Slots past select_k have no selected pool when max_pool_seq_len caps the
        # selection. Clamping the slot keeps the masked load inside pool_ids.
        in_history = (cols < index_topk) & (slot < select_k)
        pool_id = tl.load(ids_ptr + token64 * ids_stride_t + tl.minimum(slot, select_k - 1), mask=in_history, other=-1)
        history = tl.where(pool_id >= 0, pool_id * POOL_SIZE + in_pool, -1)

        # Tail columns overwrite the -1 the history path wrote: an overlapping column always
        # belongs to a pool slot beyond the visible range, so the previous value is -1.
        pos = tl.load(pos_ptr + token64).to(tl.int32)
        tail_start = (pos + 1) // POOL_SIZE * POOL_SIZE
        tail_count = pos + 1 - tail_start
        if PACK_TAIL:
            tail_column = tl.minimum(tail_start, index_topk)
        else:
            tail_column = tl.zeros_like(tail_start) + index_topk
        col_off = cols - tail_column
        is_tail = (col_off >= 0) & (col_off < POOL_SIZE - 1)
        tail_value = tl.where(col_off < tail_count, tail_start + col_off, -1)
        value = tl.where(is_tail, tail_value, history)

        # cum_query_lens[R] is the total valid tokens; padding tokens at or past it have no owning request.
        padding = token >= tl.load(cum_ptr + R)
        value = tl.where(padding, -1, value)
        tl.store(out_ptr + token64 * out_stride_t + cols.to(tl.int64), value.to(tl.int32), mask=cols < width)


@libentry()
@triton.jit
def _glm5_next_lightning_indexer_mask_kernel(
    ids_ptr,
    vals_ptr,
    out_ptr,
    numel,
    neg,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    # torch.topk returns int64 indices; a slot whose value is the sentinel holds no selected
    # pool, so this writes the masked ids as int32.
    for off in range(pid * BLOCK, numel, num_programs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        live = idx < numel
        val = tl.load(vals_ptr + idx, mask=live, other=neg)
        pool_id = tl.load(ids_ptr + idx, mask=live, other=-1).to(tl.int32)
        tl.store(out_ptr + idx, tl.where(val > neg, pool_id, -1), mask=live)


def _glm5_next_lightning_indexer_impl(
    query,
    weights,
    pool_cache,
    block_table,
    cum_query_lens,
    pool_seq_lens,
    positions,
    index_topk,
    index_kpool,
    max_pool_seq_len,
    pack_tail,
):
    tokens, heads, dim = query.shape
    requests = block_table.shape[0]
    block = pool_cache.shape[1]
    width = index_topk + index_kpool - 1
    out = torch.full((tokens, width), -1, dtype=torch.int32, device=query.device)
    if tokens == 0 or requests == 0:
        return out.unsqueeze(1)

    # The entry requires positive ints with index_topk % index_kpool == 0, so select_k >= 1 here.
    select_k = min(index_topk // index_kpool, max_pool_seq_len)
    scores = torch.empty((tokens, max_pool_seq_len), dtype=torch.float32, device=query.device)
    # A score tile is whole cache pages, _SCORE_BLOCK_POOL pools rounded up to a page multiple; the
    # tile height keeps tl.dot's pool axis at 16 or more for small cache blocks in either orientation.
    page_rows = max(16, triton.next_power_of_2(block))
    tile_pages = triton.cdiv(_SCORE_BLOCK_POOL, block)
    num_cores = get_num_cores("cube")
    _glm5_next_lightning_indexer_score_kernel[(min(tokens, num_cores),)](
        query,
        weights,
        pool_cache,
        block_table,
        cum_query_lens,
        pool_seq_lens,
        positions,
        scores,
        query.stride(0),
        query.stride(1),
        weights.stride(0),
        pool_cache.stride(0),
        pool_cache.stride(1),
        block_table.stride(0),
        scores.stride(0),
        tokens,
        pool_cache.shape[0],
        block_table.shape[1],
        max_pool_seq_len,
        H=heads,
        D=dim,
        R=requests,
        BLOCK=block,
        POOL_SIZE=index_kpool,
        # At least 16 so the head axis meets tl.dot's minimum extent in either orientation; H < 16
        # pads with zero query rows whose zero weights drop out of the head-weighted sum.
        HEADS_POW2=max(16, triton.next_power_of_2(heads)),
        # Same floor on tl.dot's reduction dim K: D < 16 pads the key tile with zeros.
        BLOCK_D=max(16, triton.next_power_of_2(dim)),
        PAGE_ROWS=page_rows,
        TILE_PAGES=tile_pages,
        TILE_ROWS=tile_pages * block,
        TAIL_BLOCK=_SCORE_TAIL_COLS,
        REQ_POW2=triton.next_power_of_2(requests + 1),
    )
    topk_scores, pool_ids = torch.topk(scores, select_k, dim=1)
    pool_ids32 = torch.empty((tokens, select_k), dtype=torch.int32, device=query.device)
    numel = tokens * select_k
    num_cores = get_num_cores("vector")
    _glm5_next_lightning_indexer_mask_kernel[(min(triton.cdiv(numel, _MASK_BLOCK), num_cores),)](
        pool_ids,
        topk_scores,
        pool_ids32,
        numel,
        _NEG_SENTINEL,
        BLOCK=_MASK_BLOCK,
    )

    num_cores = get_num_cores("vector")
    tiles = triton.cdiv(width, _EXPAND_BLOCK_COLS)
    _glm5_next_lightning_indexer_expand_kernel[(min(tokens * tiles, num_cores),)](
        pool_ids32,
        cum_query_lens,
        positions,
        out,
        pool_ids32.stride(0),
        out.stride(0),
        tokens,
        requests,
        index_topk,
        select_k,
        PACK_TAIL=pack_tail,
        POOL_SIZE=index_kpool,
        BLOCK_COLS=_EXPAND_BLOCK_COLS,
    )
    return out.unsqueeze(1)


@torch.library.custom_op("mojo_npu_triton_a5::glm5_next_lightning_indexer_fwd", mutates_args=())
def glm5_next_lightning_indexer_fwd(
    query: torch.Tensor,
    weights: torch.Tensor,
    pool_cache: torch.Tensor,
    block_table: torch.Tensor,
    cum_query_lens: torch.Tensor,
    pool_seq_lens: torch.Tensor,
    positions: torch.Tensor,
    index_topk: int,
    index_kpool: int,
    max_pool_seq_len: int,
    pack_tail: bool,
) -> torch.Tensor:
    return _glm5_next_lightning_indexer_impl(
        query,
        weights,
        pool_cache,
        block_table,
        cum_query_lens,
        pool_seq_lens,
        positions,
        index_topk,
        index_kpool,
        max_pool_seq_len,
        pack_tail,
    )


@glm5_next_lightning_indexer_fwd.register_fake
def _glm5_next_lightning_indexer_fake(
    query, weights, pool_cache, block_table, cum_query_lens, pool_seq_lens, positions,
    index_topk, index_kpool, max_pool_seq_len, pack_tail,
):
    return query.new_empty((query.shape[0], 1, index_topk + index_kpool - 1), dtype=torch.int32)
