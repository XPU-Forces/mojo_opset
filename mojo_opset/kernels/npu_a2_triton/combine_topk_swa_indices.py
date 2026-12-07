"""Top-k / sliding-window index concatenation for DeepSeek V4.1 sparse prefill (A2).

The shape rule, the constants and the mapping and row-block kernels are those
of the A5 provider; the tile kernel is this arch's own: one program stores
``R`` contiguous rows (row width <= ``_TILE_MAX_WIDTH``, a power of two, at
most ``_TILE_MAX_REQUESTS`` padded requests) and resolves each row's request
by search and walk, because this arch lowers the request-axis reduction of the
A5 compare tile to loops. An owned output is written whole (row tail ``-1``)
by the tile kernel at any batch size and by the per-row kernels up to
``_WHOLE_ROW_MAX_ROWS`` rows; a caller-provided workspace keeps its row tail.
"""

import torch
import triton
import triton.language as tl

_COMBINE_TOPK_SWA_NUM_WORKERS = 256
_TINY_ROWS = 8
_RPP = 8
_RPP_WIDE = 4
_RPP_WIDE_MIN_ROW_WIDTH = 2048
_WHOLE_ROW_MAX_ROWS = 256
_TILE_MAX_WIDTH = 256
# A taller tile overflows the UB beyond twice this size.
_TILE_MAX_ELEMS = 4096
_TILE_MIN_PROGRAMS = 28
_TILE_MAX_REQUESTS = 1024
_INT32_MAX = 2**31 - 1


@triton.jit
def _combine_row_request(query_start_loc_ptr, base, row, num_reqs, SEARCH_STEPS: tl.constexpr):
    """The row's request: the last r with query_start_loc[r] - base <= row; zero-length requests are skipped."""
    lo = tl.zeros((), dtype=tl.int32)
    hi = tl.full((), 1, dtype=tl.int32) * num_reqs
    for _ in tl.static_range(SEARCH_STEPS):
        mid = (lo + hi + 1) // 2
        start = tl.load(query_start_loc_ptr + mid) - base
        go_right = start <= row
        lo = tl.where(go_right, mid, lo)
        hi = tl.where((lo < hi) & ~go_right, mid - 1, hi)
    return tl.minimum(lo, num_reqs - 1)


@triton.jit
def _combine_emit_row(
    row,
    batch_idx,
    pos,
    gather_start,
    combined_indices_ptr,
    combined_indices_stride,
    combined_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    M,
    N,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    PADDED_TOP_K: tl.constexpr,
    PADDED_WINDOW: tl.constexpr,
    WHOLE_ROW: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    ROW_HEAD: tl.constexpr,
    ROW_TAIL: tl.constexpr,
):
    """Write one output row and its length.

    ``WHOLE_ROW`` stores the whole row, the tail as ``-1``; otherwise only the valid entries.
    """
    if COMPRESS_RATIO > 0:
        # Warmup batches can put pos below zero; keep the length >= 0.
        topk_len = tl.maximum(tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K), 0)
    else:
        # COMPRESS_RATIO == 0 selects an SWA-only layer; integer division by constexpr 0 is UB, so skip it.
        topk_len = 0
    # gather_len already excludes context below the replay start, so the window cannot start before gather_start.
    swa_start = tl.maximum(tl.maximum(pos - (WINDOW_SIZE - 1), 0), gather_start)
    swa_len = tl.maximum(pos - swa_start + 1, 0)

    # Row offsets are int64: row * stride can exceed 2^31.
    row64 = row.to(tl.int64)
    out_row = combined_indices_ptr + row64 * combined_indices_stride
    topk_row = topk_indices_ptr + row64 * topk_indices_stride
    if WHOLE_ROW:
        head = tl.arange(0, ROW_HEAD)
        topk_indices = tl.load(topk_row + head, mask=head < topk_len)
        # A failed (-1) or out-of-pool candidate stores -1, never an index into another request's rows.
        valid = (topk_indices >= 0) & (topk_indices < N)
        window = M * batch_idx + N + swa_start + (head - topk_len) - gather_start
        values = tl.where(
            head < topk_len,
            tl.where(valid, topk_indices + M * batch_idx, -1),
            tl.where(head < topk_len + swa_len, window, -1),
        )
        if ROW_WIDTH <= ROW_HEAD:
            tl.store(out_row + head, values, mask=head < ROW_WIDTH)
        else:
            tl.store(out_row + head, values)
            tail_cols = ROW_HEAD + tl.arange(0, ROW_TAIL)
            tl.store(
                out_row + tail_cols,
                tl.where(
                    tail_cols < topk_len + swa_len,
                    M * batch_idx + N + swa_start + (tail_cols - topk_len) - gather_start,
                    -1,
                ),
                mask=tail_cols < ROW_WIDTH,
            )
    else:
        offset = tl.arange(0, PADDED_TOP_K)
        mask = offset < topk_len
        topk_indices = tl.load(topk_row + offset, mask=mask)
        valid = (topk_indices >= 0) & (topk_indices < N)
        tl.store(
            out_row + offset,
            tl.where(valid, topk_indices + M * batch_idx, -1),
            mask=mask,
        )
        swa_offset = tl.arange(0, PADDED_WINDOW)
        tl.store(
            out_row + topk_len + swa_offset,
            M * batch_idx + N + swa_start + swa_offset - gather_start,
            mask=swa_offset < swa_len,
        )
    tl.store(combined_lens_ptr + row, topk_len + swa_len)


@triton.jit(do_not_specialize=["combined_indices_stride", "topk_indices_stride", "M", "N"])
def _combine_topk_swa_indices_kernel(
    combined_indices_ptr,
    combined_indices_stride,
    combined_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    query_start_loc_ptr,
    seq_lens_ptr,
    gather_lens_ptr,
    M,
    N,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    PADDED_TOP_K: tl.constexpr,
    PADDED_WINDOW: tl.constexpr,
    WHOLE_ROW: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    ROW_HEAD: tl.constexpr,
    ROW_TAIL: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    worker_id = tl.program_id(1)
    num_workers = tl.num_programs(1)

    # query_start_loc holds absolute offsets; entry 0 is subtracted for chunk-local rows.
    base = tl.load(query_start_loc_ptr)
    query_start = tl.load(query_start_loc_ptr + batch_idx) - base
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1) - base
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + batch_idx)
    gather_len = tl.load(gather_lens_ptr + batch_idx)
    start_pos = seq_len - query_len
    # The SWA window of the gathered buffer starts at seq_len - gather_len, not 0.
    gather_start = seq_len - gather_len

    for token_idx in range(query_start + worker_id, query_end, num_workers):
        token_idx_in_query = token_idx - query_start
        pos = start_pos + token_idx_in_query
        _combine_emit_row(
            token_idx,
            batch_idx,
            pos,
            gather_start,
            combined_indices_ptr,
            combined_indices_stride,
            combined_lens_ptr,
            topk_indices_ptr,
            topk_indices_stride,
            M,
            N,
            TOP_K,
            COMPRESS_RATIO,
            WINDOW_SIZE,
            PADDED_TOP_K,
            PADDED_WINDOW,
            WHOLE_ROW,
            ROW_WIDTH,
            ROW_HEAD,
            ROW_TAIL,
        )


@triton.jit(do_not_specialize=["combined_indices_stride", "topk_indices_stride", "M", "N"])
def _combine_topk_swa_indices_rows(
    combined_indices_ptr,
    combined_indices_stride,
    combined_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    query_start_loc_ptr,
    seq_lens_ptr,
    gather_lens_ptr,
    num_tokens,
    num_reqs,
    M,
    N,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    PADDED_TOP_K: tl.constexpr,
    PADDED_WINDOW: tl.constexpr,
    WHOLE_ROW: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    ROW_HEAD: tl.constexpr,
    ROW_TAIL: tl.constexpr,
    RPP: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = pid * RPP
    base = tl.load(query_start_loc_ptr)
    total = tl.load(query_start_loc_ptr + num_reqs) - base
    batch = _combine_row_request(query_start_loc_ptr, base, row0, num_reqs, SEARCH_STEPS)
    query_end = tl.load(query_start_loc_ptr + batch + 1) - base
    seq_len = tl.load(seq_lens_ptr + batch)
    gather_start = seq_len - tl.load(gather_lens_ptr + batch)

    for i in tl.static_range(RPP):
        row = row0 + i
        if row < total:
            # Advance past requests that end at or before this row; zero-length ones end where they start.
            while row >= query_end:
                batch = batch + 1
                query_end = tl.load(query_start_loc_ptr + batch + 1) - base
                seq_len = tl.load(seq_lens_ptr + batch)
                gather_start = seq_len - tl.load(gather_lens_ptr + batch)
            _combine_emit_row(
                row, batch, seq_len - query_end + row, gather_start,
                combined_indices_ptr, combined_indices_stride, combined_lens_ptr,
                topk_indices_ptr, topk_indices_stride, M, N,
                TOP_K, COMPRESS_RATIO, WINDOW_SIZE, PADDED_TOP_K, PADDED_WINDOW,
                WHOLE_ROW, ROW_WIDTH, ROW_HEAD, ROW_TAIL,
            )
        elif row < num_tokens:
            # Rows past the last request's queries belong to no request.
            tl.store(combined_lens_ptr + row, 0)


@triton.jit
def _combine_tile_rows(
    row0,
    num_rows,
    rows,
    combined_indices_ptr,
    combined_indices_stride,
    combined_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    query_start_loc_ptr,
    seq_lens_ptr,
    gather_lens_ptr,
    num_reqs,
    M,
    N,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    R: tl.constexpr,
    P: tl.constexpr,
    WHOLE_ROW: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    TAIL: tl.constexpr,
):
    """Build and store the ``[R, ROW_WIDTH]`` tile of the ``R`` rows ``rows``; a tail tile holds fewer rows, masked."""
    if TAIL:
        # Tail rows read the last existing row: no load is masked.
        load_rows = tl.minimum(rows, num_rows - 1)
    else:
        load_rows = rows
    base = tl.load(query_start_loc_ptr)
    if P == 1:
        query_end = tl.load(query_start_loc_ptr + 1) - base
        seq_len = tl.load(seq_lens_ptr)
        gather_start = seq_len - tl.load(gather_lens_ptr)
        req_term = tl.zeros_like(rows)
    else:
        batch = _combine_row_request(query_start_loc_ptr, base, row0, num_reqs, SEARCH_STEPS)
        query_end = tl.load(query_start_loc_ptr + batch + 1) - base
        seq_len = tl.load(seq_lens_ptr + batch)
        gather_start = seq_len - tl.load(gather_lens_ptr + batch)
        batches = tl.zeros((R,), dtype=tl.int32)
        query_ends = tl.zeros((R,), dtype=tl.int32)
        seq_lens = tl.zeros((R,), dtype=tl.int32)
        gather_starts = tl.zeros((R,), dtype=tl.int32)
        lanes = tl.arange(0, R)
        for i in tl.static_range(R):
            row = row0 + i
            # The batch stays below num_reqs, so the table reads stay in bounds.
            while (row >= query_end) & (batch < num_reqs - 1):
                batch = batch + 1
                query_end = tl.load(query_start_loc_ptr + batch + 1) - base
                seq_len = tl.load(seq_lens_ptr + batch)
                gather_start = seq_len - tl.load(gather_lens_ptr + batch)
            hit = lanes == i
            batches = tl.where(hit, batch, batches)
            query_ends = tl.where(hit, query_end, query_ends)
            seq_lens = tl.where(hit, seq_len, seq_lens)
            gather_starts = tl.where(hit, gather_start, gather_starts)
        query_end, seq_len, gather_start = query_ends, seq_lens, gather_starts
        req_term = M * batches

    pos = seq_len - query_end + rows
    if COMPRESS_RATIO > 0:
        topk_len = tl.maximum(tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K), 0)
    else:
        topk_len = tl.zeros_like(pos)
    swa_start = tl.maximum(tl.maximum(pos - (WINDOW_SIZE - 1), 0), gather_start)
    swa_len = tl.maximum(pos - swa_start + 1, 0)

    cols = tl.arange(0, ROW_WIDTH)
    column = cols[None, :]
    window = (req_term + N + swa_start - topk_len - gather_start)[:, None] + column
    in_window = (column >= topk_len[:, None]) & (column < (topk_len + swa_len)[:, None])

    if TAIL:
        present = rows < num_rows
    # Row offsets are int64: row * stride can exceed 2^31.
    rows64 = load_rows.to(tl.int64)
    tile_ptr = combined_indices_ptr + rows64[:, None] * combined_indices_stride + column
    if WHOLE_ROW:
        tile = tl.where(in_window, window, -1)
    else:
        # A full window covers the whole row, so the workspace rows need no read-back.
        covered = (topk_len == 0) & (topk_len + swa_len >= ROW_WIDTH)
        if tl.min(covered.to(tl.int32), axis=0) == 1:
            tile = window
        else:
            tile = tl.where(in_window, window, tl.load(tile_ptr))
    if TOP_K > 0:
        cand_ptr = topk_indices_ptr + rows64[:, None] * topk_indices_stride + column
        is_candidate = column < topk_len[:, None]
        candidates = tl.load(cand_ptr, mask=is_candidate, other=0)
        kept = (candidates >= 0) & (candidates < N)
        tile = tl.where(is_candidate, tl.where(kept, candidates + req_term[:, None], -1), tile)

    flat = tl.reshape(tile, (R * ROW_WIDTH,))
    if TAIL:
        if row0 + R <= num_rows:
            tl.store(combined_indices_ptr + row0 * combined_indices_stride + tl.arange(0, R * ROW_WIDTH), flat)
            tl.store(combined_lens_ptr + row0 + tl.arange(0, R), topk_len + swa_len)
        else:
            tail_kept = tl.arange(0, R * ROW_WIDTH) < (num_rows - row0) * ROW_WIDTH
            tl.store(
                combined_indices_ptr + row0 * combined_indices_stride + tl.arange(0, R * ROW_WIDTH),
                flat,
                mask=tail_kept,
            )
            tl.store(combined_lens_ptr + row0 + tl.arange(0, R), topk_len + swa_len, mask=present)
    else:
        tl.store(combined_indices_ptr + row0 * combined_indices_stride + tl.arange(0, R * ROW_WIDTH), flat)
        tl.store(combined_lens_ptr + row0 + tl.arange(0, R), topk_len + swa_len)


@triton.jit(do_not_specialize=["combined_indices_stride", "topk_indices_stride", "M", "N"])
def _combine_topk_swa_indices_tile(
    combined_indices_ptr,
    combined_indices_stride,
    combined_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    query_start_loc_ptr,
    seq_lens_ptr,
    gather_lens_ptr,
    num_tokens,
    num_reqs,
    M,
    N,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    R: tl.constexpr,
    P: tl.constexpr,
    WHOLE_ROW: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    TAIL: tl.constexpr,
):
    pid = tl.program_id(0)
    # Tiles partition the rows; the last tile is shorter (TAIL) and its stores are masked.
    row0 = pid * R
    _combine_tile_rows(
        row0, num_tokens, row0 + tl.arange(0, R), combined_indices_ptr, combined_indices_stride,
        combined_lens_ptr, topk_indices_ptr, topk_indices_stride, query_start_loc_ptr, seq_lens_ptr,
        gather_lens_ptr, num_reqs, M, N, TOP_K, COMPRESS_RATIO, WINDOW_SIZE, ROW_WIDTH, R, P, WHOLE_ROW,
        SEARCH_STEPS, TAIL,
    )


def _combine_topk_swa_indices_impl(
    topk_indices,
    query_start_loc,
    seq_lens,
    gather_lens,
    window_size,
    compress_ratio,
    topk,
    M,
    N,
    combined_indices,
    combined_lens,
    owned,
):
    num_tokens = topk_indices.shape[0]
    num_reqs = seq_lens.shape[0]
    row_width = combined_indices.shape[1]
    requests_pad = triton.next_power_of_2(max(num_reqs, 1))
    tile = (
        row_width <= _TILE_MAX_WIDTH
        # The tile columns are the whole row.
        and row_width & (row_width - 1) == 0
        and requests_pad <= _TILE_MAX_REQUESTS
        # The tile path is limited to outputs within 2^31 entries; larger outputs take the
        # row-block or mapping kernel.
        and num_tokens * row_width <= _INT32_MAX
        # A workspace needs contiguous rows: the tile is stored as one flat block.
        and (owned or (combined_indices.stride(0) == row_width and combined_lens.stride(0) == 1))
    )
    whole_row = owned and (tile or num_tokens <= _WHOLE_ROW_MAX_ROWS)
    if owned and not whole_row:
        combined_indices.fill_(-1)

    width = topk_indices.shape[-1]
    # ROW_HEAD covers the candidate region, ROW_TAIL the rest of the row.
    row_head = max(triton.next_power_of_2(min(width, row_width)), 1)
    launch = dict(
        TOP_K=topk,
        COMPRESS_RATIO=compress_ratio,
        WINDOW_SIZE=window_size,
        WHOLE_ROW=whole_row,
        ROW_WIDTH=row_width,
    )
    query_start_loc = query_start_loc.contiguous()
    seq_lens = seq_lens.contiguous()
    gather_lens = gather_lens.contiguous()
    if tile:
        r = max(1, min(_TILE_MAX_ELEMS // row_width, num_tokens // _TILE_MIN_PROGRAMS, num_tokens))
        _combine_topk_swa_indices_tile[((num_tokens + r - 1) // r,)](
            combined_indices,
            combined_indices.stride(0),
            combined_lens,
            topk_indices,
            topk_indices.stride(0),
            query_start_loc,
            seq_lens,
            gather_lens,
            num_tokens,
            num_reqs,
            M,
            N,
            R=r,
            P=requests_pad,
            SEARCH_STEPS=max(num_reqs, 1).bit_length(),
            TAIL=num_tokens % r != 0,
            **launch,
        )
    elif num_tokens <= num_reqs * _TINY_ROWS:
        rpp = _RPP_WIDE if row_width >= _RPP_WIDE_MIN_ROW_WIDTH else _RPP
        per_row = dict(
            PADDED_TOP_K=max(triton.next_power_of_2(width), 1),
            PADDED_WINDOW=max(triton.next_power_of_2(window_size), 1),
            ROW_HEAD=row_head,
            ROW_TAIL=max(triton.next_power_of_2(max(row_width - row_head, 0)), 1),
        )
        _combine_topk_swa_indices_rows[((num_tokens + rpp - 1) // rpp,)](
            combined_indices,
            combined_indices.stride(0),
            combined_lens,
            topk_indices,
            topk_indices.stride(0),
            query_start_loc,
            seq_lens,
            gather_lens,
            num_tokens,
            num_reqs,
            M,
            N,
            RPP=rpp,
            SEARCH_STEPS=max(num_reqs, 1).bit_length(),
            **launch,
            **per_row,
        )
    else:
        _combine_topk_swa_indices_kernel[(num_reqs, _COMBINE_TOPK_SWA_NUM_WORKERS)](
            combined_indices,
            combined_indices.stride(0),
            combined_lens,
            topk_indices,
            topk_indices.stride(0),
            query_start_loc,
            seq_lens,
            gather_lens,
            M,
            N,
            **launch,
            PADDED_TOP_K=max(triton.next_power_of_2(width), 1),
            PADDED_WINDOW=max(triton.next_power_of_2(window_size), 1),
            ROW_HEAD=row_head,
            ROW_TAIL=max(triton.next_power_of_2(max(row_width - row_head, 0)), 1),
        )


@torch.library.custom_op(
    "mojo_npu_triton_a2::combine_topk_swa_indices_fwd",
    mutates_args=("combined_indices", "combined_lens"),
)
def combine_topk_swa_indices_fwd(
    topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor,
    window_size: int,
    compress_ratio: int,
    topk: int,
    M: int,
    N: int,
    combined_indices: torch.Tensor,
    combined_lens: torch.Tensor,
    owned: bool,
) -> None:
    _combine_topk_swa_indices_impl(
        topk_indices,
        query_start_loc,
        seq_lens,
        gather_lens,
        window_size,
        compress_ratio,
        topk,
        M,
        N,
        combined_indices,
        combined_lens,
        owned,
    )


@combine_topk_swa_indices_fwd.register_fake
def _combine_topk_swa_indices_fake(
    topk_indices,
    query_start_loc,
    seq_lens,
    gather_lens,
    window_size,
    compress_ratio,
    topk,
    M,
    N,
    combined_indices,
    combined_lens,
    owned,
) -> None:
    return None
