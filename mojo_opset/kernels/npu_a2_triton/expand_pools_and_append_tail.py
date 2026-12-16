# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU A2 (910B) Triton kernels for ``expand_pools_and_append_tail``.

Fuses ``expand_pools_to_tokens`` and ``append_tail_to_topk`` on the identity
path (no page_table / topk_offsets), which is the only path used by the
GLM-5.3-Flash indexer. Output is ``[rows, topk + pool_size - 1]`` int32:

  - columns ``[0, topk)``: pool ``g = col // pool_size`` expanded to
    ``pid * pool_size + col % pool_size``, ``-1`` when the selected id is
    negative;
  - columns ``[topk, topk + pool_size - 1)``: the request's trailing
    incomplete pool, i.e. ``pool_len * pool_size + offset`` while
    ``offset < seq_len - pool_len * pool_size``, else ``-1``.

``pool_len`` is derived inside the kernel as ``seq_len // pool_size``, so the
caller passes the token-granular ``seq_len`` (positions + 1).

Two kernels share the same math:

  - a 2D grid kernel (``row`` x ``column tile``) used for decode-sized batches;
  - a 1D grid kernel (one program per physical vector core, tasks dispatched in
    the kernel) used for prefill. Each core issues the next task's ``pool_ids``
    load at the top of its loop body and consumes it at the end, so MTE2 stays
    hidden behind the vector chain (measured 1.09x over the 2D grid on 910B3).
    Keep that in-body consume where it is: moving the ``.to(tl.int32)`` back to
    the loop head lets ``hivm-inline-load-copy`` fold the load into the yield
    buffer and sink it to ``scf.yield``, which brings the MTE2 latency back onto
    the critical path.
"""

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores


@triton.jit
def _expand_pools_and_append_tail_kernel(
    pool_ids_ptr,  # [rows, n_groups], int (any int dtype)
    seq_lens_ptr,  # [rows], int32 (token-granular seq_len)
    out_ptr,  # [rows, OUT_COLS], int32
    POOL_SIZE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    HG: tl.constexpr,  # groups per tile = BLOCK_COLS // POOL_SIZE
    LOG_PS: tl.constexpr,  # log2(POOL_SIZE) interleave levels
    N_FULL: tl.constexpr,  # tiles fully inside the history region
    TOPK: tl.constexpr,
    OUT_COLS: tl.constexpr,
    WIN: tl.constexpr,
    OFLAT: tl.constexpr,  # compute `o` without the (tile-dependent) tile offset
    AND_PS: tl.constexpr,  # pool_size is a power of two: `&` instead of `% POOL_SIZE`
    BSPLIT: tl.constexpr,  # border tile uses a narrow compile-time width
    BORDER: tl.constexpr,  # narrow width of the border tile (next_pow2 of the rest)
    TAIL_IN_LAST: tl.constexpr,  # last full tile also writes the tail columns
    BLOCK_TAIL: tl.constexpr,  # narrow width of that tail write
    pid_s0,
    out_s0,
):
    # Each program writes one (row, column-tile) of the output. Interior tiles
    # (tile < N_FULL) never touch the tail region or go out of range, so their
    # load/store are unmasked and their DMA extents are compile-time constants.
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    if OFLAT:
        # tile * BLOCK_COLS is a multiple of POOL_SIZE, so `o` does not depend
        # on `tile`; keeping it off `cols` lets it fold to a constant vector
        # instead of a per-lane `arith.remsi` (Ascend has no integer SIMD rem).
        if AND_PS:
            # pool_size is a power of two, so masking is the same value but
            # `arith.andi` has a vector form on A2 while `remsi` is scalarized.
            o = tl.arange(0, BLOCK_COLS) & (POOL_SIZE - 1)
        else:
            o = tl.arange(0, BLOCK_COLS) % POOL_SIZE
    else:
        o = cols % POOL_SIZE
    if tile < N_FULL:
        if WIN:
            # One contiguous window load for the tile's HG group ids, then
            # LOG_PS interleave levels expand each id to its POOL_SIZE lanes:
            # [g0, g1, ...] -> [g0, g0, g1, g1, ...] -> [g0 x4, g1 x4, ...].
            p = tl.load(pool_ids_ptr + row * pid_s0 + tile * HG
                        + tl.arange(0, HG))
            # pool_ids is commonly int64; the kernel chain stays on int32.
            p = p.to(tl.int32)
            # Select and multiply happen on the HG-lane chain; the wide chain
            # then has no elementwise op left. `q | o` folds the tile offset
            # back in for free: q is either -1 (all bits set) or a multiple of
            # POOL_SIZE, so `|` equals `+` and invalid lanes stay -1.
            pid = tl.where(p >= 0, p * POOL_SIZE, -1)
            for _ in tl.static_range(LOG_PS):
                pid = tl.interleave(pid, pid)
        else:
            # Per-lane gather fallback (pool_size not a power of two).
            pid = tl.load(pool_ids_ptr + row * pid_s0 + cols // POOL_SIZE)
            pid = pid.to(tl.int32)
            pid = tl.where(pid >= 0, pid * POOL_SIZE + o, -1)
        res = pid | o if WIN else pid
        tl.store(out_ptr + row * out_s0 + cols, res)
        if TAIL_IN_LAST:
            # The last full tile also writes the row's trailing incomplete
            # pool, so the host can drop the dedicated border program entirely
            # (decode: grid 96x9 -> 96x1).
            if tile == N_FULL - 1:
                seq_len = tl.load(seq_lens_ptr + row)
                tail_start = (seq_len // POOL_SIZE) * POOL_SIZE
                tail_count = seq_len - tail_start  # in [0, POOL_SIZE)
                t = tl.arange(0, BLOCK_TAIL)
                tmask = t < POOL_SIZE - 1
                tail = tl.where(t < tail_count, tail_start + t, -1)
                tl.store(out_ptr + row * out_s0 + TOPK + t, tail, mask=tmask)
    else:
        if BSPLIT:
            # The last tile only covers `OUT_COLS - N_FULL*BLOCK_COLS` columns,
            # so give it its own narrow compile-time width instead of paying a
            # full BLOCK_COLS-lane chain for a handful of useful lanes.
            bcols = N_FULL * BLOCK_COLS + tl.arange(0, BORDER)
            if OFLAT:
                bo = (tl.arange(0, BORDER) & (POOL_SIZE - 1) if AND_PS
                      else tl.arange(0, BORDER) % POOL_SIZE)
            else:
                bo = bcols % POOL_SIZE
            bmask = bcols < OUT_COLS
            bis_history = bcols < TOPK
            bpid = tl.load(pool_ids_ptr + row * pid_s0 + bcols // POOL_SIZE,
                           mask=bmask & bis_history, other=-1)
            bpid = bpid.to(tl.int32)
            bhist_out = tl.where(bpid >= 0, bpid * POOL_SIZE + bo, -1)

            seq_len = tl.load(seq_lens_ptr + row)
            btail_start = (seq_len // POOL_SIZE) * POOL_SIZE
            btail_count = seq_len - btail_start
            btail_off = bcols - TOPK
            bis_tail = (btail_off >= 0) & (btail_off < btail_count)
            btail_out = tl.where(bis_tail, btail_start + btail_off, -1)

            bres = tl.where(bis_history, bhist_out, btail_out)
            tl.store(out_ptr + row * out_s0 + bcols, bres, mask=bmask)
        else:
            mask = cols < OUT_COLS
            is_history = cols < TOPK
            pid = tl.load(pool_ids_ptr + row * pid_s0 + cols // POOL_SIZE,
                          mask=mask & is_history, other=-1)
            pid = pid.to(tl.int32)
            hist_out = tl.where(pid >= 0, pid * POOL_SIZE + o, -1)

            seq_len = tl.load(seq_lens_ptr + row)
            tail_start = (seq_len // POOL_SIZE) * POOL_SIZE
            tail_count = seq_len - tail_start
            tail_off = cols - TOPK
            is_tail = (tail_off >= 0) & (tail_off < tail_count)
            tail_out = tl.where(is_tail, tail_start + tail_off, -1)

            res = tl.where(is_history, hist_out, tail_out)
            tl.store(out_ptr + row * out_s0 + cols, res, mask=mask)


@triton.jit
def _expand_pools_and_append_tail_1d_kernel(
    pool_ids_ptr,
    seq_lens_ptr,
    out_ptr,
    TOPK: tl.constexpr,
    OUT_COLS: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    HG: tl.constexpr,
    LOG_PS: tl.constexpr,
    N_FULL: tl.constexpr,
    TASK_NUM,  # runtime scalar: constexpr would re-JIT for every new `rows`
    NPROG: tl.constexpr,  # number of physical vector cores
    ROWS,  # runtime scalar, same reason as TASK_NUM
    BORDER: tl.constexpr,
    pid_s0,
    out_s0,
):
    # 1D physical-core grid + in-kernel step dispatch + manual stage-shift
    # prefetch. Each core handles tasks t = core, core+NPROG, ... and issues the
    # next task's load at the top of the body; the data is consumed at the end.
    #
    # The in-body consume point below is load-bearing: it must stay inside the
    # loop body and after the vector chain, otherwise `hivm-inline-load-copy`
    # sinks the load to `scf.yield` and the vector pipe waits ~290 cyc per
    # iteration for MTE2 again.
    core = tl.program_id(0)
    o = tl.arange(0, BLOCK_COLS) & (POOL_SIZE - 1)
    t0 = tl.minimum(core, TASK_NUM - 1)
    p_next = tl.load(pool_ids_ptr + (t0 // N_FULL) * pid_s0
                     + (t0 % N_FULL) * HG + tl.arange(0, HG)).to(tl.int32)
    for t in tl.range(core, TASK_NUM, NPROG):
        row = t // N_FULL
        tile = t % N_FULL
        p = p_next  # id for this iteration; converted to i32 last iteration
        # Stage the next window first; it is only consumed at the body's end.
        nt = tl.minimum(t + NPROG, TASK_NUM - 1)
        p_raw = tl.load(pool_ids_ptr + (nt // N_FULL) * pid_s0
                        + (nt % N_FULL) * HG + tl.arange(0, HG))
        pid = tl.where(p >= 0, p * POOL_SIZE, -1)
        for _ in tl.static_range(LOG_PS):
            pid = tl.interleave(pid, pid)
        cols = tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        tl.store(out_ptr + row * out_s0 + cols, pid | o)
        # In-body consume point, after the vector chain and the store.
        p_next = p_raw.to(tl.int32)

    # Tail (border tile) stays outside the main loop.
    for b in tl.range(core, ROWS, NPROG):
        bcols = N_FULL * BLOCK_COLS + tl.arange(0, BORDER)
        bo = tl.arange(0, BORDER) & (POOL_SIZE - 1)
        bmask = bcols < OUT_COLS
        bis_history = bcols < TOPK
        bpid = tl.load(pool_ids_ptr + b * pid_s0 + bcols // POOL_SIZE,
                       mask=bmask & bis_history, other=-1)
        bpid = bpid.to(tl.int32)
        bhist_out = tl.where(bpid >= 0, bpid * POOL_SIZE + bo, -1)

        seq_len = tl.load(seq_lens_ptr + b)
        btail_start = (seq_len // POOL_SIZE) * POOL_SIZE
        btail_count = seq_len - btail_start
        btail_off = bcols - TOPK
        bis_tail = (btail_off >= 0) & (btail_off < btail_count)
        btail_out = tl.where(bis_tail, btail_start + btail_off, -1)

        bres = tl.where(bis_history, bhist_out, btail_out)
        tl.store(out_ptr + b * out_s0 + bcols, bres, mask=bmask)


def _expand_pools_and_append_tail_impl(pool_ids, seq_lens, pool_size, out):
    rows, n_groups = pool_ids.shape
    if rows == 0 or n_groups == 0:
        return
    topk = n_groups * pool_size
    out_cols = topk + pool_size - 1
    # Tile width is the only shape-dependent knob (tuned on 910B3): prefill
    # rows prefer 1024 columns and >= 2048 rows prefer 2048 (per-program
    # overhead, not lane count, was the limit); small decode batches stay at
    # 256 because 96 rows cannot fill the vector cores with only 3 tiles.
    if rows >= 2048:
        BLOCK_COLS = 2048
    elif rows >= 1024:
        BLOCK_COLS = 1024
    else:
        BLOCK_COLS = 2048 if (topk >= 2048 and topk % 2048 == 0) else 256
    n_full = topk // BLOCK_COLS  # tiles fully inside the history region
    # Fold the tail into the last full tile only when the history region is
    # exactly whole tiles; otherwise keep the grid (cdiv) and its border tile.
    tail_fold = rows < 1024 and n_full > 0 and topk % BLOCK_COLS == 0
    n_tiles = n_full if tail_fold else triton.cdiv(out_cols, BLOCK_COLS)
    border = triton.next_power_of_2(max(1, out_cols - n_full * BLOCK_COLS))
    # The window+interleave expand needs pool_size to be a power of two that
    # divides the tile (it is 4 in production); otherwise fall back to the
    # per-lane gather.
    use_win = (pool_size & (pool_size - 1)) == 0 and BLOCK_COLS % pool_size == 0
    num_core = get_num_cores("vector")
    if rows >= 1024 and use_win and n_full > 0:
        # Prefill goes through the 1D bound-core kernel with manual prefetch so
        # MTE2 overlaps the vector chain. Decode keeps the 2D kernel: it folds
        # the tail into the last full tile (grid rows x 1, no border program)
        # and the 9-13us range is dominated by fixed launch overhead.
        _expand_pools_and_append_tail_1d_kernel[(num_core,)](
            pool_ids,
            seq_lens,
            out,
            TOPK=topk,
            OUT_COLS=out_cols,
            POOL_SIZE=pool_size,
            BLOCK_COLS=BLOCK_COLS,
            HG=max(1, BLOCK_COLS // pool_size),
            LOG_PS=pool_size.bit_length() - 1,
            N_FULL=n_full,
            TASK_NUM=rows * n_full,
            NPROG=num_core,
            ROWS=rows,
            BORDER=border,
            pid_s0=pool_ids.stride(0),
            out_s0=out.stride(0),
        )
        return
    _expand_pools_and_append_tail_kernel[(rows, n_tiles)](
        pool_ids,
        seq_lens,
        out,
        POOL_SIZE=pool_size,
        BLOCK_COLS=BLOCK_COLS,
        HG=max(1, BLOCK_COLS // pool_size),
        LOG_PS=pool_size.bit_length() - 1,
        N_FULL=n_full,
        TOPK=topk,
        OUT_COLS=out_cols,
        WIN=use_win,
        OFLAT=BLOCK_COLS % pool_size == 0,
        AND_PS=use_win,
        BSPLIT=rows >= 1024,
        BORDER=border,
        TAIL_IN_LAST=tail_fold,
        BLOCK_TAIL=border,
        pid_s0=pool_ids.stride(0),
        out_s0=out.stride(0),
    )


@torch.library.custom_op(
    "mojo_npu_triton_a2::expand_pools_and_append_tail_fwd",
    mutates_args=("out",),
)
def expand_pools_and_append_tail_fwd(
    pool_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_size: int,
    out: torch.Tensor,
) -> None:
    _expand_pools_and_append_tail_impl(pool_ids, seq_lens, pool_size, out)


@expand_pools_and_append_tail_fwd.register_fake
def _expand_pools_and_append_tail_fwd_fake(
    pool_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_size: int,
    out: torch.Tensor,
) -> None:
    return None
