# SPDX-License-Identifier: Apache-2.0
"""A2 (Ascend910B3) Triton implementation of Kimi-K3 sigmoid Top-K routing.

Replaces the reference chain

    scores = sigmoid(logits); choice = scores + bias
    idx = topk(choice, k); weight = scores.gather(1, idx)
    weight = weight / weight.sum(1) * routed_scaling_factor

with at most seven vector kernels: three Triton kernels plus two ``torch.topk``
calls (each lowered by ``aclnn`` to ``TopKV2`` + a ``Cast``).  Three routes,
chosen by ``_select_route``:

* ``small``  -- below the two-stage crossover: one Triton kernel scans each row
  ``top_k`` times.  No library operator, 1 launch.
* ``scores`` -- a few hundred rows: materialise the biased score matrix, one
  wide ``torch.topk``, then the exit kernel.  4 launches.
* ``two``    -- above that: Triton narrows each row to an exact ``top_k * 8``
  candidate set, ``torch.topk`` selects inside it, the exit kernel maps the
  winners back.  7 launches.

Every route ends in ``_fused_sigmoid_topk_bias_kernel``: its ``SMALL`` constexpr
picks the scan or the epilogue, and it casts the indices to int64 itself.

Grouped routing (``num_expert_group > 1``) is not implemented; this provider
covers only the Kimi-K3 ``num_expert_group == 1`` gate.  The thresholds below
are pinned from msprof sweeps on 910B3.

The expert axis is bounded by the UB: up to ``_EPILOGUE_MAX_WIDTH`` experts
every route is available, up to ``_SCAN_MAX_WIDTH`` only the single-launch scan
route fits, and a wider axis raises ``NotImplementedError`` instead of failing
to compile.
"""

from typing import Optional

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tld

# ---------------------------------------------------------------------------
# Tuning constants, measured on 910B3 at 896 experts / top-16.
# ---------------------------------------------------------------------------

# Logits dtypes the entry point can read.  Weights keep the logits dtype.
_LOGIT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)

# Element budget of one row-wide fp32 tile in the UB: 896 x 16 fits, 896 x 24
# overflows.
_UB_TILE_ELEMS = 14336

# Widest padded row each route's tiles fit in the 192 KB UB.  The scan keeps
# about ``_SCAN_TILE_COPIES`` row-wide fp32 tiles alive, so it survives a wider
# row than the epilogue, which broadcasts the bias row to ``(_EXIT_SUB, E)``.
# Measured on 910B3: the scan compiles at 11264 experts and overflows at 12288;
# the epilogue compiles at 5120 and overflows at 6144.
_SCAN_MAX_WIDTH = 11264
_EPILOGUE_MAX_WIDTH = 5120

# Rows per program of the scan kernel (small route).  4 rows keeps 32 programs
# at 128 tokens; 16 rows measured 77 us against 29.5 us.  The scan keeps about
# four row-wide fp32 tiles live (logits, scores, choice, temporaries), so wide
# expert axes need fewer rows or the UB overflows.
_FUSED_BLOCK_T = 4
_SCAN_TILE_COPIES = 4

# Segment width of the two-stage narrowing; the candidate row is top_k * 8 wide.
_SEG_W = 8

# Rows per program of the two helper kernels, and the sub-tile the epilogue
# walks inside its own tile.
_GATHER_BLOCK_T = 16
_EXIT_BLOCK_T = 64
_EXIT_SUB = 8

# Rows per program of the exit kernel on the ``scores`` route: 64 rows would
# leave three programs on 40 cores.
_EXIT_SMALL_BLOCK_T = 16

# Row blocks from which the segment-max kernel issues two loads before it
# computes either (a win from 512 blocks, i.e. 8192 rows, on).
_PREFETCH_MIN_BLOCKS = 512

# Crossover from the scan to the two-stage narrowing at 896 experts; widths that
# are not 64-aligned keep the older, higher one.
_TWO_STAGE_MIN_TOKENS = 192
_TWO_STAGE_MIN_TOKENS_PADDED = 256

# Rows up to which one wide ``torch.topk`` over the score matrix beats the two
# narrow ones: the vendor call has a ~11 us launch floor.
_SCORES_TOPK_MAX_TOKENS = 512

# Rows from which the score matrix is not materialised: above this the store
# costs more than reading the logits a second time.
_NO_CHOICE_MIN_TOKENS = 24576

# ---------------------------------------------------------------------------
# Route selection.
# ---------------------------------------------------------------------------
#
# ``@triton.autotune`` cannot choose the route -- the candidates differ in
# launch count and intermediates -- and it cannot time anything on this backend
# either: ``torch.npu.Event`` reports 0.3 us for a 26 us call, so the ``do_bench``
# it relies on ranks configs by noise.  The decision is measured offline with
# msprof and hard-coded here.

# (first row exclusive, last row inclusive, experts, dtype, route).  The first
# matching row wins; ``None`` matches any value and an empty tuple means "the
# pinned thresholds everywhere".  768 rows at 896 experts is the one shape where
# a sweep beat the thresholds: 45.6 us on ``scores/32`` against 50.0 us on the
# pinned two-stage route, busiest-pipe share 0.65 against 0.50.
_ROUTE_TABLE = (
    (512, 768, 896, None, "scores/32"),
)

# name -> (route, rows per program of that route's tuning knob)
_CANDIDATES = {
    "small/4": ("small", _FUSED_BLOCK_T),
    "scores/16": ("scores", _EXIT_SMALL_BLOCK_T),
    "scores/32": ("scores", 32),
    "two/g16": ("two", _GATHER_BLOCK_T),
    "two/g32": ("two", 32),
}


@triton.jit
def _sigmoid(x):
    """``1 / (1 + exp(-x))``: bit-identical to ``tl.sigmoid`` here, 6% faster."""
    return 1.0 / (1.0 + tld.fast_expf(-x))


@triton.jit
def _logits_tile(LOGITS, rows, cols, NUM_TOKENS,
                 NUM_EXPERTS: tl.constexpr, WIDTH: tl.constexpr):
    """``[len(rows), WIDTH]`` logits tile; tail rows and padding columns read 0.

    ``rows`` must stay affine in the tile index -- clamping the tail instead makes
    the address non-affine and costs 45 us of segment-max stores at 32768 rows.
    """
    offsets = rows[:, None] * NUM_EXPERTS + cols[None, :]
    row_mask = (rows < NUM_TOKENS)[:, None]
    if WIDTH == NUM_EXPERTS:
        return tl.load(LOGITS + offsets, mask=row_mask, other=0.0)
    return tl.load(LOGITS + offsets,
                   mask=row_mask & (cols[None, :] < NUM_EXPERTS),
                   other=0.0)


@triton.jit
def _bias_row(BIAS, cols, NUM_EXPERTS: tl.constexpr, WIDTH: tl.constexpr):
    """``bias[cols]``, with 0 in the padding columns of a widened row."""
    if WIDTH == NUM_EXPERTS:
        return tl.load(BIAS + cols)
    return tl.load(BIAS + cols, mask=cols < NUM_EXPERTS, other=0.0)


# ---------------------------------------------------------------------------
# Two-stage path: Triton narrowing + ``torch.topk`` + Triton epilogue.
# ---------------------------------------------------------------------------


@triton.jit
def _score_block(x, CHOICE, SEGMAX, rows, cols, bias, segs, NUM_TOKENS,
                 HEIGHT: tl.constexpr,
                 NUM_EXPERTS: tl.constexpr,
                 WIDTH: tl.constexpr,
                 SEG_W: tl.constexpr,
                 NO_CHOICE: tl.constexpr,
                 WRITE_SEGMAX: tl.constexpr):
    """``sigmoid(x) + bias`` of one loaded block, plus its two stores.

    Split out so the caller can issue two block loads before computing either.
    ``CHOICE`` is skipped under ``NO_CHOICE``, ``SEGMAX`` under ``WRITE_SEGMAX``.
    """
    NUM_SEGS: tl.constexpr = WIDTH // SEG_W
    row_mask = rows < NUM_TOKENS
    y = _sigmoid(x.to(tl.float32)) + bias[None, :]
    if WIDTH != NUM_EXPERTS:
        y = tl.where((cols < NUM_EXPERTS)[None, :], y, float('-inf'))
    if not NO_CHOICE:
        tl.store(CHOICE + rows[:, None] * WIDTH + cols[None, :], y,
                 mask=row_mask[:, None])
    if WRITE_SEGMAX:
        # Element t of segment s is column s + t * NUM_SEGS.
        seg_max = tl.max(tl.reshape(y, (HEIGHT, SEG_W, NUM_SEGS)), axis=1)
        tl.store(SEGMAX + rows[:, None] * NUM_SEGS + segs[None, :], seg_max,
                 mask=row_mask[:, None])


@triton.jit
def _sigmoid_bias_segmax_kernel(LOGITS, BIAS, CHOICE, SEGMAX, NUM_TOKENS,
                                NUM_EXPERTS: tl.constexpr,
                                WIDTH: tl.constexpr,
                                BLOCK_T: tl.constexpr,
                                SEG_W: tl.constexpr,
                                NO_CHOICE: tl.constexpr,
                                WRITE_SEGMAX: tl.constexpr,
                                PREFETCH: tl.constexpr):
    """Per-segment maxima of ``sigmoid(logits) + bias``, and the score matrix.

    ``CHOICE`` is the ``[rows, WIDTH]`` fp32 score matrix (skipped under
    ``NO_CHOICE``, where reading the logits again is cheaper).  ``SEGMAX`` is
    ``[rows, WIDTH // SEG_W]`` and is skipped when the caller selects from the full
    row.  ``PREFETCH`` splits ``BLOCK_T`` into two halves whose loads are both
    issued before either is computed; it pays from ``_PREFETCH_MIN_BLOCKS`` on.
    Rows are always read at ``WIDTH`` because a row that is not 64-aligned loads
    about 160x slower on this backend.
    """
    NUM_SEGS: tl.constexpr = WIDTH // SEG_W
    pid = tl.program_id(0)
    cols = tl.arange(0, WIDTH)
    bias = _bias_row(BIAS, cols, NUM_EXPERTS, WIDTH)
    segs = tl.arange(0, NUM_SEGS)
    n_blocks = tl.cdiv(NUM_TOKENS, BLOCK_T)
    if PREFETCH and BLOCK_T >= 2:
        HALF: tl.constexpr = BLOCK_T // 2
        inner = tl.arange(0, HALF)
        for blk in range(pid, n_blocks, tl.num_programs(0)):
            rows0 = blk * BLOCK_T + inner
            rows1 = rows0 + HALF
            x0 = _logits_tile(LOGITS, rows0, cols, NUM_TOKENS, NUM_EXPERTS, WIDTH)
            x1 = _logits_tile(LOGITS, rows1, cols, NUM_TOKENS, NUM_EXPERTS, WIDTH)
            _score_block(x0, CHOICE, SEGMAX, rows0, cols, bias, segs, NUM_TOKENS,
                         HALF, NUM_EXPERTS, WIDTH, SEG_W, NO_CHOICE, WRITE_SEGMAX)
            _score_block(x1, CHOICE, SEGMAX, rows1, cols, bias, segs, NUM_TOKENS,
                         HALF, NUM_EXPERTS, WIDTH, SEG_W, NO_CHOICE, WRITE_SEGMAX)
    else:
        for blk in range(pid, n_blocks, tl.num_programs(0)):
            rows = blk * BLOCK_T + tl.arange(0, BLOCK_T)
            x = _logits_tile(LOGITS, rows, cols, NUM_TOKENS, NUM_EXPERTS, WIDTH)
            _score_block(x, CHOICE, SEGMAX, rows, cols, bias, segs, NUM_TOKENS,
                         BLOCK_T, NUM_EXPERTS, WIDTH, SEG_W, NO_CHOICE,
                         WRITE_SEGMAX)


@triton.jit
def _gather_segments_kernel(SRC, BIAS, SEGIDS, CAND, COLMAP, NUM_TOKENS,
                            NUM_EXPERTS: tl.constexpr,
                            WIDTH: tl.constexpr,
                            BLOCK_T: tl.constexpr,
                            TOPK: tl.constexpr,
                            TOPK_POW2: tl.constexpr,
                            SEG_W: tl.constexpr,
                            NO_CHOICE: tl.constexpr):
    """Copy the ``top_k`` selected segments side by side and record their columns.

    ``SRC`` is the score matrix, or the raw logits under ``NO_CHOICE`` (the scores
    are rebuilt).  ``CAND`` gets ``top_k * SEG_W`` values per row with the same
    layout in ``COLMAP``, so the epilogue needs no second gather.  One program per
    ``BLOCK_T`` rows: a persistent loop over them de-vectorises the load.
    """
    NUM_SEGS: tl.constexpr = WIDTH // SEG_W
    CAND_TILE: tl.constexpr = TOPK_POW2 * SEG_W
    CAND_W: tl.constexpr = TOPK * SEG_W
    pid = tl.program_id(0)
    slots = tl.arange(0, TOPK_POW2)
    within = tl.arange(0, SEG_W)
    cand_pos = tl.arange(0, CAND_TILE)
    # A power-of-two ``top_k`` folds ``slots < TOPK`` to all-true.
    real_slot = slots < TOPK
    cols = tl.arange(0, WIDTH)
    bias = _bias_row(BIAS, cols, NUM_EXPERTS, WIDTH)
    rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < NUM_TOKENS
    seg_ids = tl.load(SEGIDS + rows[:, None] * TOPK + slots[None, :],
                      mask=row_mask[:, None] & real_slot[None, :],
                      other=0).to(tl.int32)
    expert_cols = tl.reshape(
        seg_ids[:, :, None] + (within * NUM_SEGS)[None, None, :],
        (BLOCK_T, CAND_TILE))
    if NO_CHOICE:
        tile = _logits_tile(SRC, rows, cols, NUM_TOKENS, NUM_EXPERTS, WIDTH)
    else:
        tile = tl.load(SRC + rows[:, None] * WIDTH + cols[None, :],
                       mask=row_mask[:, None], other=0.0)
    _candidate_block(tile, expert_cols, CAND, COLMAP, rows, bias, cand_pos,
                     row_mask[:, None] & (cand_pos[None, :] < CAND_W),
                     BLOCK_T, NUM_EXPERTS, WIDTH, CAND_TILE, CAND_W, NO_CHOICE)


@triton.jit
def _candidate_block(tile, expert_cols, CAND, COLMAP, rows, bias, cand_pos,
                     valid, HEIGHT: tl.constexpr,
                     NUM_EXPERTS: tl.constexpr,
                     WIDTH: tl.constexpr,
                     CAND_TILE: tl.constexpr,
                     CAND_W: tl.constexpr,
                     NO_CHOICE: tl.constexpr):
    """Build and store one tile's ``top_k * SEG_W`` candidate row.

    Under ``NO_CHOICE`` the row is loaded once and ``tl.gather`` permutes registers,
    because a 128-wide scattered load is scalarised on this backend.
    """
    if NO_CHOICE:
        # Row load plus register permutes: a 128-wide scattered logits load is
        # scalarised (5676 us at 32768 rows, 0.99 scalar duty).
        xsel = tl.gather(tile, expert_cols, axis=1).to(tl.float32)
        # Bias as a broadcast tile: 128 divergent addresses per row scalarise
        # the whole kernel (an order of magnitude slower at 32768 rows).
        cand = _sigmoid(xsel) + tl.gather(
            tl.broadcast_to(bias[None, :], (HEIGHT, WIDTH)), expert_cols, axis=1)
    else:
        # The score matrix is already ``sigmoid + bias``: one gather.
        cand = tl.gather(tile, expert_cols, axis=1)
    if WIDTH != NUM_EXPERTS:
        # A padding segment has maximum -inf, so it is never selected.
        cand = tl.where(expert_cols < NUM_EXPERTS, cand, float('-inf'))
    tl.store(CAND + rows[:, None] * CAND_W + cand_pos[None, :], cand, mask=valid)
    tl.store(COLMAP + rows[:, None] * CAND_TILE + cand_pos[None, :], expert_cols,
             mask=valid)


# ---------------------------------------------------------------------------
# The exit kernel: one launch, both outputs, at every batch size.
# ---------------------------------------------------------------------------


@triton.jit
def _epilogue_rows(VALS, LOC, COLMAP, BIAS, IDX, WEIGHT, SCALING, NUM_TOKENS,
                   NUM_EXPERTS: tl.constexpr,
                   TOPK: tl.constexpr,
                   TOPK_POW2: tl.constexpr,
                   CAND_TILE: tl.constexpr,
                   BLOCK_T: tl.constexpr,
                   SUB: tl.constexpr,
                   RENORMALIZE: tl.constexpr,
                   APPLY_SCALING: tl.constexpr,
                   DIRECT: tl.constexpr):
    """Map the selected slots back to experts, undo the bias, renormalise, store.

    ``VALS`` holds the selected biased scores and ``LOC`` their positions in the
    ``COLMAP`` row; under ``DIRECT`` ``COLMAP`` already holds the expert columns.
    ``SUB`` rows are processed at a time out of the ``BLOCK_T``-row tile.
    """
    pid = tl.program_id(0)
    slots = tl.arange(0, TOPK_POW2)
    cols = tl.arange(0, NUM_EXPERTS)
    bias_row = tl.load(BIAS + cols)
    cand_pos = tl.arange(0, CAND_TILE)
    real_slot = slots < TOPK
    # One program per ``BLOCK_T`` rows, walking the ``SUB``-row chunks of that
    # tile.  Launching one program per chunk instead (128 instead of 16 programs
    # at 1024 rows) measured 2-4% slower end to end at 1024-4096 tokens.
    for chunk in range(BLOCK_T // SUB):
        rows = pid * BLOCK_T + chunk * SUB + tl.arange(0, SUB)
        # Loads use clamped rows and no mask, stores affine rows plus a mask:
        # masking the loads measured 185 us against 84 us at 32768 rows.
        src = tl.minimum(rows, NUM_TOKENS - 1)
        load_offsets = src[:, None] * TOPK + slots[None, :]
        if TOPK == TOPK_POW2:
            vals = tl.load(VALS + load_offsets)
        else:
            vals = tl.load(VALS + load_offsets, mask=real_slot[None, :], other=0.0)
        if DIRECT:
            # ``load_offsets`` is TOPK_POW2 wide, so a non-power-of-two top_k
            # would step past each row without the mask.
            if TOPK == TOPK_POW2:
                col = tl.load(COLMAP + load_offsets).to(tl.int32)
            else:
                col = tl.load(COLMAP + load_offsets, mask=real_slot[None, :],
                              other=0).to(tl.int32)
        else:
            if TOPK == TOPK_POW2:
                loc = tl.load(LOC + load_offsets).to(tl.int32)
            else:
                loc = tl.load(LOC + load_offsets, mask=real_slot[None, :],
                              other=0).to(tl.int32)
            colmap = tl.load(COLMAP + src[:, None] * CAND_TILE + cand_pos[None, :])
            col = tl.gather(colmap, loc, axis=1)
        # Gathered from a broadcast tile: 16 divergent addresses per row
        # scalarise and measured 3x slower (252 vs 84 us at 32768 rows).
        tile = tl.broadcast_to(bias_row[None, :], (SUB, NUM_EXPERTS))
        weight = vals - tl.gather(tile, col, axis=1)
        if TOPK != TOPK_POW2:
            weight = tl.where(real_slot[None, :], weight, 0.0)
        if RENORMALIZE:
            weight = weight / (tl.sum(weight, axis=1) + 1e-20)[:, None]
        if APPLY_SCALING:
            weight = weight * SCALING
        out_offsets = rows[:, None] * TOPK + slots[None, :]
        mask = (rows < NUM_TOKENS)[:, None] & real_slot[None, :]
        tl.store(IDX + out_offsets, col.to(tl.int64), mask=mask)
        tl.store(WEIGHT + out_offsets, weight.to(WEIGHT.dtype.element_ty),
                 mask=mask)


@triton.jit
def _scan_rows(LOGITS, BIAS, IDX, WEIGHT, SCALING, NUM_TOKENS,
               NUM_EXPERTS: tl.constexpr,
               WIDTH: tl.constexpr,
               TOPK: tl.constexpr,
               TOPK_POW2: tl.constexpr,
               RENORMALIZE: tl.constexpr,
               APPLY_SCALING: tl.constexpr,
               BLOCK_T: tl.constexpr):
    """Small-batch scan: ``top_k`` passes over the row, dropping one column each.

    ``LOGITS`` in, both outputs out, no library operator.  Ties go to the lowest
    column (``tl.max(return_indices=True)`` returns the first maximum).
    """
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, WIDTH)
    slots = tl.arange(0, TOPK_POW2)

    # Latency bound (one launch, few programs): the clamped row index is faster
    # here (56 us masked against 30 us at 128 tokens), unlike the wide loads.
    src_rows = tl.minimum(rows, NUM_TOKENS - 1)
    logits_tile = tl.load(LOGITS + src_rows[:, None] * NUM_EXPERTS + cols[None, :])
    scores = tl.sigmoid(logits_tile.to(tl.float32))
    choice = scores + tl.load(BIAS + cols)[None, :]

    chosen_idx = tl.zeros([BLOCK_T, TOPK_POW2], dtype=tl.int32)
    chosen_val = tl.zeros([BLOCK_T, TOPK_POW2], dtype=tl.float32)

    for slot in tl.range(TOPK):
        # One reduction per slot; the Ascend argmax returns the lowest column.
        best, col = tl.max(choice, axis=1, return_indices=True)

        # ``best`` is ``sigmoid + bias``; the bias is undone once, after the loop.
        is_this_slot = slots[None, :] == slot
        chosen_idx = tl.where(is_this_slot, col[:, None], chosen_idx)
        chosen_val = tl.where(is_this_slot, best[:, None], chosen_val)

        # Drop the winner so the next slot picks the runner-up.
        choice = tl.where(cols[None, :] == col[:, None], -1e30, choice)


    # Undo the bias once, as a gather over a broadcast tile: loading it through
    # ``col`` is a divergent 16-address load per round (31.3 vs 27.6 us).
    chosen_val = chosen_val - tl.gather(
        tl.broadcast_to(tl.load(BIAS + cols)[None, :], (BLOCK_T, WIDTH)),
        chosen_idx, axis=1)

    # Zero the padding slots above ``TOPK`` before renormalising.
    chosen_w = tl.where(slots[None, :] < TOPK, chosen_val, 0.0)
    if RENORMALIZE:
        denom = tl.sum(chosen_w, axis=1) + 1e-20
    else:
        denom = tl.full([BLOCK_T], 1.0, tl.float32)
    chosen_w = chosen_w / denom[:, None]
    if APPLY_SCALING:
        chosen_w = chosen_w * SCALING

    # Accumulation and renormalisation stay fp32; only the store narrows.
    out_offsets = rows[:, None] * TOPK + slots[None, :]
    valid = (rows < NUM_TOKENS)[:, None] & (slots[None, :] < TOPK)
    tl.store(IDX + out_offsets, chosen_idx.to(tl.int64), mask=valid)
    tl.store(WEIGHT + out_offsets, chosen_w.to(WEIGHT.dtype.element_ty),
             mask=valid)


@triton.jit
def _fused_sigmoid_topk_bias_kernel(
    SRC, LOC, COLMAP, BIAS, IDX, WEIGHT, SCALING, NUM_TOKENS,
    NUM_EXPERTS: tl.constexpr,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_POW2: tl.constexpr,
    CAND_TILE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    SUB: tl.constexpr,
    SMALL: tl.constexpr,
    DIRECT: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    APPLY_SCALING: tl.constexpr,
):
    """Exit kernel: both outputs, one launch, every batch size.

    ``SMALL`` compiles only the scan (``SRC`` is the logits and ``LOC``, ``COLMAP``,
    ``SUB``, ``DIRECT``, ``CAND_TILE`` are unused), otherwise only the two-stage
    epilogue.  Indices are written as int64, so the only ``Cast`` ops in a profile
    of this module come from ``aclnn``'s ``TopKV2``.
    """
    if SMALL:
        _scan_rows(SRC, BIAS, IDX, WEIGHT, SCALING, NUM_TOKENS,
                   NUM_EXPERTS, WIDTH, TOPK, TOPK_POW2,
                   RENORMALIZE, APPLY_SCALING, BLOCK_T)
    else:
        _epilogue_rows(SRC, LOC, COLMAP, BIAS, IDX, WEIGHT, SCALING, NUM_TOKENS,
                       NUM_EXPERTS, TOPK, TOPK_POW2, CAND_TILE, BLOCK_T, SUB,
                       RENORMALIZE, APPLY_SCALING, DIRECT)


def _padded_width(num_experts):
    """Row width the two-stage kernels read: ``num_experts`` rounded up to 64."""
    return (num_experts + 63) // 64 * 64


def _tile_block(width):
    """Rows per program of the segment-max kernel, or ``None`` if none fits the UB."""
    for block in (16, 8, 4, 2, 1):
        if block * width <= _UB_TILE_ELEMS:
            return block
    return None


def _scan_block_t(width, preferred):
    """Rows per program of the scan kernel, capped so its live tiles fit the UB."""
    return max(1, min(preferred, _UB_TILE_ELEMS // (_SCAN_TILE_COPIES * width)))


def _select_route(num_tokens, num_experts, top_k, dtype=None):
    """Route name for this shape: the pinned thresholds, or ``_ROUTE_TABLE``.

    ``dtype`` is the logits dtype; the table may key on it.

    Raises:
        NotImplementedError: the expert axis is wider than any route's tiles fit
            in the UB.
    """
    width = _padded_width(num_experts)
    if width > _SCAN_MAX_WIDTH:
        raise NotImplementedError(
            "A2 router needs num_experts <= %d, got %d"
            % (_SCAN_MAX_WIDTH, num_experts)
        )
    kind = None if dtype is None else str(dtype).split(".")[-1]
    for low, high, experts, wanted, cand in _ROUTE_TABLE:
        if (low < num_tokens <= high
                and (experts is None or experts == num_experts)
                and (wanted is None or wanted == kind)):
            return cand
    threshold = (_TWO_STAGE_MIN_TOKENS if num_experts % 64 == 0
                 else _TWO_STAGE_MIN_TOKENS_PADDED)
    # ``_tile_block(width) is None`` cannot trigger below ``_SCAN_MAX_WIDTH``;
    # it stays as a guard for a future UB budget change.
    if (num_tokens < threshold or _tile_block(width) is None
            or width // _SEG_W < top_k or width > _EPILOGUE_MAX_WIDTH):
        # Above ``_EPILOGUE_MAX_WIDTH`` the ``scores`` and ``two`` routes cannot
        # run: both end in the epilogue, whose bias tile overflows the UB.  The
        # scan route is the only one that fits, at the cost of its top_k passes.
        return "small/4"
    if num_tokens <= _SCORES_TOPK_MAX_TOKENS:
        return "scores/16"
    return "two/g16"


def _outputs(out_shape, out_dtype, device):
    """``(indices int64, weights out_dtype)`` of the caller's leading shape."""
    return (torch.empty(out_shape, dtype=torch.int64, device=device),
            torch.empty(out_shape, dtype=out_dtype, device=device))


def _small_fwd(logits2d, bias, top_k, renormalize, scaling, out_dtype, out_shape,
               block_t=_FUSED_BLOCK_T):
    """Pure Triton: the exit kernel scans each row ``top_k`` times."""
    num_tokens, num_experts = logits2d.shape
    block_t = _scan_block_t(num_experts, block_t)
    indices, weights = _outputs(out_shape, out_dtype, logits2d.device)
    _fused_sigmoid_topk_bias_kernel[(triton.cdiv(num_tokens, block_t),)](
        logits2d,                           # SRC
        weights.view(-1),                   # LOC     (unused: SMALL)
        indices.view(-1),                   # COLMAP  (unused: SMALL)
        bias,                               # BIAS
        indices.view(-1),                   # IDX
        weights.view(-1),                   # WEIGHT
        scaling,                            # SCALING
        num_tokens,                         # NUM_TOKENS
        NUM_EXPERTS=num_experts,
        WIDTH=num_experts,
        TOPK=top_k,
        TOPK_POW2=triton.next_power_of_2(top_k),
        CAND_TILE=1,
        BLOCK_T=block_t,
        SUB=1,
        SMALL=True,
        DIRECT=False,
        RENORMALIZE=bool(renormalize and top_k > 1),
        APPLY_SCALING=scaling != 1.0,
    )
    return indices, weights


def _scores_fwd(logits2d, bias, top_k, renormalize, scaling, out_dtype,
                out_shape, exit_block=_EXIT_SMALL_BLOCK_T):
    """One wide ``torch.topk`` over the materialised biased score matrix."""
    num_tokens, num_experts = logits2d.shape
    width = _padded_width(num_experts)
    topk_pow2 = triton.next_power_of_2(top_k)
    scores = torch.empty((num_tokens, width), dtype=torch.float32,
                         device=logits2d.device)
    indices, weights = _outputs(out_shape, out_dtype, logits2d.device)
    block_a = _tile_block(width)
    blocks_a = triton.cdiv(num_tokens, block_a)
    _sigmoid_bias_segmax_kernel[(blocks_a,)](
        logits2d, bias, scores, scores, num_tokens,
        NUM_EXPERTS=num_experts, WIDTH=width, BLOCK_T=block_a, SEG_W=_SEG_W,
        NO_CHOICE=False, WRITE_SEGMAX=False,
        PREFETCH=blocks_a >= _PREFETCH_MIN_BLOCKS)
    vals, cols = torch.topk(scores, top_k, -1, True, False)
    _fused_sigmoid_topk_bias_kernel[(triton.cdiv(num_tokens, exit_block),)](
        vals, vals, cols, bias, indices.view(-1), weights.view(-1),
        scaling, num_tokens,
        NUM_EXPERTS=num_experts, WIDTH=width, TOPK=top_k, TOPK_POW2=topk_pow2,
        CAND_TILE=topk_pow2, BLOCK_T=exit_block, SUB=_EXIT_SUB,
        SMALL=False, DIRECT=True,
        RENORMALIZE=bool(renormalize and top_k > 1),
        APPLY_SCALING=scaling != 1.0)
    return indices, weights


def _two_stage_fwd(logits2d, bias, top_k, renormalize, scaling, out_dtype,
                   out_shape, gather_block=_GATHER_BLOCK_T):
    """Triton narrows to ``top_k * _SEG_W`` candidates, ``torch.topk`` selects."""
    num_tokens, num_experts = logits2d.shape
    width = _padded_width(num_experts)
    topk_pow2 = triton.next_power_of_2(top_k)
    cand_w = top_k * _SEG_W
    cand_tile = topk_pow2 * _SEG_W
    no_choice = num_tokens >= _NO_CHOICE_MIN_TOKENS

    segmax = torch.empty((num_tokens, width // _SEG_W), dtype=torch.float32,
                         device=logits2d.device)
    # Without the score matrix the gather kernel reads the logits again and never
    # touches ``scores``, so the small segment-max buffer doubles as its pointer.
    if no_choice:
        scores, gather_src = segmax, logits2d
    else:
        scores = torch.empty((num_tokens, width), dtype=torch.float32,
                             device=logits2d.device)
        gather_src = scores
    cand = torch.empty((num_tokens, cand_w), dtype=torch.float32,
                       device=logits2d.device)
    colmap = torch.empty((num_tokens, cand_tile), dtype=torch.int32,
                         device=logits2d.device)
    indices, weights = _outputs(out_shape, out_dtype, logits2d.device)

    block_a = _tile_block(width)
    block_g = (gather_block if gather_block * width <= _UB_TILE_ELEMS
               else block_a)
    blocks_a = triton.cdiv(num_tokens, block_a)
    _sigmoid_bias_segmax_kernel[(blocks_a,)](
        logits2d, bias, scores, segmax, num_tokens,
        NUM_EXPERTS=num_experts, WIDTH=width, BLOCK_T=block_a, SEG_W=_SEG_W,
        NO_CHOICE=no_choice, WRITE_SEGMAX=True,
        PREFETCH=blocks_a >= _PREFETCH_MIN_BLOCKS)
    _, seg_ids = torch.topk(segmax, top_k, -1, True, False)
    _gather_segments_kernel[(triton.cdiv(num_tokens, block_g),)](
        gather_src, bias, seg_ids, cand, colmap, num_tokens,
        NUM_EXPERTS=num_experts, WIDTH=width, BLOCK_T=block_g,
        TOPK=top_k, TOPK_POW2=topk_pow2, SEG_W=_SEG_W, NO_CHOICE=no_choice)
    vals, loc = torch.topk(cand, top_k, -1, True, False)
    _fused_sigmoid_topk_bias_kernel[(triton.cdiv(num_tokens, _EXIT_BLOCK_T),)](
        vals, loc, colmap, bias, indices.view(-1), weights.view(-1),
        scaling, num_tokens,
        NUM_EXPERTS=num_experts, WIDTH=width, TOPK=top_k, TOPK_POW2=topk_pow2,
        CAND_TILE=cand_tile, BLOCK_T=_EXIT_BLOCK_T, SUB=_EXIT_SUB,
        SMALL=False, DIRECT=False,
        RENORMALIZE=bool(renormalize and top_k > 1),
        APPLY_SCALING=scaling != 1.0)
    return indices, weights


def fused_sigmoid_topk_bias_impl(
    logits: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    out_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``sigmoid + bias + top-k + gather + renorm + scale`` on A2.

    This wrapper implements only the ``num_expert_group == 1`` gate.
    """
    if logits.dtype not in _LOGIT_DTYPES:
        raise TypeError(
            f"Triton router supports float32/bfloat16/float16 logits, got {logits.dtype}"
        )
    out_dtype = logits.dtype if out_dtype is None else out_dtype
    orig_shape = logits.shape
    num_experts = orig_shape[-1]
    logits2d = logits.reshape(-1, num_experts)
    if not logits2d.is_contiguous():
        logits2d = logits2d.contiguous()
    bias = correction_bias.reshape(-1)
    if bias.dtype != torch.float32:
        bias = bias.float()
    if not bias.is_contiguous():
        bias = bias.contiguous()
    scaling = float(routed_scaling_factor)
    out_shape = orig_shape[:-1] + (top_k,)
    num_tokens = logits2d.shape[0]
    if num_tokens == 0:
        return _outputs(out_shape, out_dtype, logits.device)
    route, block = _CANDIDATES[
        _select_route(num_tokens, num_experts, top_k, logits2d.dtype)]
    args = (logits2d, bias, top_k, renormalize, scaling, out_dtype, out_shape)
    if route == "small":
        return _small_fwd(*args, block_t=block)
    if route == "scores":
        return _scores_fwd(*args, exit_block=block)
    return _two_stage_fwd(*args, gather_block=block)
