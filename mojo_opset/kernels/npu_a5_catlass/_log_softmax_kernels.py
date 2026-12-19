"""Batch-invariant ``log_softmax`` device kernels, ported from the CATLASS example.

Every row is owned by a single AIV core and reduced in an order fixed at compile
time, so the result does not depend on how rows are grouped into batches. This
module requires the CATLASS Python toolchain and is imported on first compile
only.

Differences from the example: the ``half_to_float`` output branch is dropped
because the Mojo API keeps the input dtype; everything else is a direct port.
"""

import catlass.tla as tla

from ._log_softmax_tiling import BWD_F32_CHUNK
from ._log_softmax_tiling import BWD_F32_GROUPS
from ._log_softmax_tiling import BWD_HALF_CHUNK
from ._log_softmax_tiling import FWD_F32_CHUNK
from ._log_softmax_tiling import FWD_F32_GROUPS
from ._log_softmax_tiling import FWD_HALF_CHUNK
from ._log_softmax_tiling import LANES
from ._log_softmax_tiling import NEG_INF_FLOOR


# ========================== row-scan primitives (@tla.jit) ==========================
# Shared by the batched and streaming paths: batching passes (r=row in group,
# c=chunk); streaming passes (r=0, c=chunk index).
@tla.jit
def fmax(x_ub, r, c, acc):
    """acc = max(acc, x[c]) for chunk ``c``."""
    return tla.max(acc, tla.tile_view(x_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load())


@tla.jit
def fsumexp(x_ub, r, c, acc, m_b):
    """acc += exp(x[c] - m_b): accumulate exp after subtracting the row max."""
    return acc + tla.exp(tla.tile_view(x_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load() - m_b)


@tla.jit
def fsub(x_ub, y_ub, r, c, m_b, ls):
    """y[c] = x[c] - m_b - ls: write the log-softmax row."""
    tla.tile_view(y_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).store(
        tla.tile_view(x_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load() - m_b - ls
    )


@tla.jit
def bsumg(g_ub, r, c, acc):
    """acc += g[c]: accumulate the incoming gradient row."""
    return acc + tla.tile_view(g_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load()


@tla.jit
def bsub(y_ub, g_ub, o_ub, r, c, dot_b):
    """o[c] = g[c] - exp(y[c]) * dot_b: write the input gradient row."""
    tla.tile_view(o_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).store(
        tla.tile_view(g_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load()
        - tla.exp(tla.tile_view(y_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load()) * dot_b
    )


# ==================== half-precision packed widen / narrow ====================
# CastParams exposes the three cast knobs: register slot, saturation, rounding.
CParams = tla.params.CastParams
SLOT = tla.params.RegSlot  # even (ZERO) / odd (ONE) half of a packed register
NOSAT = tla.params.SatMode.NOSAT  # keep IEEE inf/NaN behaviour
RMODE = tla.params.RoundMode
# Widen f16/bf16 -> f32 (lossless): W0 fills even lanes, W1 fills odd lanes.
W0 = CParams(reg_slot=SLOT.ZERO)
W1 = CParams(reg_slot=SLOT.ONE)
# Narrow f32 -> f16/bf16 (lossy): round to nearest even in each half.
N0 = CParams(reg_slot=SLOT.ZERO, sat_mode=NOSAT, round_mode=RMODE.CAST_RINT)
N1 = CParams(reg_slot=SLOT.ONE, sat_mode=NOSAT, round_mode=RMODE.CAST_RINT)


@tla.jit
def widen_row(src_ub, dst_ub, j, npk):
    """Widen row ``j``: npk packed 128-half slices -> even/odd f32 lanes (j, 2k)/(j, 2k+1)."""
    for k in tla.range_constexpr(0, npk, 1):
        v = tla.tile_view(src_ub, tla.make_shape(1, 128), tla.make_coord(j, k)).load()
        tla.tile_view(dst_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k)).store(v.to(tla.Float32, W0))
        tla.tile_view(dst_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k + 1)).store(v.to(tla.Float32, W1))


@tla.jit
def narrow_row(src_ub, dst_ub, j, npk, dt):
    """Narrow row ``j``: f32 (j, 2k)/(j, 2k+1) -> packed half slice (j, k)."""
    for k in tla.range_constexpr(0, npk, 1):
        lo = tla.tile_view(src_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k)).load()
        hi = tla.tile_view(src_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k + 1)).load()
        tla.tile_view(dst_ub, tla.make_shape(1, 128), tla.make_coord(j, k)).store(lo.to(dt, N0) + hi.to(dt, N1))


@tla.jit
def fwd_scan_ub(x_ub, y_ub, j, nc):
    """Three-pass row scan for row ``j``: max -> sum(exp) -> write.

    Args:
        x_ub, y_ub: ``(g, n_cols)`` input/output tiles.
        j: row index inside the group.
        nc: chunk count (``n_cols // LANES``); pass an int to unroll narrow rows
            and a ``Numeric`` value for wide rows where unrolling would overflow
            the vector register stack.
    """
    unroll = tla.const_expr(isinstance(nc, int))
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    m_vec = tla.full(-float("inf"), dtype=tla.Float32)
    if tla.const_expr(unroll):
        for c1 in tla.range_constexpr(0, nc, 1):
            m_vec = fmax(x_ub, j, c1, m_vec)
    else:
        for c1 in tla.range(0, nc, 1):
            m_vec = fmax(x_ub, j, c1, m_vec)
    # Reduce the 64 lanes to one scalar: the row maximum.
    m_b = tla.full(m_vec.reduce(tla.ReductionOp.MAX, mask=mask), dtype=tla.Float32)
    s_vec = tla.full(0.0, dtype=tla.Float32)
    if tla.const_expr(unroll):
        for c2 in tla.range_constexpr(0, nc, 1):
            s_vec = fsumexp(x_ub, j, c2, s_vec, m_b)
    else:
        for c2 in tla.range(0, nc, 1):
            s_vec = fsumexp(x_ub, j, c2, s_vec, m_b)
    ls = tla.log(tla.full(s_vec.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32))
    if tla.const_expr(unroll):
        for c3 in tla.range_constexpr(0, nc, 1):
            fsub(x_ub, y_ub, j, c3, m_b, ls)
    else:
        for c3 in tla.range(0, nc, 1):
            fsub(x_ub, y_ub, j, c3, m_b, ls)


@tla.jit
def bwd_scan_ub(y_ub, g_ub, o_ub, j, nc):
    """Two-pass row scan for row ``j``: sum(g) -> grad = g - exp(y) * sum(g)."""
    unroll = tla.const_expr(isinstance(nc, int))
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    d_vec = tla.full(0.0, dtype=tla.Float32)
    if tla.const_expr(unroll):
        for c1 in tla.range_constexpr(0, nc, 1):
            d_vec = bsumg(g_ub, j, c1, d_vec)
    else:
        for c1 in tla.range(0, nc, 1):
            d_vec = bsumg(g_ub, j, c1, d_vec)
    dot_b = tla.full(d_vec.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32)
    if tla.const_expr(unroll):
        for c2 in tla.range_constexpr(0, nc, 1):
            bsub(y_ub, g_ub, o_ub, j, c2, dot_b)
    else:
        for c2 in tla.range(0, nc, 1):
            bsub(y_ub, g_ub, o_ub, j, c2, dot_b)


class FwdBatch:
    """Forward kernel for rows that fit UB: full groups of ``g`` rows (g=1 is one row)
    plus a per-row remainder. ``g > 1`` unrolls the chunk loop; ``g = 1`` keeps it
    dynamic. Half precision widens to f32 in-core and narrows on write-out.
    """

    def __init__(self, n_cols: int, g: int, dt):
        self.n_cols = n_cols
        self.g = g
        self.gn = g * n_cols  # pre-multiplied so tile coords avoid attribute arithmetic
        self.n_chunks = n_cols // LANES
        self.dt = dt
        self.half = dt is not tla.Float32
        self.n_packed = n_cols // 128

    @tla.kernel
    def kernel(self, x_mem, y_mem):
        n_cols = self.n_cols
        g = self.g
        gn = self.gn
        n_chunks = self.n_chunks
        half = self.half
        dt = self.dt
        n_packed = self.n_packed
        n_rows = x_mem.origin_shape[0]
        n_full = n_rows // g
        rem = n_rows % g
        r_base = n_full * g
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        g_dyn = tla.as_numeric(g)
        nc_dyn = tla.as_numeric(n_chunks)
        rem_dyn = tla.as_numeric(rem)
        in_ptr = tla.allocate(gn, dt, tla.AddressSpace.ub, 256)
        out_ptr = tla.allocate(gn, dt, tla.AddressSpace.ub, 256)
        if tla.const_expr(half):
            x32_ptr = tla.allocate(gn, tla.Float32, tla.AddressSpace.ub, 256)
            y32_ptr = tla.allocate(gn, tla.Float32, tla.AddressSpace.ub, 256)
        if tla.const_expr(g > 1):
            ncl = n_chunks  # int -> unrolled loop
        else:
            ncl = nc_dyn  # Numeric -> loop preserved at runtime

        with tla.vector():
            tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))

        # ---- Full groups: g rows per tile (g=1 is one row) ----
        for grp in tla.range(pid, n_full, nb):
            # Tile height is the unit: (grp, 0) locates group grp; with g=1 it is row grp.
            x_gm = tla.tile_view(x_mem, tla.make_shape(g, n_cols), tla.make_coord(grp, 0))
            y_gm = tla.tile_view(y_mem, tla.make_shape(g, n_cols), tla.make_coord(grp, 0))
            xh_ub = tla.make_tensor_like(in_ptr, x_gm, tla.arch.RowMajor)
            if tla.const_expr(half):
                x_ub = tla.make_tensor_like(x32_ptr, x_gm, tla.arch.RowMajor)
                y_ub = tla.make_tensor_like(y32_ptr, y_gm, tla.arch.RowMajor)
                yh_ub = tla.make_tensor_like(out_ptr, y_gm, tla.arch.RowMajor)
            else:
                x_ub = xh_ub
                yh_ub = tla.make_tensor_like(out_ptr, y_gm, tla.arch.RowMajor)
                y_ub = yh_ub
            with tla.vector():
                tla.copy(xh_ub, x_gm)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):  # packed widen: n_packed 128-wide slices -> even/odd f32
                    with tla.vec.func(mode="simd"):
                        for j in tla.range(0, g_dyn, 1):
                            widen_row(xh_ub, x_ub, j, n_packed)
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    for j in tla.range(0, g_dyn, 1):
                        fwd_scan_ub(x_ub, y_ub, j, ncl)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):
                    with tla.vec.func(mode="simd"):
                        for j in tla.range(0, g_dyn, 1):
                            narrow_row(y_ub, yh_ub, j, n_packed, dt)
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(y_gm, yh_ub)
                tla.pipe_barrier(tla.pipes.ALL)

        # ---- Remainder rows: one (1, n_cols) tile each, spread over the cores ----
        for qr in tla.range(pid, rem_dyn, nb):
            x_gm_r = tla.tile_view(x_mem, tla.make_shape(1, n_cols), tla.make_coord(r_base + qr, 0))
            y_gm_r = tla.tile_view(y_mem, tla.make_shape(1, n_cols), tla.make_coord(r_base + qr, 0))
            xh_ub_r = tla.make_tensor_like(in_ptr, x_gm_r, tla.arch.RowMajor)
            if tla.const_expr(half):
                x_ub_r = tla.make_tensor_like(x32_ptr, x_gm_r, tla.arch.RowMajor)
                y_ub_r = tla.make_tensor_like(y32_ptr, y_gm_r, tla.arch.RowMajor)
                yh_ub_r = tla.make_tensor_like(out_ptr, y_gm_r, tla.arch.RowMajor)
            else:
                x_ub_r = xh_ub_r
                yh_ub_r = tla.make_tensor_like(out_ptr, y_gm_r, tla.arch.RowMajor)
                y_ub_r = yh_ub_r
            with tla.vector():
                tla.copy(xh_ub_r, x_gm_r)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):
                    with tla.vec.func(mode="simd"):
                        widen_row(xh_ub_r, x_ub_r, 0, n_packed)
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    fwd_scan_ub(x_ub_r, y_ub_r, 0, nc_dyn)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):
                    with tla.vec.func(mode="simd"):
                        narrow_row(y_ub_r, yh_ub_r, 0, n_packed, dt)
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(y_gm_r, yh_ub_r)
                tla.pipe_barrier(tla.pipes.ALL)


class BwdBatch:
    """Backward kernel (batched): half precision reuses input buffers -> 12 B/element."""

    def __init__(self, n_cols: int, g: int, dt):
        self.n_cols = n_cols
        self.g = g
        self.gn = g * n_cols
        self.n_chunks = n_cols // LANES
        self.dt = dt
        self.half = dt is not tla.Float32
        self.n_packed = n_cols // 128

    @tla.kernel
    def kernel(self, y_mem, g_mem, out_mem):
        n_cols = self.n_cols
        g = self.g
        gn = self.gn
        n_chunks = self.n_chunks
        n_rows = y_mem.origin_shape[0]
        n_full = n_rows // g
        rem = n_rows % g
        r_base = n_full * g
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        g_dyn = tla.as_numeric(g)
        nc_dyn = tla.as_numeric(n_chunks)
        rem_dyn = tla.as_numeric(rem)
        half = self.half
        dt = self.dt
        n_packed = self.n_packed
        yc_ptr = tla.allocate(gn, dt, tla.AddressSpace.ub, 256)
        gc_ptr = tla.allocate(gn, dt, tla.AddressSpace.ub, 256)
        if tla.const_expr(half):
            y32_ptr = tla.allocate(gn, tla.Float32, tla.AddressSpace.ub, 256)
            g32_ptr = tla.allocate(gn, tla.Float32, tla.AddressSpace.ub, 256)
        if tla.const_expr(g > 1):
            ncl = n_chunks
        else:
            ncl = nc_dyn

        with tla.vector():
            tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))

        # ---- Full groups ----
        for grp in tla.range(pid, n_full, nb):
            y_gm = tla.tile_view(y_mem, tla.make_shape(g, n_cols), tla.make_coord(grp, 0))
            g_gm = tla.tile_view(g_mem, tla.make_shape(g, n_cols), tla.make_coord(grp, 0))
            o_gm = tla.tile_view(out_mem, tla.make_shape(g, n_cols), tla.make_coord(grp, 0))
            yh_ub = tla.make_tensor_like(yc_ptr, y_gm, tla.arch.RowMajor)
            gh_ub = tla.make_tensor_like(gc_ptr, g_gm, tla.arch.RowMajor)
            if tla.const_expr(half):
                y_ub = tla.make_tensor_like(y32_ptr, y_gm, tla.arch.RowMajor)
                g_ub = tla.make_tensor_like(g32_ptr, g_gm, tla.arch.RowMajor)
                o_ub = g_ub  # in place: grad overwrites the g32 workspace
                oh_ub = yh_ub  # reuse the half-precision y input buffer for output
            else:
                y_ub, g_ub = yh_ub, gh_ub
                o_ub = gh_ub
                oh_ub = gh_ub
            with tla.vector():
                tla.copy(yh_ub, y_gm)
                tla.copy(gh_ub, g_gm)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):  # widen both inputs
                    with tla.vec.func(mode="simd"):
                        for j in tla.range(0, g_dyn, 1):
                            widen_row(yh_ub, y_ub, j, n_packed)
                            widen_row(gh_ub, g_ub, j, n_packed)
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    for j in tla.range(0, g_dyn, 1):
                        bwd_scan_ub(y_ub, g_ub, o_ub, j, ncl)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):  # narrow the gradient
                    with tla.vec.func(mode="simd"):
                        for j in tla.range(0, g_dyn, 1):
                            narrow_row(o_ub, oh_ub, j, n_packed, dt)
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(o_gm, oh_ub)
                tla.pipe_barrier(tla.pipes.ALL)

        # ---- Remainder rows ----
        for wr in tla.range(pid, rem_dyn, nb):
            y_gm_r = tla.tile_view(y_mem, tla.make_shape(1, n_cols), tla.make_coord(r_base + wr, 0))
            g_gm_r = tla.tile_view(g_mem, tla.make_shape(1, n_cols), tla.make_coord(r_base + wr, 0))
            o_gm_r = tla.tile_view(out_mem, tla.make_shape(1, n_cols), tla.make_coord(r_base + wr, 0))
            yh_ub_r = tla.make_tensor_like(yc_ptr, y_gm_r, tla.arch.RowMajor)
            gh_ub_r = tla.make_tensor_like(gc_ptr, g_gm_r, tla.arch.RowMajor)
            if tla.const_expr(half):
                y_ub_r = tla.make_tensor_like(y32_ptr, y_gm_r, tla.arch.RowMajor)
                g_ub_r = tla.make_tensor_like(g32_ptr, g_gm_r, tla.arch.RowMajor)
                o_ub_r = g_ub_r
                oh_ub_r = yh_ub_r
            else:
                y_ub_r, g_ub_r = yh_ub_r, gh_ub_r
                o_ub_r = gh_ub_r
                oh_ub_r = gh_ub_r
            with tla.vector():
                tla.copy(yh_ub_r, y_gm_r)
                tla.copy(gh_ub_r, g_gm_r)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):
                    with tla.vec.func(mode="simd"):
                        widen_row(yh_ub_r, y_ub_r, 0, n_packed)
                        widen_row(gh_ub_r, g_ub_r, 0, n_packed)
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    bwd_scan_ub(y_ub_r, g_ub_r, o_ub_r, 0, nc_dyn)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):
                    with tla.vec.func(mode="simd"):
                        narrow_row(o_ub_r, oh_ub_r, 0, n_packed, dt)
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(o_gm_r, oh_ub_r)
                tla.pipe_barrier(tla.pipes.ALL)


# ==================== Streaming path (n_cols > whole-row limit) ====================
# A row wider than UB is read twice from GM:
#   pass A: fold each slice into the row max / sum(exp) state (see lse_acc)
#   pass B: re-read and write y = x - max - log(sum(exp)) slice by slice
# Tail slices differ from full slices only in group count and share one
# range_constexpr loop; offsets/lengths are chosen by const_expr at compile time.


@tla.jit
def lse_acc(buf, nc, cmt, cst):
    """Fold this slice into the row state cmt (max) / cst (sum(exp), 64-lane tile)."""
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    amv = tla.full(-float("inf"), dtype=tla.Float32)
    for j1 in tla.range(0, nc, 1):
        amv = fmax(buf, 0, j1, amv)
    m_old = cmt.load()
    m_new = tla.max(m_old, tla.full(amv.reduce(tla.ReductionOp.MAX, mask=mask), dtype=tla.Float32))
    asv = tla.full(0.0, dtype=tla.Float32)
    for j2 in tla.range(0, nc, 1):
        asv = fsumexp(buf, 0, j2, asv, m_new)
    # Rescale the running sum by exp(m_old - m_new) before adding this slice.
    new_s = cst.load() * tla.exp(m_old - m_new) + tla.full(
        asv.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32
    )
    cst.store(new_s)
    cmt.store(m_new)


@tla.jit
def sub_write(buf, obuf, nc, cmt, cst):
    """Streaming forward pass B for one slice: y = x - m - lse group by group."""
    m = cmt.load()
    lse = cst.load()
    for j in tla.range(0, nc, 1):
        fsub(buf, obuf, 0, j, m, lse)


@tla.jit
def dot_acc(gbuf, nc, cdt):
    """Streaming backward pass A for one slice: accumulate sum(g) into cdt."""
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    b1v = tla.full(0.0, dtype=tla.Float32)
    for j in tla.range(0, nc, 1):
        b1v = bsumg(gbuf, 0, j, b1v)
    cdt.store(cdt.load() + tla.full(b1v.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32))


@tla.jit
def bwd_write(ybuf, gbuf, obuf, nc, cdt):
    """Streaming backward pass B for one slice: grad = g - exp(y) * sum(g)."""
    d = cdt.load()
    for j in tla.range(0, nc, 1):
        bsub(ybuf, gbuf, obuf, 0, j, d)


@tla.jit
def row_tile(ptr, x_mem, r, w):
    """Build a row tile from UB pointer ``ptr`` using a (1, w) GM view as template."""
    gm_view = tla.tile_view(x_mem, tla.make_shape(1, w), tla.make_coord(r, 0))
    return tla.make_tensor_like(ptr, gm_view, tla.arch.RowMajor)


class StreamBase:
    """Streaming slice geometry: split n_cols into full slices plus one tail."""

    def __init__(self, n_cols: int, inner: int):
        self.full_chunks = (n_cols // LANES) // inner
        self.tail_groups = (n_cols // LANES) % inner
        self.tail_elems = self.tail_groups * LANES
        self.has_tail = 1 if self.tail_groups > 0 else 0


class FwdStream(StreamBase):
    """Online logsumexp with a double-buffered software pipeline: copy of slice k+1
    is issued to MTE2 before computing slice k on VECTOR.
    """

    def __init__(self, n_cols: int):
        super().__init__(n_cols, FWD_F32_GROUPS)

    @tla.kernel
    def kernel(self, x_mem, y_mem):
        full_chunks = self.full_chunks
        tail_elems = self.tail_elems
        has_tail = self.has_tail
        n_rows = x_mem.origin_shape[0]
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        nf_dyn = tla.as_numeric(FWD_F32_GROUPS)
        nt_dyn = tla.as_numeric(self.tail_groups)
        c0_ptr = tla.allocate(FWD_F32_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        c1_ptr = tla.allocate(FWD_F32_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        cm_ptr = tla.allocate(LANES, tla.Float32, tla.AddressSpace.ub, 256)
        cs_ptr = tla.allocate(LANES, tla.Float32, tla.AddressSpace.ub, 256)
        total = full_chunks + has_tail  # total slices (full plus optional tail)
        for r in tla.range(pid, n_rows, nb):
            c0 = row_tile(c0_ptr, x_mem, r, FWD_F32_CHUNK)
            c1 = row_tile(c1_ptr, x_mem, r, FWD_F32_CHUNK)
            cmt = tla.tile_view(
                row_tile(cm_ptr, x_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            cst = tla.tile_view(
                row_tile(cs_ptr, x_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            with tla.vector():
                # ---- pass A: online logsumexp (double-buffered software pipeline) ----
                with tla.vec.func(mode="simd"):
                    cmt.store(tla.full(NEG_INF_FLOOR, dtype=tla.Float32))
                    cst.store(tla.full(0.0, dtype=tla.Float32))
                tla.pipe_barrier(tla.pipes.ALL)
                # Pre-fill slice 0.
                tla.copy(
                    tla.tile_view(c0, tla.make_shape(1, FWD_F32_CHUNK), tla.make_coord(0, 0)),
                    tla.tile_view(x_mem, tla.make_shape(1, FWD_F32_CHUNK), tla.make_coord(r, 0)),
                )
                tla.pipe_barrier(tla.pipes.ALL)  # wait for DMA 0
                # Pipeline: issue copy(k+1) -> compute(k) -> barrier.
                for k1 in tla.range_constexpr(0, total, 1):
                    buf = k1 % 2
                    ob = 1 - buf
                    ng = nf_dyn if tla.const_expr(k1 < full_chunks) else nt_dyn
                    # (1) Issue DMA for slice k1+1 into the other buffer.
                    #     Tail slices use tail_elems so the last row never reads
                    #     past the tensor allocation.
                    if tla.const_expr(k1 + 1 < total):
                        kf_n = (k1 + 1) if tla.const_expr(k1 + 1 < full_chunks) else full_chunks
                        el_n = FWD_F32_CHUNK if tla.const_expr(k1 + 1 < full_chunks) else tail_elems
                        if tla.const_expr(ob == 0):
                            tla.copy(
                                tla.tile_view(
                                    c0,
                                    tla.make_shape(1, el_n),
                                    tla.make_coord(0, 0),
                                ),
                                tla.tile_view(
                                    x_mem,
                                    tla.make_shape(1, FWD_F32_CHUNK),
                                    tla.make_coord(r, kf_n),
                                ),
                            )
                        else:
                            tla.copy(
                                tla.tile_view(
                                    c1,
                                    tla.make_shape(1, el_n),
                                    tla.make_coord(0, 0),
                                ),
                                tla.tile_view(
                                    x_mem,
                                    tla.make_shape(1, FWD_F32_CHUNK),
                                    tla.make_coord(r, kf_n),
                                ),
                            )
                    # (2) Compute slice k1 (its data landed before the previous barrier).
                    if tla.const_expr(buf == 0):
                        with tla.vec.func(mode="simd"):
                            lse_acc(c0, ng, cmt, cst)
                    else:
                        with tla.vec.func(mode="simd"):
                            lse_acc(c1, ng, cmt, cst)
                    # (3) Barrier: wait for compute(k1) and DMA(k1+1).
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    cst.store(tla.log(cst.load()))
                tla.pipe_barrier(tla.pipes.ALL)
                # ---- pass B: write out (serial, read into c0 and write from c1) ----
                for k2 in tla.range_constexpr(0, total, 1):
                    kf2 = k2 if tla.const_expr(k2 < full_chunks) else full_chunks
                    el2 = FWD_F32_CHUNK if tla.const_expr(k2 < full_chunks) else tail_elems
                    ng2 = nf_dyn if tla.const_expr(k2 < full_chunks) else nt_dyn
                    tla.copy(
                        tla.tile_view(c0, tla.make_shape(1, el2), tla.make_coord(0, 0)),
                        tla.tile_view(
                            x_mem,
                            tla.make_shape(1, FWD_F32_CHUNK),
                            tla.make_coord(r, kf2),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        sub_write(c0, c1, ng2, cmt, cst)
                    tla.pipe_barrier(tla.pipes.ALL)
                    y_tile = row_tile(c1_ptr, y_mem, r, FWD_F32_CHUNK)
                    tla.copy(
                        tla.tile_view(
                            y_mem,
                            tla.make_shape(1, FWD_F32_CHUNK),
                            tla.make_coord(r, kf2),
                        ),
                        tla.tile_view(y_tile, tla.make_shape(1, el2), tla.make_coord(0, 0)),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.pipe_barrier(tla.pipes.ALL)


class FwdStreamH:
    """Streaming half-precision forward: GM slices in f16/bf16, widened to f32 in
    the slice, scanned, and narrowed on write-out.
    """

    def __init__(self, n_cols: int, dt):
        self.full = n_cols // FWD_HALF_CHUNK
        self.tail = n_cols % FWD_HALF_CHUNK
        self.has_tail = 1 if self.tail else 0
        self.dt = dt

    @tla.kernel
    def kernel(self, x_mem, y_mem):
        full = self.full
        tail = self.tail
        has_tail = self.has_tail
        dt = self.dt
        n_rows = x_mem.origin_shape[0]
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        chunk_h_ptr = tla.allocate(FWD_HALF_CHUNK, dt, tla.AddressSpace.ub, 256)
        chunk_ptr = tla.allocate(FWD_HALF_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        out32_ptr = tla.allocate(FWD_HALF_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        out_h_ptr = chunk_h_ptr  # placeholder; the non-h2f branch reuses the input buffer
        cm_ptr = tla.allocate(LANES, tla.Float32, tla.AddressSpace.ub, 256)  # row max state
        cs_ptr = tla.allocate(LANES, tla.Float32, tla.AddressSpace.ub, 256)  # row sum(exp) state
        with tla.vector():
            tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        for r in tla.range(pid, n_rows, nb):
            chunk_h = row_tile(chunk_h_ptr, x_mem, r, FWD_HALF_CHUNK)
            chunk = row_tile(chunk_ptr, x_mem, r, FWD_HALF_CHUNK)
            outb = row_tile(out32_ptr, y_mem, r, FWD_HALF_CHUNK)
            out_h = row_tile(out_h_ptr, y_mem, r, FWD_HALF_CHUNK)
            cmt = tla.tile_view(
                row_tile(cm_ptr, x_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            cst = tla.tile_view(
                row_tile(cs_ptr, x_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            with tla.vector():
                # ---- pass A: online logsumexp ----
                with tla.vec.func(mode="simd"):
                    cmt.store(tla.full(NEG_INF_FLOOR, dtype=tla.Float32))
                    cst.store(tla.full(0.0, dtype=tla.Float32))
                tla.pipe_barrier(tla.pipes.ALL)
                for k1 in tla.range_constexpr(0, full + has_tail, 1):
                    kf = k1 if tla.const_expr(k1 < full) else full
                    el = FWD_HALF_CHUNK if tla.const_expr(k1 < full) else tail
                    npk = FWD_HALF_CHUNK // 128 if tla.const_expr(k1 < full) else tail // 128
                    ng = tla.as_numeric(el // 64)
                    tla.copy(
                        tla.tile_view(chunk_h, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            x_mem,
                            tla.make_shape(1, FWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        widen_row(chunk_h, chunk, 0, npk)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        lse_acc(chunk, ng, cmt, cst)
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    cst.store(tla.log(cst.load()))
                tla.pipe_barrier(tla.pipes.ALL)
                # ---- pass B: write out ----
                for k2 in tla.range_constexpr(0, full + has_tail, 1):
                    kf = k2 if tla.const_expr(k2 < full) else full
                    el = FWD_HALF_CHUNK if tla.const_expr(k2 < full) else tail
                    npk = FWD_HALF_CHUNK // 128 if tla.const_expr(k2 < full) else tail // 128
                    ng = tla.as_numeric(el // 64)
                    tla.copy(
                        tla.tile_view(chunk_h, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            x_mem,
                            tla.make_shape(1, FWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        widen_row(chunk_h, chunk, 0, npk)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        sub_write(chunk, outb, ng, cmt, cst)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        narrow_row(outb, out_h, 0, npk, dt)
                    tla.pipe_barrier(tla.pipes.ALL)
                    tla.copy(
                        tla.tile_view(
                            y_mem,
                            tla.make_shape(1, FWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                        tla.tile_view(out_h, tla.make_shape(1, el), tla.make_coord(0, 0)),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.pipe_barrier(tla.pipes.ALL)


class BwdStream(StreamBase):
    """Streaming f32 backward: two passes (sum(g) across slices -> re-read and write)."""

    def __init__(self, n_cols: int):
        super().__init__(n_cols, BWD_F32_GROUPS)

    @tla.kernel
    def kernel(self, y_mem, g_mem, out_mem):
        full_chunks = self.full_chunks
        tail_elems = self.tail_elems
        has_tail = self.has_tail
        n_rows = y_mem.origin_shape[0]
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        nf_dyn = tla.as_numeric(BWD_F32_GROUPS)
        nt_dyn = tla.as_numeric(self.tail_groups)
        yc_ptr = tla.allocate(BWD_F32_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        gc_ptr = tla.allocate(BWD_F32_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        oc_ptr = tla.allocate(BWD_F32_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        cd_ptr = tla.allocate(LANES, tla.Float32, tla.AddressSpace.ub, 256)  # row sum(g) state
        for r in tla.range(pid, n_rows, nb):
            yc = row_tile(yc_ptr, y_mem, r, BWD_F32_CHUNK)
            gc = row_tile(gc_ptr, g_mem, r, BWD_F32_CHUNK)
            oc = row_tile(oc_ptr, out_mem, r, BWD_F32_CHUNK)
            cdt = tla.tile_view(
                row_tile(cd_ptr, y_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            with tla.vector():
                # ---- pass A: sum(g) ----
                with tla.vec.func(mode="simd"):
                    cdt.store(tla.full(0.0, dtype=tla.Float32))
                tla.pipe_barrier(tla.pipes.ALL)
                for k1 in tla.range_constexpr(0, full_chunks + has_tail, 1):
                    kf = k1 if tla.const_expr(k1 < full_chunks) else full_chunks
                    el = BWD_F32_CHUNK if tla.const_expr(k1 < full_chunks) else tail_elems
                    ng = nf_dyn if tla.const_expr(k1 < full_chunks) else nt_dyn
                    tla.copy(
                        tla.tile_view(gc, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            g_mem,
                            tla.make_shape(1, BWD_F32_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        dot_acc(gc, ng, cdt)
                    tla.pipe_barrier(tla.pipes.ALL)
                # ---- pass B: write the gradient ----
                for k2 in tla.range_constexpr(0, full_chunks + has_tail, 1):
                    kf = k2 if tla.const_expr(k2 < full_chunks) else full_chunks
                    el = BWD_F32_CHUNK if tla.const_expr(k2 < full_chunks) else tail_elems
                    ng = nf_dyn if tla.const_expr(k2 < full_chunks) else nt_dyn
                    tla.copy(
                        tla.tile_view(yc, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            y_mem,
                            tla.make_shape(1, BWD_F32_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.copy(
                        tla.tile_view(gc, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            g_mem,
                            tla.make_shape(1, BWD_F32_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        bwd_write(yc, gc, oc, ng, cdt)
                    tla.pipe_barrier(tla.pipes.ALL)
                    tla.copy(
                        tla.tile_view(
                            out_mem,
                            tla.make_shape(1, BWD_F32_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                        tla.tile_view(oc, tla.make_shape(1, el), tla.make_coord(0, 0)),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.pipe_barrier(tla.pipes.ALL)


class BwdStreamH:
    """Streaming half-precision backward: widen in-core, scan in f32, narrow on write."""

    def __init__(self, n_cols: int, dt):
        self.full = n_cols // BWD_HALF_CHUNK
        self.tail = n_cols % BWD_HALF_CHUNK
        self.has_tail = 1 if self.tail else 0
        self.dt = dt

    @tla.kernel
    def kernel(self, y_mem, g_mem, out_mem):
        full = self.full
        tail = self.tail
        has_tail = self.has_tail
        dt = self.dt
        n_rows = y_mem.origin_shape[0]
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        yh_ptr = tla.allocate(BWD_HALF_CHUNK, dt, tla.AddressSpace.ub, 256)
        gh_ptr = tla.allocate(BWD_HALF_CHUNK, dt, tla.AddressSpace.ub, 256)
        y32_ptr = tla.allocate(BWD_HALF_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        g32_ptr = tla.allocate(BWD_HALF_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        o32_ptr = tla.allocate(BWD_HALF_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        oh_ptr = tla.allocate(BWD_HALF_CHUNK, dt, tla.AddressSpace.ub, 256)
        cd_ptr = tla.allocate(LANES, tla.Float32, tla.AddressSpace.ub, 256)  # row sum(g) state
        with tla.vector():
            tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        for r in tla.range(pid, n_rows, nb):
            yh = row_tile(yh_ptr, y_mem, r, BWD_HALF_CHUNK)
            gh = row_tile(gh_ptr, g_mem, r, BWD_HALF_CHUNK)
            y32 = row_tile(y32_ptr, y_mem, r, BWD_HALF_CHUNK)
            g32 = row_tile(g32_ptr, g_mem, r, BWD_HALF_CHUNK)
            o32 = row_tile(o32_ptr, out_mem, r, BWD_HALF_CHUNK)
            oh = row_tile(oh_ptr, out_mem, r, BWD_HALF_CHUNK)
            cdt = tla.tile_view(
                row_tile(cd_ptr, y_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            with tla.vector():
                # ---- pass A: sum(g) ----
                with tla.vec.func(mode="simd"):
                    cdt.store(tla.full(0.0, dtype=tla.Float32))
                tla.pipe_barrier(tla.pipes.ALL)
                for k1 in tla.range_constexpr(0, full + has_tail, 1):
                    kf = k1 if tla.const_expr(k1 < full) else full
                    el = BWD_HALF_CHUNK if tla.const_expr(k1 < full) else tail
                    npk = BWD_HALF_CHUNK // 128 if tla.const_expr(k1 < full) else tail // 128
                    ng = tla.as_numeric(el // 64)
                    tla.copy(
                        tla.tile_view(gh, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            g_mem,
                            tla.make_shape(1, BWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        widen_row(gh, g32, 0, npk)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        dot_acc(g32, ng, cdt)
                    tla.pipe_barrier(tla.pipes.ALL)
                # ---- pass B: write the gradient ----
                for k2 in tla.range_constexpr(0, full + has_tail, 1):
                    kf = k2 if tla.const_expr(k2 < full) else full
                    el = BWD_HALF_CHUNK if tla.const_expr(k2 < full) else tail
                    npk = BWD_HALF_CHUNK // 128 if tla.const_expr(k2 < full) else tail // 128
                    ng = tla.as_numeric(el // 64)
                    tla.copy(
                        tla.tile_view(yh, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            y_mem,
                            tla.make_shape(1, BWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.copy(
                        tla.tile_view(gh, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            g_mem,
                            tla.make_shape(1, BWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        widen_row(yh, y32, 0, npk)
                        widen_row(gh, g32, 0, npk)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        bwd_write(y32, g32, o32, ng, cdt)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        narrow_row(o32, oh, 0, npk, dt)
                    tla.pipe_barrier(tla.pipes.ALL)
                    tla.copy(
                        tla.tile_view(
                            out_mem,
                            tla.make_shape(1, BWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                        tla.tile_view(oh, tla.make_shape(1, el), tla.make_coord(0, 0)),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.pipe_barrier(tla.pipes.ALL)
