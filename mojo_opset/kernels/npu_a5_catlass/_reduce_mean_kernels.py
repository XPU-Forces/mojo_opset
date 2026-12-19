"""Batch-invariant ``reduce_mean`` AIV kernel ported from the CATLASS example.

``x[batch, m, n]`` with ``axis in {1, 2}``; the batch axis is never reduced.
Every output element is produced from a single row (``axis == 2``) or a single
batch element (``axis == 1``) with a fixed serial reduction order, so a row
gives bit-identical results whatever batch it is grouped into. ``x`` / ``out``
are bound as 2-D row-major views and only the outermost extent is dynamic, so
each compiled variant serves every row count:

* ``axis == 2`` -> ``x`` is ``[batch * m, n]``, ``out`` is ``[batch * m, 1]``;
  one task stages ``row_tile`` whole rows in UB, accumulates each row in a
  64-lane f32 register, writes the ``row_tile`` scalars into a UB result row and
  flushes them with a single contiguous copy. The rows left over by ``row_tile``
  are handled by a per-row tail loop.
* ``axis == 1`` -> ``x`` is ``[batch * m, n]``, ``out`` is ``[batch, n]``; one
  batch element and one column chunk per pass, 32 input rows per UB tile, and
  the column accumulator lives in UB because every stage needs its own vector
  region.

f32 chunks are 64 lanes (one full register). f16 / bf16 use a 128-element
chunk. Widen the even and odd source lanes with ``RegSlot.ZERO`` and
``RegSlot.ONE``. Accumulate each parity in f32, then recombine the results.
Each narrowing cast writes one parity of a 128-slot register and zeros the
other. Add the two narrowed halves before storing them contiguously.

Axis and precision are specialized at compile time. The dtype of the bound input
tensor controls UB allocations and casts for all three supported dtypes.

Requires the CATLASS Python toolchain, so this module is imported on first use
only.
"""

import catlass.tla as tla


@tla.kernel
def reduce_mean_kernel(
    mem_x: tla.Tensor,
    mem_z: tla.Tensor,
    inv: float,
    tile_or_batch_rows: int,
    full_rows: int,
    axis: tla.Constexpr[int],
    is_lowp: tla.Constexpr[bool],
) -> None:
    dtype = mem_x.ptr.dtype
    align = 256
    if tla.const_expr(is_lowp):
        chunk = 128
    else:
        chunk = 64

    loaded = tla.mutex("x_ub", id=0)
    stored = tla.mutex("z_ub", id=1)

    if tla.const_expr(axis == 2):
        row_tile = tile_or_batch_rows
        row_cap = 16384
        n = mem_x.shape[1]
        rows = mem_x.shape[0]
        ntasks = full_rows // row_tile

        x_ptr = tla.allocate(row_cap, dtype, tla.AddressSpace.ub, align)
        # ``make_tensor_like`` gives the 1-column result tile a 32 B row pitch, so
        # 64 result rows need 2 KiB at the resulting row pitch.
        z_ptr = tla.allocate(chunk * 8, dtype, tla.AddressSpace.ub, align)

        with tla.vector():
            for task in tla.range(tla.arch.block_idx(), ntasks, tla.arch.block_num()):
                base = task * row_tile
                x_gm = tla.get_tile(mem_x, tla.make_coord(base, 0), tla.make_shape(row_tile, n))
                z_gm = tla.get_tile(mem_z, tla.make_coord(base, 0), tla.make_shape(row_tile, 1))
                x_ub = tla.make_tensor_like(x_ptr, x_gm, tla.arch.RowMajor)
                z_ub = tla.make_tensor_like(z_ptr, z_gm, tla.arch.RowMajor)
                loaded.lock(pipe=tla.pipes.MTE2)
                tla.copy(x_ub, x_gm)
                loaded.unlock(pipe=tla.pipes.MTE2)
                loaded.lock(pipe=tla.pipes.VECTOR)
                stored.lock(pipe=tla.pipes.VECTOR)
                for r in tla.range(0, row_tile, 1):
                    with tla.vec.func(mode="simd"):
                        acc = tla.full(0.0, tla.Float32)
                        zero = tla.full(0.0, tla.Float32)
                        for off in tla.range(0, n, chunk):
                            sub = tla.get_tile(x_ub, tla.make_coord(r, off), tla.make_shape(1, chunk))
                            if tla.const_expr(is_lowp):
                                rest = n - off
                                even, _ = tla.update_mask(rest - rest // 2, tla.Float32)
                                odd, _ = tla.update_mask(rest // 2, tla.Float32)
                                src = sub.load()
                                acc = tla.add(
                                    acc,
                                    tla.where(
                                        even,
                                        src.to(
                                            tla.Float32,
                                            tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO),
                                        ),
                                        zero,
                                    ),
                                )
                                acc = tla.add(
                                    acc,
                                    tla.where(
                                        odd,
                                        src.to(
                                            tla.Float32,
                                            tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
                                        ),
                                        zero,
                                    ),
                                )
                            else:
                                tail, _ = tla.update_mask(n - off, tla.Float32)
                                acc = tla.add(acc, tla.where(tail, sub.load(), zero))
                        all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                        total = tla.mul(acc.reduce(tla.ReductionOp.ADD, mask=all_lanes), inv)
                        z_row = tla.get_tile(z_ub, tla.make_coord(r, 0), tla.make_shape(1, 1))
                        if tla.const_expr(is_lowp):
                            z_row.store(
                                total.to(
                                    dtype,
                                    tla.params.CastParams(
                                        reg_slot=tla.params.RegSlot.ZERO,
                                        round_mode=tla.params.RoundMode.CAST_RINT,
                                        sat_mode=tla.params.SatMode.NOSAT,
                                    ),
                                )
                            )
                        else:
                            z_row.store(total)
                stored.unlock(pipe=tla.pipes.VECTOR)
                loaded.unlock(pipe=tla.pipes.VECTOR)
                stored.lock(pipe=tla.pipes.MTE3)
                tla.copy(z_gm, z_ub)
                stored.unlock(pipe=tla.pipes.MTE3)
                tla.pipe_barrier(tla.pipes.ALL)
            for tail_row in tla.range(full_rows + tla.arch.block_idx(), rows, tla.arch.block_num()):
                x_tail_gm = tla.get_tile(mem_x, tla.make_coord(tail_row, 0), tla.make_shape(1, n))
                z_tail_gm = tla.get_tile(mem_z, tla.make_coord(tail_row, 0), tla.make_shape(1, 1))
                x_tail_ub = tla.make_tensor_like(x_ptr, x_tail_gm, tla.arch.RowMajor)
                z_tail_ub = tla.make_tensor_like(z_ptr, z_tail_gm, tla.arch.RowMajor)
                loaded.lock(pipe=tla.pipes.MTE2)
                tla.copy(x_tail_ub, x_tail_gm)
                loaded.unlock(pipe=tla.pipes.MTE2)
                loaded.lock(pipe=tla.pipes.VECTOR)
                stored.lock(pipe=tla.pipes.VECTOR)
                with tla.vec.func(mode="simd"):
                    acc2 = tla.full(0.0, tla.Float32)
                    zero2 = tla.full(0.0, tla.Float32)
                    for off2 in tla.range(0, n, chunk):
                        sub2 = tla.get_tile(x_tail_ub, tla.make_coord(0, off2), tla.make_shape(1, chunk))
                        if tla.const_expr(is_lowp):
                            rest2 = n - off2
                            even2, _ = tla.update_mask(rest2 - rest2 // 2, tla.Float32)
                            odd2, _ = tla.update_mask(rest2 // 2, tla.Float32)
                            src2 = sub2.load()
                            acc2 = tla.add(
                                acc2,
                                tla.where(
                                    even2,
                                    src2.to(
                                        tla.Float32,
                                        tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO),
                                    ),
                                    zero2,
                                ),
                            )
                            acc2 = tla.add(
                                acc2,
                                tla.where(
                                    odd2,
                                    src2.to(
                                        tla.Float32,
                                        tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
                                    ),
                                    zero2,
                                ),
                            )
                        else:
                            tail2, _ = tla.update_mask(n - off2, tla.Float32)
                            acc2 = tla.add(acc2, tla.where(tail2, sub2.load(), zero2))
                    all2 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                    total2 = tla.mul(acc2.reduce(tla.ReductionOp.ADD, mask=all2), inv)
                    if tla.const_expr(is_lowp):
                        z_tail_ub.store(
                            total2.to(
                                dtype,
                                tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ZERO,
                                    round_mode=tla.params.RoundMode.CAST_RINT,
                                    sat_mode=tla.params.SatMode.NOSAT,
                                ),
                            )
                        )
                    else:
                        z_tail_ub.store(total2)
                stored.unlock(pipe=tla.pipes.VECTOR)
                loaded.unlock(pipe=tla.pipes.VECTOR)
                stored.lock(pipe=tla.pipes.MTE3)
                tla.copy(z_tail_gm, z_tail_ub)
                stored.unlock(pipe=tla.pipes.MTE3)
                tla.pipe_barrier(tla.pipes.ALL)
            tla.pipe_barrier(tla.pipes.ALL)
    else:
        rows_per_batch = tile_or_batch_rows
        tile_rows = 32
        n = mem_x.shape[1]
        batch = mem_z.shape[0]

        nchunks = (n + chunk - 1) // chunk
        x_ptr = tla.allocate(tile_rows * chunk, dtype, tla.AddressSpace.ub, align)
        acc_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, align)
        if tla.const_expr(is_lowp):
            acc_o_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, align)
        z_ptr = tla.allocate(chunk, dtype, tla.AddressSpace.ub, align)

        acc_layout = tla.make_layout(
            tla.make_shape(1, 64),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        )
        acc_ub = tla.make_tensor(acc_ptr, acc_layout)
        if tla.const_expr(is_lowp):
            acc_o_ub = tla.make_tensor(acc_o_ptr, acc_layout)
            z_full_ub = tla.make_tensor(
                z_ptr,
                tla.make_layout(
                    tla.make_shape(1, chunk),
                    tla.make_stride(chunk, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
        else:
            # The DSL collects region captures before specializing the body.
            # These aliases are never accessed in the FP32 variant.
            acc_o_ub = acc_ub
            z_full_ub = acc_ub

        with tla.vector():
            for task in tla.range(tla.arch.block_idx(), batch * nchunks, tla.arch.block_num()):
                for unit in tla.range_constexpr(0, 1):
                    b = task // nchunks
                    c = (task - b * nchunks) * chunk
                    z_gm = tla.get_tile(mem_z, tla.make_coord(b, c), tla.make_shape(1, chunk))
                    if tla.const_expr(is_lowp):
                        z_ub = z_full_ub
                    else:
                        z_ub = tla.make_tensor_like(z_ptr, z_gm, tla.arch.RowMajor)
                    with tla.vec.func(mode="simd"):
                        acc_ub.store(tla.full(0.0, tla.Float32))
                        if tla.const_expr(is_lowp):
                            acc_o_ub.store(tla.full(0.0, tla.Float32))
                    for i in tla.range(0, full_rows, tile_rows):
                        x_gm = tla.get_tile(
                            mem_x,
                            tla.make_coord(b * rows_per_batch + i, c),
                            tla.make_shape(tile_rows, chunk),
                        )
                        x_ub = tla.make_tensor_like(x_ptr, x_gm, tla.arch.RowMajor)
                        loaded.lock(pipe=tla.pipes.MTE2)
                        tla.copy(x_ub, x_gm)
                        loaded.unlock(pipe=tla.pipes.MTE2)
                        loaded.lock(pipe=tla.pipes.VECTOR)
                        with tla.vec.func(mode="simd"):
                            if tla.const_expr(is_lowp):
                                rest = n - c
                                even, _ = tla.update_mask(rest - rest // 2, tla.Float32)
                                odd, _ = tla.update_mask(rest // 2, tla.Float32)
                            else:
                                tail, _ = tla.update_mask(n - c, tla.Float32)
                            zero = tla.full(0.0, tla.Float32)
                            acc = acc_ub.load()
                            if tla.const_expr(is_lowp):
                                acc_o = acc_o_ub.load()
                            for r in tla.range_constexpr(0, tile_rows):
                                sub = tla.get_tile(x_ub, tla.make_coord(r, 0), tla.make_shape(1, chunk))
                                src = sub.load()
                                if tla.const_expr(is_lowp):
                                    acc = tla.add(
                                        acc,
                                        tla.where(
                                            even,
                                            src.to(
                                                tla.Float32,
                                                tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO),
                                            ),
                                            zero,
                                        ),
                                    )
                                    acc_o = tla.add(
                                        acc_o,
                                        tla.where(
                                            odd,
                                            src.to(
                                                tla.Float32,
                                                tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
                                            ),
                                            zero,
                                        ),
                                    )
                                else:
                                    acc = tla.add(acc, tla.where(tail, src, zero))
                            acc_ub.store(acc)
                            if tla.const_expr(is_lowp):
                                acc_o_ub.store(acc_o)
                        loaded.unlock(pipe=tla.pipes.VECTOR)
                        tla.pipe_barrier(tla.pipes.ALL)
                    for tail_row in tla.range(full_rows, rows_per_batch, 1):
                        x_tail_gm = tla.get_tile(
                            mem_x,
                            tla.make_coord(b * rows_per_batch + tail_row, c),
                            tla.make_shape(1, chunk),
                        )
                        x_tail_ub = tla.make_tensor_like(x_ptr, x_tail_gm, tla.arch.RowMajor)
                        loaded.lock(pipe=tla.pipes.MTE2)
                        tla.copy(x_tail_ub, x_tail_gm)
                        loaded.unlock(pipe=tla.pipes.MTE2)
                        loaded.lock(pipe=tla.pipes.VECTOR)
                        with tla.vec.func(mode="simd"):
                            if tla.const_expr(is_lowp):
                                rest2 = n - c
                                even2, _ = tla.update_mask(rest2 - rest2 // 2, tla.Float32)
                                odd2, _ = tla.update_mask(rest2 // 2, tla.Float32)
                                zero2 = tla.full(0.0, tla.Float32)
                                src2 = x_tail_ub.load()
                                ae2 = tla.add(
                                    acc_ub.load(),
                                    tla.where(
                                        even2,
                                        src2.to(
                                            tla.Float32,
                                            tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO),
                                        ),
                                        zero2,
                                    ),
                                )
                                ao2 = tla.add(
                                    acc_o_ub.load(),
                                    tla.where(
                                        odd2,
                                        src2.to(
                                            tla.Float32,
                                            tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
                                        ),
                                        zero2,
                                    ),
                                )
                                acc_ub.store(ae2)
                                acc_o_ub.store(ao2)
                            else:
                                tail2, _ = tla.update_mask(n - c, tla.Float32)
                                zero2 = tla.full(0.0, tla.Float32)
                                acc2 = tla.add(
                                    acc_ub.load(),
                                    tla.where(tail2, x_tail_ub.load(), zero2),
                                )
                                acc_ub.store(acc2)
                        loaded.unlock(pipe=tla.pipes.VECTOR)
                        tla.pipe_barrier(tla.pipes.ALL)
                    stored.lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        if tla.const_expr(is_lowp):
                            ze = tla.mul(acc_ub.load(), inv).to(
                                dtype,
                                tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ZERO,
                                    round_mode=tla.params.RoundMode.CAST_RINT,
                                    sat_mode=tla.params.SatMode.NOSAT,
                                ),
                            )
                            zo = tla.mul(acc_o_ub.load(), inv).to(
                                dtype,
                                tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ONE,
                                    round_mode=tla.params.RoundMode.CAST_RINT,
                                    sat_mode=tla.params.SatMode.NOSAT,
                                ),
                            )
                            z_ub.store(tla.add(ze, zo))
                        else:
                            z_ub.store(tla.mul(acc_ub.load(), inv))
                    stored.unlock(pipe=tla.pipes.VECTOR)
                    stored.lock(pipe=tla.pipes.MTE3)
                    tla.copy(z_gm, z_ub)
                    stored.unlock(pipe=tla.pipes.MTE3)
                    tla.pipe_barrier(tla.pipes.ALL)
            tla.pipe_barrier(tla.pipes.ALL)
