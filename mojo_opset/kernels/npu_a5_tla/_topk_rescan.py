"""Sort 32-element runs, then advance the first winning run for stable ties."""

import torch
import triton
import triton.language as tl
import triton.language.extra.tla as tla

from . import _core_counts

simd = tla.simd


@tla.jit(do_not_specialize=["R"])
def _pick(X, Values, Indices, R, B: tl.constexpr):
    with tla.scope.vector():
        columns = tla.alloc((B * 640,), tl.uint32, space="ub")
        with tla.scope.simd():
            lane = simd.vbitcast(simd.vci(0), "uint32")
            for row in range(B):
                for col in range(0, 640, 64):
                    simd.vsts(columns[row * 640 + col], simd.vadds(lane, tl.cast(col, tl.uint32)))
        for job in range(tl.program_id(0), (R + B - 1) // B, tl.num_programs(0)):
            data = tla.alloc((B * 640,), tl.float32, space="ub")
            tmp = tla.alloc((B * 1280,), tl.float32, space="ub")
            values = tla.alloc((B * 8,), tl.float32, space="ub")
            ids = tla.alloc((B * 16,), tl.int32, space="ub")
            # Read a full group for the final short batch. Its leading rows
            # overlap the preceding group, but only the trailing rows are written.
            start = tl.minimum(job * B, R - B)
            tla.load_gm_to_ub(tla.view(X + start * 640, (B * 640,)), data)
            tla.vbs32(data, columns, tmp)
            with tla.scope.simd():
                lanes = simd.vbitcast(simd.vci(0), "uint32")
                zero = simd.vdup(0, tl.uint32)
                valid = simd.vcmps(lanes, 20, op=simd.CMP.LT)
                output = simd.vcmps(lanes, 8, op=simd.CMP.LT)
                # Each row is 20 descending runs. A pointer advances by two words
                # (one value/index pair) only when its head wins this round.
                pointers = ()
                chosen = ()
                for z in tl.static_range(B):
                    pointers += (simd.vadds(simd.vshls(lanes, 6), tl.cast(z * 1280, tl.uint32)),)
                    chosen += (zero,)
                for it in tl.static_range(8):
                    fresh = ()
                    cur = ()
                    for z in tl.static_range(B):
                        ptr = pointers[z]
                        heads = simd.vgather(tmp, ptr, valid)
                        best = simd.vdupv(simd.vreduce(heads, "max", mask=valid))
                        same = simd.vcmp(heads, best, mask=valid, op=simd.CMP.EQ)
                        # Lower-numbered runs contain earlier columns.
                        first = simd.vdupv(simd.vsqz(ptr, same))
                        cur += (simd.vsel(simd.vcmps(lanes, it, op=simd.CMP.EQ), first, chosen[z]),)
                        fresh += (simd.vsel(simd.vcmp(ptr, first, op=simd.CMP.EQ), simd.vadds(ptr, 2), ptr),)
                    pointers = fresh
                    chosen = cur
                for z in tl.static_range(B):
                    v = simd.vgather(tmp, chosen[z], output)
                    idx = simd.vbitcast(simd.vgather(tmp, simd.vadds(chosen[z], 1), output), "uint32")
                    words, _ = simd.vintlv(idx, zero)
                    simd.vsts(values[z * 8], v, mask=output)
                    simd.vsts(ids[z * 16], simd.vbitcast(words, "int32"), mask=simd.vcmps(lanes, 16, op=simd.CMP.LT))
            if job < R // B:
                tla.store_ub_to_gm(values, tla.view(Values + job * B * 8, (B * 8,)))
                tla.store_ub_to_gm(ids, tla.view(Indices + job * B * 16, (B * 16,)))
            else:
                # Dynamic offsets keep all short final groups in the same JIT variant.
                for row in range(B - R % B, B):
                    tla.store_ub_to_gm(
                        tla.subview(values, (row * 8,), (8,)), tla.view(Values + (start + row) * 8, (8,))
                    )
                    tla.store_ub_to_gm(
                        tla.subview(ids, (row * 16,), (16,)), tla.view(Indices + (start + row) * 16, (16,))
                    )


def run(x):
    r = x.size(0)
    b = 6 if r >= 4096 else 4
    v = x.new_empty((r, 8))
    i = x.new_empty((r, 8), dtype=torch.int64)
    _, vector = _core_counts(x.device)
    _pick[(min(triton.cdiv(r, b), vector),)](x, v, triton.reinterpret(i, tl.int32), r, b, multibuffer=False)
    return v, i
