"""Exact large-row TopK with speculative filtering.

Only the cutoff is estimated. Each lane scans every assigned value and
retains up to 24 hits. A row is usable iff no lane overflowed and the
number strictly above the cutoff is in [K, 512]. All other rows use the
radix path. The final slots in counts hold per-program repair flags.
"""

import triton.language as tl
import triton.language.extra.tla as tla

simd = tla.simd


@tla.jit
def _scan(data, base, buf, offsets, where, keep, T: tl.constexpr, UNROLL: tl.constexpr):
    with tla.scope.simd():
        cut = simd.vlds(buf[0])
        used = simd.vlds(offsets[0])
        lanes = simd.vbitcast(simd.vci(0), "uint32")
        for j in range(0, T, 64 * UNROLL):
            for u in tl.static_range(UNROLL):
                off = j + u * 64
                v = simd.vlds(data[off])
                high = simd.vcmp(v, cut, op=simd.CMP.GT)
                index = simd.vadds(lanes, tl.cast(base + off, tl.uint32))
                valid = simd.vcmps(used, 1536, mask=high, op=simd.CMP.LT)
                simd.vscatter(index, where, used, valid)
                simd.vscatter(simd.vbitcast(v, "uint32"), keep, used, valid)
                used = simd.vsel(high, simd.vadds(used, 64), used)
        simd.vsts(offsets[0], used)


@tla.jit
def _filter(
    X,
    V,
    Indices,
    Counts,
    ROWS,
    N: tl.constexpr,
    K: tl.constexpr,
    CAP: tl.constexpr,
    T: tl.constexpr,
    RANK: tl.constexpr,
    UNROLL: tl.constexpr,
):
    stream: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NOTALLOC_CLEAN)
    with tla.scope.vector():
        tl.static_assert(N // T == 7 and N % T != 0 and N % (64 * UNROLL) == 0)
        pending = tla.alloc((8,), tl.int32, space="ub")
        with tla.scope.simd():
            simd.vsts(pending[0], simd.vdup(0, tl.int32), mask=simd.vcmps(simd.vci(0), 8, op=simd.CMP.LT))
        for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
            offsets = tla.alloc((64,), tl.uint32, space="ub")
            keep = tla.alloc((64 * 24,), tl.uint32, space="ub")
            where = tla.alloc((64 * 24,), tl.uint32, space="ub")
            buf = tla.alloc((64,), tl.float32, space="ub")
            counts = tla.alloc((8,), tl.int32, space="ub")
            packed = tla.alloc((CAP,), tl.uint32, space="ub")
            scores = tla.alloc((CAP,), tl.float32, space="ub")
            pos = tla.alloc((CAP,), tl.uint32, space="ub")
            proposals = tla.alloc((CAP * 2,), tl.float32, space="ub")
            workspace = tla.alloc((CAP * 2,), tl.uint32, space="ub")
            vals = tla.alloc((K,), tl.float32, space="ub")
            ids = tla.alloc((2 * K,), tl.int32, space="ub")
            data0 = tla.alloc((T,), tl.float32, space="ub")
            data1 = tla.alloc((T,), tl.float32, space="ub")
            tla.load_gm_to_ub(tla.view(X + row * N, (T,)), data0, stream)
            if K > 32:
                tla.load_gm_to_ub(tla.view(X + row * N + T, (T,)), data1, stream)
            with tla.scope.simd():
                neg = simd.vbitcast(simd.vdup(0xFF800000, tl.uint32), "float32")
                h0 = neg
                h1 = neg
                h2 = neg
                h3 = neg
                for j in range(0, T, 256):
                    h0 = simd.vmax(h0, simd.vlds(data0[j]))
                    h1 = simd.vmax(h1, simd.vlds(data0[j + 64]))
                    h2 = simd.vmax(h2, simd.vlds(data0[j + 128]))
                    h3 = simd.vmax(h3, simd.vlds(data0[j + 192]))
                if K > 32:
                    for j in range(0, T, 256):
                        h0 = simd.vmax(h0, simd.vlds(data1[j]))
                        h1 = simd.vmax(h1, simd.vlds(data1[j + 64]))
                        h2 = simd.vmax(h2, simd.vlds(data1[j + 128]))
                        h3 = simd.vmax(h3, simd.vlds(data1[j + 192]))
                h = simd.vmax(simd.vmax(h0, h1), simd.vmax(h2, h3))
                for step in tl.static_range(RANK - 1):
                    hi = simd.vdupv(simd.vreduce(h, "max"))
                    h = simd.vsel(simd.vcmp(h, hi, op=simd.CMP.LT), h, neg)
                cut = simd.vdupv(simd.vreduce(h, "max"))
                simd.vsts(buf[0], cut)
                simd.vsts(offsets[0], simd.vbitcast(simd.vci(0), "uint32"))
                for j in range(0, CAP, 64):
                    simd.vsts(packed[j], simd.vbitcast(neg, "uint32"))
                    simd.vsts(pos[j], simd.vdup(0, tl.uint32))
            # Prefetch the next page while scanning the previous one.
            if K > 32:
                _scan(data0, 0, buf, offsets, where, keep, T, UNROLL)
                tla.load_gm_to_ub(tla.view(X + row * N + 2 * T, (T,)), data0, stream)
                _scan(data1, T, buf, offsets, where, keep, T, UNROLL)
            for page in range(2 if K > 32 else 0, 6, 2):
                tla.load_gm_to_ub(tla.view(X + row * N + (page + 1) * T, (T,)), data1, stream)
                _scan(data0, page * T, buf, offsets, where, keep, T, UNROLL)
                tla.load_gm_to_ub(tla.view(X + row * N + (page + 2) * T, (T,)), data0, stream)
                _scan(data1, (page + 1) * T, buf, offsets, where, keep, T, UNROLL)
            tla.load_gm_to_ub(tla.view(X + row * N + 7 * T, (N % T,)), tla.subview(data1, (0,), (N % T,)), stream)
            _scan(data0, 6 * T, buf, offsets, where, keep, T, UNROLL)
            _scan(data1, 7 * T, buf, offsets, where, keep, N % T, UNROLL)
            with tla.scope.simd():
                lanes = simd.vbitcast(simd.vci(0), "uint32")
                heights = simd.vlds(offsets[0])
                used = simd.vdup(0, tl.uint32)
                ones = simd.vdup(1, tl.uint32)
                for base in range(0, 1536, 64):
                    high = simd.vcmp(heights, simd.vadds(lanes, tl.cast(base, tl.uint32)), op=simd.CMP.GT)
                    num = simd.vdupv(simd.vreduce(ones, "add", mask=high))
                    dest = simd.vadd(lanes, used)
                    valid = simd.vcmps(dest, CAP, mask=simd.vcmp(lanes, num, op=simd.CMP.LT), op=simd.CMP.LT)
                    simd.vscatter(simd.vsqz(simd.vlds(keep[base]), high), packed, dest, valid)
                    simd.vscatter(simd.vsqz(simd.vlds(where[base]), high), pos, dest, valid)
                    used = simd.vadd(used, num)
                # The next free slot for a full lane is 1536 + lane.
                # One extra hit puts its offset at or above 1600.
                end = simd.vdupv(simd.vreduce(heights, "max"))
                used = simd.vsel(simd.vcmps(end, 1600, op=simd.CMP.GE), simd.vdup(CAP + 1, tl.uint32), used)
                flag = simd.vlds(pending[0], dist="BRC_B32")
                flag = simd.vsel(simd.vcmps(used, K, op=simd.CMP.LT), simd.vdup(1, tl.int32), flag)
                flag = simd.vsel(simd.vcmps(used, CAP, op=simd.CMP.GT), simd.vdup(1, tl.int32), flag)
                simd.vsts(pending[0], flag, mask=simd.vcmps(lanes, 8, op=simd.CMP.LT))
                simd.vsts(counts[0], simd.vbitcast(used, "int32"), mask=simd.vcmps(lanes, 8, op=simd.CMP.LT))
            with tla.scope.simd():
                for z in range(0, CAP, 64):
                    simd.vsts(scores[z], simd.vbitcast(simd.vlds(packed[z]), "float32"))
            tla.sort_pairs(scores, pos, proposals, workspace)
            with tla.scope.simd():
                lanes = simd.vbitcast(simd.vci(0), "uint32")
                for off in range(0, K, 64):
                    v, i = simd.vdintlv(simd.vlds(proposals[off * 2]), simd.vlds(proposals[off * 2 + 64]))
                    lo, hi = simd.vintlv(simd.vbitcast(i, "uint32"), simd.vdup(0, tl.uint32))
                    simd.vsts(
                        vals[off],
                        v,
                        mask=simd.vcmps(simd.vadds(lanes, tl.cast(off, tl.uint32)), K, op=simd.CMP.LT),
                    )
                    base = simd.vadds(lanes, tl.cast(off * 2, tl.uint32))
                    simd.vsts(ids[off * 2], simd.vbitcast(lo, "int32"), mask=simd.vcmps(base, K * 2, op=simd.CMP.LT))
                    simd.vsts(
                        ids[off * 2 + 64],
                        simd.vbitcast(hi, "int32"),
                        mask=simd.vcmps(simd.vadds(base, 64), K * 2, op=simd.CMP.LT),
                    )
            tla.store_ub_to_gm(vals, tla.view(V + row * ((K + 7) // 8 * 8), (K,)))
            tla.store_ub_to_gm(ids, tla.view(Indices + row * ((K + 3) // 4 * 8), (2 * K,)))
            tla.store_ub_to_gm(counts, tla.view(Counts + row * 8, (8,)))
        tla.store_ub_to_gm(pending, tla.view(Counts + (ROWS + tl.program_id(0)) * 8, (8,)))
