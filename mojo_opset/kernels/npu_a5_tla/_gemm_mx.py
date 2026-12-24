"""A5 microscaled GEMM, with E2M1 weight expansion only for mixed inputs."""

import torch
import triton.language as tl
import triton.language.extra.tla as tla

from mojo_opset.kernels._weight_cache import PreparedWeightCache

from . import _core_counts


@tla.jit
def _mx(
    A,
    B,
    SA,
    SB,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FP4: tl.constexpr,
    PACKED: tl.constexpr,
):
    P: tl.constexpr = 2 if FP4 else 1
    D: tl.constexpr = tl.int8 if FP4 else tl.float8e4nv
    F: tl.constexpr = tla.MxFormat.E2M1 if FP4 else tla.MxFormat.E4M3
    FIX: tl.constexpr = tla.FixpipeL0C2GMParams(
        dma_mode=tla.FixpipeDMAMode.NZ2ND, pre_quant=tla.FixpipePreQuantMode.F322BF16
    )
    ROWS: tl.constexpr = (M, N)
    BLOCKS: tl.constexpr = (BM, BN)
    with tla.scope.cube():
        for job in range(tl.program_id(0), M // BM * ((N + BN - 1) // BN), tl.num_programs(0)):
            m = job // ((N + BN - 1) // BN) * BM
            col = job % ((N + BN - 1) // BN) * BN
            n = tl.minimum(col, N - BN)
            acc = tla.alloc((BN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
            tl.static_assert(K == BK or K % (2 * BK) == 0)
            slots: tl.constexpr = 1 if K == BK else 2
            tiles = ()
            for slot in tl.static_range(slots):
                a = tla.alloc((BK // P // 32, BM // 16, 16, 32), D, space="l1")
                b = tla.alloc((BK // P // 32, BN // 16, 16, 32), D, space="l1")
                sa = tla.alloc((BM // 16, BK // 64, 16, 2), tl.uint8, space="l1")
                sb = tla.alloc((BN // 16, BK // 64, 16, 2), tl.uint8, space="l1")
                tiles += ((a, b, sa, sb),)
            # Fill both slots, then overlap the next load with the previous MMAD.
            for phase in tl.static_range(slots):
                for start in range(phase * slots, slots if phase == 0 else K // BK, slots):
                    for slot in tl.static_range(slots):
                        tile = start + slot
                        a, b, sa, sb = tiles[slot]
                        data_offset = tile * (BK // P)
                        tla.load_gm_to_l1(
                            tla.view(A + m * (K // P) + data_offset, (BM, BK // P), strides=(K // P, 1)), a
                        )
                        tla.load_gm_to_l1(
                            tla.view(B + n * (K // P) + data_offset, (BN, BK // P), strides=(K // P, 1)), b
                        )
                        for side in tl.static_range(2):
                            src, dst, row = (SA, sa, m) if side == 0 else (SB, sb, n)
                            if PACKED[side]:
                                # ND-to-NZ packs 16 adjacent UE8M0 pairs per 32-byte row.
                                offset = tile * (BK // 64) * (2 * ROWS[side]) + row * 2
                                pairs = tla.view(
                                    src + offset, (BK // 64, BLOCKS[side] * 2), strides=(ROWS[side] * 2, 1)
                                )
                                tla.load_gm_to_l1(pairs, tla.reshape(dst, (BLOCKS[side] // 16, 1, BK // 64, 32)))
                            else:
                                offset = row * (K // 32) + tile * (BK // 32)
                                scales = tla.view(src + offset, (BLOCKS[side], BK // 32), strides=(K // 32, 1))
                                tla.load_gm_to_l1_mx_scale(scales, dst)
                        if phase or slot:
                            lhs, rhs, ls, rs = tiles[1 - slot]
                            tla.cube.mmad_mx(
                                lhs, rhs, ls, rs, acc, format_a=F, format_b=F, transpose_b=True, clear_accum=phase == 0
                            )
            lhs, rhs, ls, rs = tiles[slots - 1]
            tla.cube.mmad_mx(lhs, rhs, ls, rs, acc, format_a=F, format_b=F, transpose_b=True, clear_accum=slots == 1)
            TAIL: tl.constexpr = N % BN
            if TAIL == 0:
                tla.store_l0c_to_gm(acc, tla.view(C + m * N + col, (BM, BN), strides=(N, 1)), FIX)
            elif col == N - TAIL:
                valid = tla.subview(acc, ((BN - TAIL) // 16, 0, 0, 0), (TAIL // 16, BM // 16, 16, 16))
                tla.store_l0c_to_gm(valid, tla.view(C + m * N + col, (BM, TAIL), strides=(N, 1)), FIX)
            else:
                tla.store_l0c_to_gm(acc, tla.view(C + m * N + col, (BM, BN), strides=(N, 1)), FIX)


def _run(a, b, sa, sb, config, packed):
    m, n = a.size(0), b.size(0)
    fp4 = a.dtype == torch.int8
    k = a.size(1) * (2 if fp4 else 1)
    c = a.new_empty((m, n), dtype=torch.bfloat16)
    bm, bn, bk = config
    cube, _ = _core_counts(a.device)
    _mx[(cube,)](
        a,
        b,
        sa,
        sb,
        c,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        fp4,
        packed,
        enable_preload=False,
        enable_auto_bind_sub_block=False,
        sanitize_overflow=False,
        multibuffer=False,
    )
    return c


simd = tla.simd


@tla.jit
def _expand(W, Y, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    with tla.scope.vector():
        for i in range(tl.program_id(0), SIZE // BLOCK, tl.num_programs(0)):
            data = tla.alloc((BLOCK,), tl.uint8, space="ub")
            out = tla.alloc((BLOCK,), tl.uint16, space="ub")
            tla.load_gm_to_ub(tla.view(W, (BLOCK,), offsets=(i * BLOCK,)), data)
            with tla.scope.simd():
                for j in range(0, BLOCK, 128):
                    v = simd.vunpack(simd.vlds(data[j], dist="UNPK_B8"), tl.uint16)
                    sign = simd.vdup(8, tl.uint16)
                    mask = simd.vdup(7, tl.uint16)
                    lo = simd.vand(v, mask)
                    hi = simd.vand(simd.vshr(v, simd.vdup(4, tl.uint16)), mask)
                    val = simd.vshl(simd.vand(v, sign), simd.vdup(4, tl.uint16))
                    val = simd.vor(val, simd.vshl(simd.vand(v, simd.vdup(128, tl.uint16)), simd.vdup(8, tl.uint16)))
                    for t in tl.static_range(2):
                        mag = lo if t == 0 else hi
                        fp = simd.vshl(simd.vadd(mag, simd.vdup(12, tl.uint16)), simd.vdup(2, tl.uint16))
                        fp = simd.vsel(simd.vcmps(mag, 1, op=simd.CMP.EQ), simd.vdup(48, tl.uint16), fp)
                        fp = simd.vsel(simd.vcmps(mag, 0, op=simd.CMP.EQ), simd.vdup(0, tl.uint16), fp)
                        val = simd.vor(val, simd.vshl(fp, simd.vdup(t * 8, tl.uint16)))
                    simd.vsts(out[j], val)
            tla.store_ub_to_gm(out, tla.view(Y, (BLOCK,), offsets=(i * BLOCK,)))


@tla.jit
def _exponents(X, Y, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    with tla.scope.vector():
        for i in range(tl.program_id(0), SIZE // BLOCK, tl.num_programs(0)):
            f = tla.alloc((BLOCK,), tl.float32, space="ub")
            exp = tla.alloc((BLOCK,), tl.uint8, space="ub")
            tla.load_gm_to_ub(tla.view(X, (BLOCK,), offsets=(i * BLOCK,)), f)
            with tla.scope.simd():
                for j in range(0, BLOCK, 64):
                    raw = simd.vbitcast(simd.vlds(f[j]), "uint32")
                    simd.vsts(exp[j], simd.vshr(raw, simd.vdup(23, tl.uint32)), dist="PK4_B32")
            tla.store_ub_to_gm(exp, tla.view(Y, (BLOCK,), offsets=(i * BLOCK,)))


def _scale(x, *, transposed=False):
    y = x.new_empty(x.shape, dtype=torch.uint8)
    size = x.numel()
    block = max(64, min(size // 32, 2048))
    _, vector = _core_counts(x.device)
    _exponents[(min(size // block, vector),)](x, y, size, block)
    return y


def _expand_weight(weight, *, transposed=False):
    # One packed byte maps to two E4M3 bytes with no rounding.
    data = weight.new_empty(weight.shape, dtype=torch.uint16)
    size = weight.numel()
    block = min(8192, size // 32)
    _, vector = _core_counts(weight.device)
    _expand[(min(vector, size // block),)](weight.view(torch.uint8), data, size, block)
    return data.view(torch.float8_e4m3fn)


_weight = PreparedWeightCache(_expand_weight)
_weight_scale = PreparedWeightCache(_scale)


def gemm(a, b, sa, sb):
    fp4 = a.dtype == torch.int8
    m = a.shape[0]
    if not fp4:
        b = _weight(b)
    packed = (sa.dtype == torch.int16, sb.dtype == torch.int16)
    sa = sa.t().view(torch.uint8) if packed[0] else _scale(sa)
    sb = sb.t().view(torch.uint8) if packed[1] else _weight_scale(sb)
    # Pick a single wave for decode and the smaller square matrices. The large
    # square uses both L1 slots and retains the accumulator across all K tiles.
    schedule = {
        32: (32, 160, 1024),
        256: (64, 64, 256),
        1024: (256, 160, 256),
        4096: (256, 256, 512 if fp4 else 256),
    }
    return _run(a, b, sa, sb, schedule[m], packed)
