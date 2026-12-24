# Copyright © 2025 Huawei Technologies Co., Ltd.
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""Dense BF16 NT matrix multiplication on Ascend Cube cores."""

import triton.language as tl
import triton.language.extra.tla as tla


@tla.jit
def _tile(job, MT: tl.constexpr, NT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr):
    first_m = job // (GROUP_M * NT) * GROUP_M
    intra = job % (GROUP_M * NT)
    if MT % GROUP_M == 0:
        return (first_m + intra % GROUP_M) * BM, (intra // GROUP_M) * BN
    rows = tl.minimum(MT - first_m, GROUP_M)
    return (first_m + intra % rows) * BM, (intra // rows) * BN


@tla.jit
def _accumulate(
    a,
    w,
    acc,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STEP: tl.constexpr,
    AX: tl.constexpr,
    WX: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    UNROLL: tl.constexpr,
):
    tl.static_assert(K % (2 * STEP) == 0)
    a0 = tla.alloc(AX, tl.bfloat16, space="l1")
    a1 = tla.alloc(AX, tl.bfloat16, space="l1")
    w0 = tla.alloc(WX, tl.bfloat16, space="l1")
    w1 = tla.alloc(WX, tl.bfloat16, space="l1")
    lhs0, rhs0 = (w0, a0) if TRANSPOSE else (a0, w0)
    lhs1, rhs1 = (w1, a1) if TRANSPOSE else (a1, w1)

    # Start both L1 slots before the steady-state loop.
    tla.load_gm_to_l1(tla.view(a, (BM, STEP), strides=(K, 1)), a0)
    tla.load_gm_to_l1(tla.view(w, (BN, STEP), strides=(K, 1)), w0)
    tla.load_gm_to_l1(tla.view(a + STEP, (BM, STEP), strides=(K, 1)), a1)
    tla.load_gm_to_l1(tla.view(w + STEP, (BN, STEP), strides=(K, 1)), w1)
    tla.cube.mmad(lhs0, rhs0, acc, transpose_b=True, clear_accum=True)
    for i in tl.range(2, K // STEP, 2, loop_unroll_factor=UNROLL):
        tla.load_gm_to_l1(tla.view(a + i * STEP, (BM, STEP), strides=(K, 1)), a0)
        tla.load_gm_to_l1(tla.view(w + i * STEP, (BN, STEP), strides=(K, 1)), w0)
        tla.cube.mmad(lhs1, rhs1, acc, transpose_b=True)
        tla.load_gm_to_l1(tla.view(a + (i + 1) * STEP, (BM, STEP), strides=(K, 1)), a1)
        tla.load_gm_to_l1(tla.view(w + (i + 1) * STEP, (BN, STEP), strides=(K, 1)), w1)
        tla.cube.mmad(lhs0, rhs0, acc, transpose_b=True)
    tla.cube.mmad(lhs1, rhs1, acc, transpose_b=True)


@tla.jit
def _large(
    A,
    W,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    TAIL_K: tl.constexpr,
    TAIL_M: tl.constexpr,
    TAIL_N: tl.constexpr,
    UNROLL: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    CORES: tl.constexpr,
):
    MT: tl.constexpr = M // 256
    NT: tl.constexpr = N // 256
    FULL: tl.constexpr = MT * NT // CORES * CORES
    TAIL: tl.constexpr = MT * NT - FULL
    DMA: tl.constexpr = tla.FixpipeDMAMode.NZ2DN if TRANSPOSE else tla.FixpipeDMAMode.NZ2ND
    FIX: tl.constexpr = tla.FixpipeL0C2GMParams(dma_mode=DMA, pre_quant=tla.FixpipePreQuantMode.F322BF16)

    with tla.scope.cube():
        for phase in tl.static_range(2):
            for job in range(tl.program_id(0), FULL if phase == 0 else TAIL * TAIL_M * TAIL_N, CORES):
                BM: tl.constexpr = 256 if phase == 0 else 256 // TAIL_M
                BN: tl.constexpr = 256 if phase == 0 else 256 // TAIL_N
                STEP: tl.constexpr = BK if phase == 0 else TAIL_K
                AX: tl.constexpr = (STEP // 16, BM // 16, 16, 16)
                WX: tl.constexpr = (STEP // 16, BN // 16, 16, 16)
                CX: tl.constexpr = (BM // 16, BN // 16, 16, 16) if TRANSPOSE else (BN // 16, BM // 16, 16, 16)
                if phase == 0:
                    m, n = _tile(job, MT, NT, 256, 256, 4)
                else:
                    m, n = _tile(FULL + job // (TAIL_M * TAIL_N), MT, NT, 256, 256, 4)
                    m += job // TAIL_N % TAIL_M * BM
                    n += job % TAIL_N * BN
                a = A + m * K
                w = W + n * K
                acc = tla.alloc(CX, tl.float32, space="l0c")
                _accumulate(a, w, acc, K, BM, BN, STEP, AX, WX, TRANSPOSE, UNROLL)
                tla.store_l0c_to_gm(acc, tla.view(C + m * N + n, (BM, BN), strides=(N, 1)), FIX)


@tla.jit
def _single(
    A,
    W,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STEP: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    UNROLL: tl.constexpr,
):
    DMA: tl.constexpr = tla.FixpipeDMAMode.NZ2DN if TRANSPOSE else tla.FixpipeDMAMode.NZ2ND
    FIX: tl.constexpr = tla.FixpipeL0C2GMParams(dma_mode=DMA, pre_quant=tla.FixpipePreQuantMode.F322BF16)
    NT: tl.constexpr = (N + BN - 1) // BN
    TAIL: tl.constexpr = N % BN
    AX: tl.constexpr = (STEP // 16, BM // 16, 16, 16)
    WX: tl.constexpr = (STEP // 16, BN // 16, 16, 16)
    CX: tl.constexpr = (BM // 16, BN // 16, 16, 16) if TRANSPOSE else (BN // 16, BM // 16, 16, 16)
    with tla.scope.cube():
        job = tl.program_id(0)
        m = job // NT * BM
        n = job % NT * BN
        a = A + m * K
        w = W + tl.minimum(n, N - BN) * K
        c = C + m * N + n
        acc = tla.alloc(CX, tl.float32, space="l0c")
        _accumulate(a, w, acc, K, BM, BN, STEP, AX, WX, TRANSPOSE, UNROLL)
        if TAIL == 0:
            tla.store_l0c_to_gm(acc, tla.view(c, (BM, BN), strides=(N, 1)), FIX)
        elif n == N - TAIL:
            if TRANSPOSE:
                valid = tla.subview(acc, (0, (BN - TAIL) // 16, 0, 0), (BM // 16, TAIL // 16, 16, 16))
            else:
                valid = tla.subview(acc, ((BN - TAIL) // 16, 0, 0, 0), (TAIL // 16, BM // 16, 16, 16))
            tla.store_l0c_to_gm(valid, tla.view(c, (BM, TAIL), strides=(N, 1)), FIX)
        else:
            tla.store_l0c_to_gm(acc, tla.view(c, (BM, BN), strides=(N, 1)), FIX)


def gemm(a, b):
    m, k = a.shape
    n = b.shape[0]
    c = a.new_empty((m, n))
    opts = dict(enable_auto_bind_sub_block=False, enable_preload=False, sanitize_overflow=False, multibuffer=False)
    if m == 4096:
        _large[(28,)](a, b, c, m, n, k, 128, 256, 1, 4, 2, True, 28, **opts)
    else:
        bm, bn, bk = {256: (64, 64, 128), 1024: (128, 208, 64), 32: (32, 128, 128)}[m]
        _single[(m // bm * ((n + bn - 1) // bn),)](a, b, c, m, n, k, bm, bn, bk, False, 1, **opts)
    return c
