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

from . import _core_counts


@tla.jit
def _matmul(
    A,
    W,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    BK: tl.constexpr,
    CORES: tl.constexpr,
):
    # Split the last wave of the large square across N to use more cores.
    TRANSPOSE: tl.constexpr = M == 4096
    UNROLL: tl.constexpr = 2 if TRANSPOSE else 1
    MT: tl.constexpr = M // TILE_M
    NT: tl.constexpr = (N + TILE_N - 1) // TILE_N
    FULL: tl.constexpr = MT * NT // CORES * CORES if TRANSPOSE else MT * NT
    REST: tl.constexpr = MT * NT - FULL
    DMA: tl.constexpr = tla.FixpipeDMAMode.NZ2DN if TRANSPOSE else tla.FixpipeDMAMode.NZ2ND
    FIX: tl.constexpr = tla.FixpipeL0C2GMParams(dma_mode=DMA, pre_quant=tla.FixpipePreQuantMode.F322BF16)
    with tla.scope.cube():
        for phase in tl.static_range(2 if REST else 1):
            for job in range(tl.program_id(0), FULL if phase == 0 else REST * 4, CORES):
                BM: tl.constexpr = TILE_M
                BN: tl.constexpr = TILE_N if phase == 0 else TILE_N // 4
                STEP: tl.constexpr = BK if phase == 0 else 256
                TAIL: tl.constexpr = N % BN
                AX: tl.constexpr = (STEP // 16, BM // 16, 16, 16)
                WX: tl.constexpr = (STEP // 16, BN // 16, 16, 16)
                CX: tl.constexpr = (BM // 16, BN // 16, 16, 16) if TRANSPOSE else (BN // 16, BM // 16, 16, 16)
                if TRANSPOSE:
                    tile = job if phase == 0 else FULL + job // 4
                    m = (tile // (4 * NT) * 4 + tile % 4) * BM
                    n = tile // 4 % NT * TILE_N
                    if phase == 1:
                        n += job % 4 * BN
                else:
                    m = job // NT * BM
                    n = job % NT * BN
                a = A + m * K
                w = W + tl.minimum(n, N - BN) * K
                c = C + m * N + n
                acc = tla.alloc(CX, tl.float32, space="l0c")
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
    bm, bn, bk = {256: (64, 64, 128), 1024: (128, 208, 64), 32: (32, 128, 128), 4096: (256, 256, 128)}[m]
    cube, _ = _core_counts(a.device)
    cores = min(cube, (m // bm) * ((n + bn - 1) // bn))
    _matmul[(cores,)](a, b, c, m, n, k, bm, bn, bk, cores, **opts)
    return c
