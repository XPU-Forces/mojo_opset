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

"""Sliding window training on Ascend 950PR, TND bf16. Based on the TLA SWA column schedule."""

from functools import lru_cache

import torch
import triton.language as tl
import triton.language.extra.tla as tla


@tla.jit(do_not_specialize=["S", "B", "radius", "REAL_S"])
def _forward(
    Q,
    K,
    V,
    OUT,
    LSE,
    S,
    B,
    radius,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    WINDOW: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    CORES: tl.constexpr,
    GROUP: tl.constexpr,
    TAIL_Q=None,
    TAIL_K=None,
    TAIL_V=None,
    REAL_S=None,
):
    KT: tl.constexpr = 128
    D: tl.constexpr = 128
    QT: tl.constexpr = 128
    ROWS: tl.constexpr = 64
    qtiles = S // QT
    KVGROUP: tl.constexpr = HQ // HKV
    P_NZ: tl.constexpr = (QT // 16, KT // 16, 16, 16)
    SCORE_SHAPE: tl.constexpr = (KT, ROWS)
    PACK_PITCH: tl.constexpr = (KT // 2 + 1) * 16
    PACK_SHAPE: tl.constexpr = (2 * (ROWS // 16), PACK_PITCH)
    QK_SPLIT: tl.constexpr = tla.FixpipeDualDstMode.COLUMN_SPLIT

    max_steps = (radius + 127) // 128 + 2
    tasks = B * HQ * qtiles
    sub = tla.sub_block_id()
    # With radius 1023 a query tile touches at most 9 local blocks and
    # the global prefix. Keep the triangular section short and run groups
    # of full windows without draining the pipeline between queries.
    if GROUP > 2:
        tl.static_assert(WINDOW == 1023)
        early = tl.minimum(tasks, tl.cdiv(9 * HQ, CORES) * CORES)
        groups = tl.cdiv(early, CORES) + tl.cdiv(tasks - early, GROUP * CORES)
    else:
        groups = tl.cdiv(tasks, 2 * CORES)
    for g in tl.range(groups):
        if GROUP > 2:
            base = tl.minimum(g * CORES, early)
            start = base + (g * CORES - base) * GROUP + tl.program_id(0)
            n = tl.minimum(tl.cdiv(tl.maximum(tasks - start, 0), CORES), GROUP)
            steps = tl.where(start < early, tl.minimum(start // HQ + 1, 10), n * 10)
        else:
            # Pair jobs also across batch boundaries, with independent lengths.
            start = g * (2 * CORES) + tl.program_id(0)
            q0 = start // HQ % qtiles
            q1 = (start + CORES) // HQ % qtiles
            n0 = tl.where(start < tasks, tl.minimum(q0 + 1, max_steps), 0)
            n1 = tl.where(start + CORES < tasks, tl.minimum(q1 + 1, max_steps), 0)
            steps = n0 + n1
        query = tla.alloc((D // 16, QT // 16, 16, 16), tl.bfloat16, space="l1")
        maximum = tla.alloc((64,), tl.float32, space="ub")
        denominator = tla.alloc((64,), tl.float32, space="ub")
        accumulator = tla.alloc((ROWS, D), tl.float32, space="ub")
        with tla.scope.vector():
            with tla.scope.simd():
                zero = tla.simd.vdup(0.0, tl.float32)
                for row in tl.range(ROWS):
                    for col in tl.static_range(D // 64):
                        tla.simd.vsts(accumulator[row, col * 64], zero)

        for step in tla.pipeline(steps):
            if GROUP > 2:
                job = start + step // 10 * CORES
                tile = step % 10
                last = tl.minimum(9, steps - 1)
            else:
                job = tl.where(step < n0, start, start + CORES)
                tile = tl.where(step < n0, step, step - n0)
                last = tl.where(step < n0, n0, n1) - 1
            head = job % HQ
            if GROUP > 2:
                batch = 0
                q_start = job // HQ * QT
            else:
                batch = job // HQ // qtiles
                q_start = job // HQ % qtiles * QT
            kv_head = head % HKV if INTERLEAVE else head // KVGROUP
            q_offset = ((batch * S + q_start) * HQ + head) * D
            # Include tile zero exactly once, even when the local interval overlaps it.
            first_tile = tl.maximum(q_start - radius, 0) // KT
            prefix = tl.minimum(first_tile, 1)
            key = tla.alloc((D // 16, KT // 16, 16, 16), tl.bfloat16, space="l1")
            value = tla.alloc((D // 16, KT // 16, 16, 16), tl.bfloat16, space="l1")
            p = tla.alloc(P_NZ, tl.bfloat16, space="l1")
            qk = tla.alloc(P_NZ, tl.float32, space="l0c")
            pv = tla.alloc((D // 16, QT // 16, 16, 16), tl.float32, space="l0c")
            scores = tla.alloc(SCORE_SHAPE, tl.float32, space="ub")
            packed = tla.alloc(PACK_SHAPE, tl.bfloat16, space="ub")
            correction = tla.alloc((64,), tl.float32, space="ub")
            # The output stage can lag behind the next query's first softmax.
            # Keep the statistics in per-iteration storage until normalization.
            last_sum = tla.alloc((64,), tl.float32, space="ub")
            last_max = tla.alloc((64,), tl.float32, space="ub")
            partial = tla.alloc((ROWS, D), tl.float32, space="ub")
            k_start = tl.where(tile == 0, 0, first_tile + tile - prefix) * KT
            offset = ((batch * S + k_start) * HKV + kv_head) * D
            with tla.scope.cube().task("qk", stage=0):
                if tile == 0:
                    if TAIL_Q is None:
                        tla.load_gm_to_l1(tla.view(Q + q_offset, (QT, D), strides=(HQ * D, 1)), query)
                    else:
                        if q_start == S - QT:
                            tla.load_gm_to_l1(tla.view(TAIL_Q + head * D, (QT, D), strides=(HQ * D, 1)), query)
                        else:
                            tla.load_gm_to_l1(tla.view(Q + q_offset, (QT, D), strides=(HQ * D, 1)), query)
                if TAIL_K is None:
                    tla.load_gm_to_l1(tla.view(K + offset, (KT, D), strides=(HKV * D, 1)), key)
                else:
                    if k_start == S - KT:
                        tla.load_gm_to_l1(tla.view(TAIL_K + kv_head * D, (KT, D), strides=(HKV * D, 1)), key)
                    else:
                        tla.load_gm_to_l1(tla.view(K + offset, (KT, D), strides=(HKV * D, 1)), key)
                tla.cube.mmad(key, query, qk, transpose_b=True, clear_accum=True)
                tla.copy_l0c_to_ub(
                    qk,
                    scores,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND, dual_dst_mode=QK_SPLIT, sub_block_idx=None
                    ),
                )

            with tla.scope.vector().task("softmax", stage=1):
                first = (q_start + sub * ROWS - k_start).to(tl.int32)
                if WINDOW >= 127 and WINDOW % 128 == 127:
                    # A diagonal tile needs only its upper bound. A tile leaving
                    # the window needs only its lower bound. Prefix keys never expire.
                    if first < KT - 1:
                        with tla.scope.simd():
                            qids = tla.simd.vci(first)
                            neg_inf = tla.simd.vdup(float("-inf"), tl.float32)
                            for r0 in tl.range(KT // 4):
                                for m0 in tl.static_range(4):
                                    col0 = r0 * 4 + m0
                                    keep0 = tla.simd.vcmps(qids, col0, op=tla.simd.CMP.GE)
                                    z0 = tla.simd.vlds(scores[col0, 0])
                                    tla.simd.vsts(scores[col0, 0], tla.simd.vsel(keep0, z0, neg_inf))
                    elif first >= radius + 1 + KT:
                        with tla.scope.simd():
                            fill = tla.simd.vdup(float("-inf"), tl.float32)
                            for r1 in tl.range(4, KT):
                                tla.simd.vsts(scores[r1, 0], fill)
                    elif first >= WINDOW + 1:
                        skip = tl.where(k_start == 0, 4, 0)
                        with tla.scope.simd():
                            relative = tla.simd.vci(first - WINDOW)
                            masked = tla.simd.vdup(float("-inf"), tl.float32)
                            for r2 in tl.range(skip, KT):
                                keep2 = tla.simd.vcmps(relative, r2, op=tla.simd.CMP.LE)
                                z2 = tla.simd.vlds(scores[r2, 0])
                                tla.simd.vsts(scores[r2, 0], tla.simd.vsel(keep2, z2, masked))
                else:
                    if first < KT - 1 or first + ROWS - 1 > radius:
                        with tla.scope.simd():
                            queries = tla.simd.vci(first)
                            neg = tla.simd.vdup(float("-inf"), tl.float32)
                            for key_id in tl.range(KT):
                                # Keys 0..3 remain visible after falling out of the local window.
                                right = tl.where(k_start + key_id < 4, S, key_id + radius)
                                visible = tla.simd.pand(
                                    tla.simd.vcmps(queries, key_id, op=tla.simd.CMP.GE),
                                    tla.simd.vcmps(queries, right, op=tla.simd.CMP.LE),
                                )
                                x = tla.simd.vlds(scores[key_id, 0])
                                tla.simd.vsts(scores[key_id, 0], tla.simd.vsel(visible, x, neg))
                if tile == 0:
                    with tla.scope.simd():
                        tla.simd.vsts(maximum[0], tla.simd.vdup(-3.4028234663852886e38, tl.float32))
                        tla.simd.vsts(denominator[0], tla.simd.vdup(0.0, tl.float32))
                with tla.scope.simd():
                    # Each lane carries one query's online statistics.
                    # Four independent chains keep the vector units fed.
                    mx0 = tla.simd.vdup(float("-inf"), tl.float32)
                    mx1, mx2, mx3 = mx0, mx0, mx0
                    for i in tl.range(KT // 4):
                        mx0 = tla.simd.vmax(mx0, tla.simd.vlds(scores[4 * i, 0]))
                        mx1 = tla.simd.vmax(mx1, tla.simd.vlds(scores[4 * i + 1, 0]))
                        mx2 = tla.simd.vmax(mx2, tla.simd.vlds(scores[4 * i + 2, 0]))
                        mx3 = tla.simd.vmax(mx3, tla.simd.vlds(scores[4 * i + 3, 0]))
                    old_max = tla.simd.vlds(maximum[0])
                    tile_max = tla.simd.vmax(tla.simd.vmax(mx0, mx1), tla.simd.vmax(mx2, mx3))
                    new_max = tla.simd.vmax(old_max, tla.simd.vmuls(tile_max, D**-0.5))
                    alpha = tla.simd.vexpdif(old_max, new_max)
                    tla.simd.vsts(correction[0], alpha)
                    tla.simd.vsts(maximum[0], new_max)
                    sum0 = tla.simd.vdup(0.0, tl.float32)
                    sum1, sum2, sum3 = sum0, sum0, sum0
                    for i in tl.range(KT // 4):
                        e0 = tla.simd.vexpdif(tla.simd.vmuls(tla.simd.vlds(scores[i, 0]), D**-0.5), new_max)
                        e1 = tla.simd.vexpdif(tla.simd.vmuls(tla.simd.vlds(scores[i + KT // 4, 0]), D**-0.5), new_max)
                        e2 = tla.simd.vexpdif(tla.simd.vmuls(tla.simd.vlds(scores[i + KT // 2, 0]), D**-0.5), new_max)
                        e3 = tla.simd.vexpdif(
                            tla.simd.vmuls(tla.simd.vlds(scores[i + 3 * KT // 4, 0]), D**-0.5), new_max
                        )
                        sum0 = tla.simd.vadd(sum0, e0)
                        sum1 = tla.simd.vadd(sum1, e1)
                        sum2 = tla.simd.vadd(sum2, e2)
                        sum3 = tla.simd.vadd(sum3, e3)
                        # Interleave the two key halves into padded P.T.
                        lo, unused_lo = tla.simd.vdintlv(tla.simd.vcvt(e0, tl.bfloat16), tla.simd.vcvt(e2, tl.bfloat16))
                        hi, unused_hi = tla.simd.vdintlv(tla.simd.vcvt(e1, tl.bfloat16), tla.simd.vcvt(e3, tl.bfloat16))
                        tla.simd.vsstb(lo, packed[0, i * 16], PACK_PITCH)
                        tla.simd.vsstb(hi, packed[0, (i + KT // 4) * 16], PACK_PITCH)
                    total = tla.simd.vadd(tla.simd.vadd(sum0, sum1), tla.simd.vadd(sum2, sum3))
                    total = tla.simd.vadd(tla.simd.vmul(tla.simd.vlds(denominator[0]), alpha), total)
                    tla.simd.vsts(denominator[0], total)
                    tla.simd.vsts(last_sum[0], total)
                    tla.simd.vsts(last_max[0], new_max)

            with tla.scope.vector().task("publish_probability", stage=1):
                rows = tla.reshape(p, (QT // 16, KT * 16))
                HALF: tl.constexpr = (ROWS // 16, KT // 2 * 16)
                for half in tl.static_range(2):
                    source = tla.subview(packed, (half * (ROWS // 16), 0), HALF)
                    target = tla.subview(rows, (sub * (ROWS // 16), half * (KT // 2 * 16)), HALF)
                    tla.copy_ub_to_l1(source, target)

            with tla.scope.cube().task("pv", stage=2):
                if TAIL_V is None:
                    tla.load_gm_to_l1(tla.view(V + offset, (KT, D), strides=(HKV * D, 1)), value)
                else:
                    if k_start == S - KT:
                        tla.load_gm_to_l1(tla.view(TAIL_V + kv_head * D, (KT, D), strides=(HKV * D, 1)), value)
                    else:
                        tla.load_gm_to_l1(tla.view(V + offset, (KT, D), strides=(HKV * D, 1)), value)
                tla.cube.mmad(p, value, pv, transpose_a=True, clear_accum=True)
                tla.copy_l0c_to_ub(
                    pv,
                    partial,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                        sub_block_idx=None,
                    ),
                )

            with tla.scope.vector().task("accumulate", stage=3):
                if tile == last:
                    output = tla.alloc((ROWS, D), tl.bfloat16, space="ub")
                    with tla.scope.simd():
                        one = tla.simd.vdup(1.0, tl.float32)
                        log_sum = tla.simd.vln(tla.simd.vlds(last_sum[0]))
                        tla.simd.vsts(last_max[0], tla.simd.vadd(tla.simd.vlds(last_max[0]), log_sum))
                        tla.simd.vsts(last_sum[0], tla.simd.vdiv(one, tla.simd.vlds(last_sum[0])))
                    with tla.scope.simd():
                        for row in tl.range(ROWS):
                            reciprocal = tla.simd.vlds(last_sum[row], dist="BRC_B32")
                            alpha = tla.simd.vlds(correction[row], dist="BRC_B32")
                            for col in tl.static_range(D // 128):
                                lo = tla.simd.vmul(
                                    tla.simd.vmula(
                                        tla.simd.vlds(partial[row, col * 128]),
                                        tla.simd.vlds(accumulator[row, col * 128]),
                                        alpha,
                                    ),
                                    reciprocal,
                                )
                                hi = tla.simd.vmul(
                                    tla.simd.vmula(
                                        tla.simd.vlds(partial[row, col * 128 + 64]),
                                        tla.simd.vlds(accumulator[row, col * 128 + 64]),
                                        alpha,
                                    ),
                                    reciprocal,
                                )
                                values, unused = tla.simd.vdintlv(
                                    tla.simd.vcvt(lo, tl.bfloat16), tla.simd.vcvt(hi, tl.bfloat16)
                                )
                                tla.simd.vsts(output[row, col * 128], values)
                    if REAL_S is None:
                        stat_offset = (head * B + batch) * S + q_start + sub * ROWS
                        tla.store_ub_to_gm(last_max, tla.view(LSE + stat_offset, (64,)))
                        tla.store_ub_to_gm(
                            output, tla.view(OUT + q_offset + sub * ROWS * HQ * D, (ROWS, D), strides=(HQ * D, 1))
                        )
                    else:
                        # Partition partial rows into at most six non-overlapping stores.
                        start_row = q_start + sub * ROWS
                        lse_head = (head * B + batch) * REAL_S + start_row
                        base_row = ((batch * REAL_S + start_row) * HQ + head) * D
                        valid = tl.minimum(ROWS, REAL_S - start_row)
                        if valid == ROWS:
                            tla.store_ub_to_gm(last_max, tla.view(LSE + lse_head, (64,)))
                            tla.store_ub_to_gm(output, tla.view(OUT + base_row, (ROWS, D), strides=(HQ * D, 1)))
                        elif valid > 0:
                            for shift in tl.static_range(5, -1, -1):
                                if valid & (1 << shift):
                                    first_row = (valid >> (shift + 1)) << (shift + 1)
                                    tla.store_ub_to_gm(
                                        tla.subview(last_max, (first_row,), (1 << shift,)),
                                        tla.view(LSE + lse_head + first_row, (1 << shift,)),
                                    )
                                    tla.store_ub_to_gm(
                                        tla.subview(output, (first_row, 0), (1 << shift, D)),
                                        tla.view(
                                            OUT + base_row + first_row * HQ * D, (1 << shift, D), strides=(HQ * D, 1)
                                        ),
                                    )
                else:
                    with tla.scope.simd():
                        for row in tl.range(ROWS):
                            alpha = tla.simd.vlds(correction[row], dist="BRC_B32")
                            for col in tl.static_range(D // 64):
                                update = tla.simd.vmula(
                                    tla.simd.vlds(partial[row, col * 64]),
                                    tla.simd.vlds(accumulator[row, col * 64]),
                                    alpha,
                                )
                                tla.simd.vsts(accumulator[row, col * 64], update)


@lru_cache(maxsize=16)
def device_cores(device):
    from triton.runtime import driver

    if not hasattr(tla, "pipeline") or not hasattr(tla.simd, "vcadd"):
        raise RuntimeError("SWA requires TLA pipeline and SIMD vcadd support")

    with torch.npu.device(device):
        props = driver.active.utils.get_device_properties(device)
    cube = props["num_aicore"]
    if cube <= 0 or props["num_vectorcore"] != 2 * cube:
        raise RuntimeError("Expected one Cube and two Vector sub-blocks per core")
    return cube


OPTIONS = dict(sanitize_overflow=False, enable_auto_bind_sub_block=False, enable_preload=False)


def _window_variant(window):
    # Keep specialized masks for common tile-aligned windows. Arbitrary radii
    # share the generic path and are passed as runtime values.
    return window if window in (127, 255, 511, 1023) else 0


def _forward_impl(q, k, v, batch, window, interleave):
    t, h, d = q.shape
    s = t // batch
    cores = min(device_cores(q.device), t * h // 128)
    out = torch.empty_like(q)
    lse = torch.empty((h, t), dtype=torch.float32, device=q.device)
    group = 512 if batch == 1 and window == 1023 and s >= 16384 else 2
    _forward[(cores,)](
        q, k, v, out, lse, s, batch, window, h, k.shape[1], _window_variant(window), interleave, cores, group, **OPTIONS
    )
    return out, lse


@tla.jit(do_not_specialize=["S", "B", "radius"])
def _backward(
    DO,
    Q,
    K,
    V,
    OUT,
    LSE,
    DQ,
    DKV,
    S,
    B,
    radius,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    WINDOW: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    CORES: tl.constexpr,
    DETERMINISTIC: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    SPLITS: tl.constexpr,
):
    D: tl.constexpr = 128
    NZ: tl.constexpr = (8, 8, 16, 16)
    SCALE: tl.constexpr = 128**-0.5
    qtiles = S // 128
    if SINGLE_TILE:
        # One KV head per core. Retain FP32 partials across all query
        # heads and publish the final dK/dV directly in BF16.
        dk_sum = tla.alloc(NZ, tl.float32, space="l0c")
        dv_sum = tla.alloc(NZ, tl.float32, space="l0c")
    if SPLITS > 1:
        # One writer per (sample, KV head, query segment). Different segments
        # share only the global tile and the eight tiles just before a boundary.
        segment = tl.program_id(0) // HKV // B
        # The triangular prefix is cheaper. Group up to two remainder
        # tiles there before distributing the other tiles evenly.
        lead = tl.minimum(2, qtiles % SPLITS)
        begin = tl.where(segment == 0, 0, lead + tl.cdiv(segment * (qtiles - lead), SPLITS))
        end = lead + tl.cdiv((segment + 1) * (qtiles - lead), SPLITS)
        limit = (end - begin) * (HQ // HKV) * CORES
    else:
        limit = B * HQ * qtiles
    for job in tl.range(tl.program_id(0), limit, CORES):
        if DETERMINISTIC:
            kv_head = job % HKV
            batch = job // HKV % B
            if SPLITS > 1:
                member = job // CORES % (HQ // HKV)
                q_start = (begin + job // CORES // (HQ // HKV)) * 128
            else:
                member = job // HKV // B % (HQ // HKV)
                q_start = job // HQ // B * 128
            head = member * HKV + kv_head if INTERLEAVE else kv_head * (HQ // HKV) + member
        else:
            head = job % HQ
            batch = job // HQ // qtiles
            q_start = job // HQ % qtiles * 128
            kv_head = head % HKV if INTERLEAVE else head // (HQ // HKV)
        q_offset = ((batch * S + q_start) * HQ + head) * D
        sub = tla.sub_block_id()
        first_tile = tl.maximum(q_start - radius, 0) // 128
        prefix = tl.minimum(first_tile, 1)
        count = q_start // 128 + 1 - first_tile + prefix
        query = tla.alloc(NZ, tl.bfloat16, space="l1")
        grad = tla.alloc(NZ, tl.bfloat16, space="l1")
        dq = tla.alloc(NZ, tl.float32, space="l0c")
        lse = tla.alloc((64,), tl.float32, space="ub")
        delta = tla.alloc((64,), tl.float32, space="ub")
        out = tla.alloc((64, D), tl.bfloat16, space="ub")
        dout = tla.alloc((64, D), tl.bfloat16, space="ub")
        with tla.scope.cube():
            tla.load_gm_to_l1(tla.view(Q + q_offset, (128, D), strides=(HQ * D, 1)), query)
            tla.load_gm_to_l1(tla.view(DO + q_offset, (128, D), strides=(HQ * D, 1)), grad)
            # Different queries and GQA heads contribute to the same dK/dV.
            # Only those FP32 stores are atomic. dQ is reduced in L0C.
            if not SINGLE_TILE:
                tla.set_atomic(tla.AtomicKind.ADD, tl.float32)
        with tla.scope.vector():
            off = q_offset + sub * 64 * HQ * D
            tla.load_gm_to_ub(tla.view(LSE + (head * B + batch) * S + q_start + sub * 64, (64,)), lse)
            tla.load_gm_to_ub(tla.view(OUT + off, (64, D), strides=(HQ * D, 1)), out)
            tla.load_gm_to_ub(tla.view(DO + off, (64, D), strides=(HQ * D, 1)), dout)
            with tla.scope.simd():
                for r in tl.range(64):
                    x = tla.simd.vlds(out[r, 0])
                    y = tla.simd.vlds(dout[r, 0])
                    even = tla.simd.vmul(tla.simd.vcvt(x, tl.float32), tla.simd.vcvt(y, tl.float32))
                    odd = tla.simd.vmul(
                        tla.simd.vcvt(x, tl.float32, part=tla.simd.PART.ODD),
                        tla.simd.vcvt(y, tl.float32, part=tla.simd.PART.ODD),
                    )
                    tla.simd.vsts(delta[r], tla.simd.vcadd(tla.simd.vadd(even, odd)), dist="ONEPT_B32")
        for tile in tla.pipeline(count):
            key = tla.alloc(NZ, tl.bfloat16, space="l1")
            val = tla.alloc(NZ, tl.bfloat16, space="l1")
            p = tla.alloc(NZ, tl.bfloat16, space="l1")
            ds = tla.alloc(NZ, tl.bfloat16, space="l1")
            prod = tla.alloc(NZ, tl.float32, space="l0c")
            if SINGLE_TILE:
                # QK is consumed by Fixpipe before VdO reuses this L0C tile.
                dprob = prod
            else:
                dprob = tla.alloc(NZ, tl.float32, space="l0c")
                dk = tla.alloc(NZ, tl.float32, space="l0c")
                dv = tla.alloc(NZ, tl.float32, space="l0c")
            scores = tla.alloc((128, 64), tl.float32, space="ub")
            dp = tla.alloc((128, 64), tl.float32, space="ub")
            pack_p = tla.alloc((8, 1040), tl.bfloat16, space="ub")
            pack_ds = tla.alloc((8, 1040), tl.bfloat16, space="ub")
            k_start = tl.where(tile == 0, 0, first_tile + tile - prefix) * 128
            offset = ((batch * S + k_start) * HKV + kv_head) * D
            with tla.scope.cube().task("scores", stage=0):
                tla.load_gm_to_l1(tla.view(K + offset, (128, D), strides=(HKV * D, 1)), key)
                tla.load_gm_to_l1(tla.view(V + offset, (128, D), strides=(HKV * D, 1)), val)
                tla.cube.mmad(key, query, prod, transpose_b=True, clear_accum=True)
                tla.copy_l0c_to_ub(
                    prod,
                    scores,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.COLUMN_SPLIT,
                        sub_block_idx=None,
                    ),
                )
                tla.cube.mmad(val, grad, dprob, transpose_b=True, clear_accum=True)
                tla.copy_l0c_to_ub(
                    dprob,
                    dp,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.COLUMN_SPLIT,
                        sub_block_idx=None,
                    ),
                )
            with tla.scope.vector().task("differentiate", stage=1):
                first = (q_start + sub * 64 - k_start).to(tl.int32)
                if WINDOW >= 127 and WINDOW % 128 == 127:
                    # A diagonal tile needs only its upper bound. A tile leaving
                    # the window needs only its lower bound. Prefix keys never expire.
                    if first < 128 - 1:
                        with tla.scope.simd():
                            qids = tla.simd.vci(first)
                            neg_inf = tla.simd.vdup(float("-inf"), tl.float32)
                            for r0 in tl.range(128 // 4):
                                for m0 in tl.static_range(4):
                                    col0 = r0 * 4 + m0
                                    keep0 = tla.simd.vcmps(qids, col0, op=tla.simd.CMP.GE)
                                    z0 = tla.simd.vlds(scores[col0, 0])
                                    tla.simd.vsts(scores[col0, 0], tla.simd.vsel(keep0, z0, neg_inf))
                    elif first >= WINDOW + 1 + 128:
                        with tla.scope.simd():
                            fill = tla.simd.vdup(float("-inf"), tl.float32)
                            for r1 in tl.range(4, 128):
                                tla.simd.vsts(scores[r1, 0], fill)
                    elif first >= WINDOW + 1:
                        skip = tl.where(k_start == 0, 4, 0)
                        with tla.scope.simd():
                            relative = tla.simd.vci(first - WINDOW)
                            masked = tla.simd.vdup(float("-inf"), tl.float32)
                            for r2 in tl.range(skip, 128):
                                keep2 = tla.simd.vcmps(relative, r2, op=tla.simd.CMP.LE)
                                z2 = tla.simd.vlds(scores[r2, 0])
                                tla.simd.vsts(scores[r2, 0], tla.simd.vsel(keep2, z2, masked))
                else:
                    if first < 127 or first + 63 > radius:
                        with tla.scope.simd():
                            queries = tla.simd.vci(first)
                            neg = tla.simd.vdup(float("-inf"), tl.float32)
                            for key_id in tl.range(128):
                                right = tl.where(k_start + key_id < 4, S, key_id + radius)
                                visible = tla.simd.pand(
                                    tla.simd.vcmps(queries, key_id, op=tla.simd.CMP.GE),
                                    tla.simd.vcmps(queries, right, op=tla.simd.CMP.LE),
                                )
                                xk = tla.simd.vlds(scores[key_id, 0])
                                tla.simd.vsts(scores[key_id, 0], tla.simd.vsel(visible, xk, neg))
                with tla.scope.simd():
                    normalizer = tla.simd.vlds(lse[0])
                    correction = tla.simd.vlds(delta[0])
                    for i in tl.range(64):
                        p0 = tla.simd.vexpdif(tla.simd.vmuls(tla.simd.vlds(scores[i, 0]), SCALE), normalizer)
                        p1 = tla.simd.vexpdif(tla.simd.vmuls(tla.simd.vlds(scores[i + 64, 0]), SCALE), normalizer)
                        a = tla.simd.vsub(tla.simd.vlds(dp[i, 0]), correction)
                        b = tla.simd.vsub(tla.simd.vlds(dp[i + 64, 0]), correction)
                        ds0 = tla.simd.vmuls(tla.simd.vmul(p0, a), SCALE)
                        ds1 = tla.simd.vmuls(tla.simd.vmul(p1, b), SCALE)
                        pp, _ = tla.simd.vdintlv(tla.simd.vcvt(p0, tl.bfloat16), tla.simd.vcvt(p1, tl.bfloat16))
                        ss, _ = tla.simd.vdintlv(tla.simd.vcvt(ds0, tl.bfloat16), tla.simd.vcvt(ds1, tl.bfloat16))
                        tla.simd.vsstb(pp, pack_p[0, i * 16], 1040)
                        tla.simd.vsstb(ss, pack_ds[0, i * 16], 1040)
                p_rows = tla.reshape(p, (8, 2048))
                ds_rows = tla.reshape(ds, (8, 2048))
                for half in tl.static_range(2):
                    tla.copy_ub_to_l1(
                        tla.subview(pack_p, (half * 4, 0), (4, 1024)),
                        tla.subview(p_rows, (sub * 4, half * 1024), (4, 1024)),
                    )
                    tla.copy_ub_to_l1(
                        tla.subview(pack_ds, (half * 4, 0), (4, 1024)),
                        tla.subview(ds_rows, (sub * 4, half * 1024), (4, 1024)),
                    )
            with tla.scope.cube().task("gradients", stage=1):
                if SINGLE_TILE:
                    if member == 0:
                        tla.cube.mmad(p, grad, dv_sum, clear_accum=True)
                        tla.cube.mmad(ds, query, dk_sum, clear_accum=True)
                    else:
                        tla.cube.mmad(p, grad, dv_sum, clear_accum=False)
                        tla.cube.mmad(ds, query, dk_sum, clear_accum=False)
                    if member == HQ // HKV - 1:
                        tla.store_l0c_to_gm(
                            dv_sum,
                            tla.view(DKV + B * S * HKV * D + offset, (128, D), strides=(HKV * D, 1)),
                            tla.FixpipeL0C2GMParams(
                                dma_mode=tla.FixpipeDMAMode.NZ2ND, pre_quant=tla.FixpipePreQuantMode.F322BF16
                            ),
                        )
                        tla.store_l0c_to_gm(
                            dk_sum,
                            tla.view(DKV + offset, (128, D), strides=(HKV * D, 1)),
                            tla.FixpipeL0C2GMParams(
                                dma_mode=tla.FixpipeDMAMode.NZ2ND, pre_quant=tla.FixpipePreQuantMode.F322BF16
                            ),
                        )
                else:
                    if SPLITS > 1:
                        pitch = S + (SPLITS - 1) * 9 * 128
                        # Preserve the original K/V positions in the segment.
                        # Earlier positions use a private fixed-size slice.
                        slot = tl.where(k_start == 0, 8 * 128, k_start + (8 - begin) * 128)
                        halo = S + (segment - 1) * 9 * 128 + slot
                        dst = tl.where(k_start < begin * 128, halo, k_start)
                        grad_offset = ((batch * pitch + dst) * HKV + kv_head) * D
                    else:
                        pitch = S
                        grad_offset = offset
                    tla.cube.mmad(p, grad, dv, clear_accum=True)
                    tla.store_l0c_to_gm(
                        dv,
                        tla.view(DKV + B * pitch * HKV * D + grad_offset, (128, D), strides=(HKV * D, 1)),
                        tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND),
                    )
                    tla.cube.mmad(ds, query, dk, clear_accum=True)
                    tla.store_l0c_to_gm(
                        dk,
                        tla.view(DKV + grad_offset, (128, D), strides=(HKV * D, 1)),
                        tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND),
                    )
                if tile == 0:
                    tla.cube.mmad(ds, key, dq, transpose_a=True, clear_accum=True)
                else:
                    tla.cube.mmad(ds, key, dq, transpose_a=True, clear_accum=False)
        with tla.scope.cube():
            if not SINGLE_TILE:
                tla.set_atomic(tla.AtomicKind.NONE, tl.float32)
            tla.store_l0c_to_gm(
                dq,
                tla.view(DQ + q_offset, (128, D), strides=(HQ * D, 1)),
                tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND, pre_quant=tla.FixpipePreQuantMode.F322BF16),
            )


@tla.jit(do_not_specialize=["S", "B"])
def _merge_halo(Accum, Packed, S, B, G: tl.constexpr, SPLITS: tl.constexpr):
    # One vector core owns a contiguous run of sixteen head rows. Every
    # contribution is consumed in ascending segment order before rounding.
    N: tl.constexpr = 2048
    tile_size: tl.constexpr = 128 * G * 128
    tiles = S // 128
    span = tiles * (tile_size // N)
    for row in tl.range(tl.program_id(0), 2 * B * span, tl.num_programs(0)):
        plane = row // span
        offset = row % span * N
        index = offset // tile_size
        pitch = (tiles + (SPLITS - 1) * 9) * tile_size
        total = tla.alloc((N,), tl.float32, space="ub")
        more = tla.alloc((N,), tl.float32, space="ub")
        out = tla.alloc((N,), tl.bfloat16, space="ub")
        with tla.scope.vector():
            tla.load_gm_to_ub(tla.view(Accum + plane * pitch + offset, (N,)), total)
            # Include each boundary in (index, index + 8]. The prefix
            # additionally receives every remote prefix in segment order.
            lead = tl.minimum(2, tiles % SPLITS)
            low = tl.maximum(index - lead, 0) * SPLITS // (tiles - lead) + 1
            last = (index + 8 - lead) * SPLITS // (tiles - lead)
            high = tl.where(index == 0, SPLITS, tl.minimum(SPLITS, last + 1))
            for seg in tl.range(low, high):
                begin = lead + tl.cdiv(seg * (tiles - lead), SPLITS)
                block = tiles + seg * 9 - 1 - tl.where(index == 0, 0, begin)
                src = plane * pitch + block * tile_size + offset
                tla.load_gm_to_ub(tla.view(Accum + src, (N,)), more)
                with tla.scope.simd():
                    for j in tl.range(N // 64):
                        a = tla.simd.vlds(total[j * 64])
                        b = tla.simd.vlds(more[j * 64])
                        tla.simd.vsts(total[j * 64], tla.simd.vadd(a, b))
            with tla.scope.simd():
                for j in tl.range(N // 128):
                    even = tla.simd.vcvt(tla.simd.vlds(total[j * 128]), tl.bfloat16)
                    odd = tla.simd.vcvt(tla.simd.vlds(total[j * 128 + 64]), tl.bfloat16)
                    packed, unused = tla.simd.vdintlv(even, odd)
                    tla.simd.vsts(out[j * 128], packed)
            tla.store_ub_to_gm(out, tla.view(Packed + row * N, (N,)))


def _backward_impl(do, q, k, v, out, lse, batch, window, interleave):
    t, h, d = q.shape
    cores = min(device_cores(q.device), t * h // 128)
    single_tile = t == 128 * batch and batch * k.shape[1] <= cores
    deterministic = single_tile or torch.are_deterministic_algorithms_enabled()
    length = t // batch
    tiles = length // 128
    splits = 1
    owners = batch * k.shape[1]
    if deterministic and window == 1023 and tiles > 1 and owners * 2 <= cores:
        splits = min(tiles, cores // owners)
        # The caller validates the original TND layout. Also account for the
        # halo in the separate 32-bit dK/dV address space.
        if 2 * owners * (length + (splits - 1) * 9 * 128) * 128 >= 2**31:
            splits = 1
    if splits > 1:
        cores = splits * owners
    elif deterministic:
        cores = min(cores, owners)
        while owners % cores:
            cores -= 1
    do = do.contiguous()
    dq = torch.empty_like(q)
    pitch = length + (splits - 1) * 9 * 128
    if splits > 1:
        dkv = k.new_zeros((2, batch, pitch, k.shape[1], 128), dtype=torch.float32)
    else:
        dkv = k.new_empty((2, *k.shape)) if single_tile else k.new_zeros((2, *k.shape), dtype=torch.float32)
    _backward[(cores,)](
        do,
        q,
        k,
        v,
        out,
        lse,
        dq,
        dkv,
        t // batch,
        batch,
        window,
        h,
        k.shape[1],
        _window_variant(window),
        interleave,
        cores,
        deterministic,
        single_tile,
        splits,
        **OPTIONS,
    )
    if splits > 1:
        packed = k.new_empty((2, *k.shape))
        _merge_halo[(2 * device_cores(q.device),)](
            dkv,
            packed,
            length,
            batch,
            k.shape[1],
            splits,
            sanitize_overflow=False,
            enable_preload=False,
        )
        return dq, packed
    # Convert both gradients in one launch.
    return dq, dkv if single_tile else dkv.bfloat16()


def _pad(x, batch, length):
    # Causal masking hides the padding at the end of each sequence.
    if batch == 1:
        return torch.nn.functional.pad(x, (0, 0, 0, 0, 0, -length % 128))
    heads = x.shape[1]
    padded = torch.nn.functional.pad(x.view(batch, length, heads * 128), (0, 0, 0, -length % 128))
    return padded.view(-1, heads, 128)


def _crop(x, batch, length):
    if batch == 1:
        return x[:length]
    heads = x.shape[1]
    return x.view(batch, -1, heads, 128)[:, :length].contiguous().view(batch * length, heads, 128)


def forward(q, k, v, batch, window, interleave):
    """Uniform causal self-attention with four global keys. Return BF16 output and FP32 LSE[H,T]."""
    length = q.shape[0] // batch
    if length % 128 == 0:
        return _forward_impl(q, k, v, batch, window, interleave)
    t, h, _ = q.shape
    padded = length + (-length % 128)
    cores = min(device_cores(q.device), batch * h * (padded // 128))
    group = 512 if batch == 1 and window == 1023 and padded >= 16384 else 2
    out = torch.empty_like(q)
    lse = q.new_empty((h, t), dtype=torch.float32)
    # Keep long sequences in place and pad only the partial tile. For short
    # sequences the direct pad avoids three additional small reads.
    if batch == 1 and length >= 4096:
        start = padded - 128
        pq, pk, pv = [_pad(x[start:], batch, length) for x in (q, k, v)]
    else:
        q, k, v = [_pad(x, batch, length) for x in (q, k, v)]
        pq, pk, pv = None, None, None
    _forward[(cores,)](
        q,
        k,
        v,
        out,
        lse,
        padded,
        batch,
        window,
        h,
        k.shape[1],
        _window_variant(window),
        interleave,
        cores,
        group,
        pq,
        pk,
        pv,
        length,
        **OPTIONS,
    )
    return out, lse


def backward(do, q, k, v, out, lse, batch, window, interleave):
    """Return dQ and packed [dK, dV] to avoid aliasing custom-op outputs."""
    length = q.shape[0] // batch
    if length % 128 == 0:
        return _backward_impl(do, q, k, v, out, lse, batch, window, interleave)
    if batch == 1:
        extra = -length % 128
        pad = (0, 0, 0, 0, 0, extra)
        fn = torch.nn.functional.pad
        dq, dkv = _backward_impl(
            fn(do, pad),
            fn(q, pad),
            fn(k, pad),
            fn(v, pad),
            fn(out, pad),
            fn(lse, (0, extra)),
            batch,
            window,
            interleave,
        )
        return dq[:length], dkv[:, :length].contiguous()
    # Padded queries have zero dO and contribute nothing to dK and dV.
    tensors = [_pad(x, batch, length) for x in (do.contiguous(), q, k, v, out)]
    stats = torch.nn.functional.pad(lse.view(q.shape[1], batch, length), (0, -length % 128)).flatten(1)
    dq, dkv = _backward_impl(*tensors, stats, batch, window, interleave)
    dkv = dkv.unflatten(1, (batch, -1))[:, :, :length].flatten(1, 2).contiguous()
    return _crop(dq, batch, length), dkv
