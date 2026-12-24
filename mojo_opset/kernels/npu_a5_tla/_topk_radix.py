# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""A5 vector TopK. Carry original column numbers through every radix merge."""

import torch
import triton
import triton.language as tl
import triton.language.extra.tla as tla

from ._topk_wide import _filter

simd = tla.simd


@tla.jit
def _load_row(source, data, previous, indices, offset, WIDTH: tl.constexpr):
    # A large first-pass tile is read once. Keep small merge buffers in L2.
    streaming: tl.constexpr = previous is None and WIDTH * source.dtype.element_ty.primitive_bitwidth >= 16384 * 8
    policy: tl.constexpr = tla.LoadL2CachePolicy.NOTALLOC_CLEAN if streaming else tla.LoadL2CachePolicy.NORMAL_FV
    params: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=policy)
    tla.load_gm_to_ub(tla.view(source, (WIDTH,), offsets=(offset,)), tla.subview(data, (0,), (WIDTH,)), params)
    if previous is not None:
        tla.load_gm_to_ub(tla.view(previous, (WIDTH,), offsets=(offset,)), tla.subview(indices, (0,), (WIDTH,)))


@tla.jit(do_not_specialize=["ROWS"])
def _select(
    source,
    out_values,
    out_indices,
    ROWS,
    N: tl.constexpr,
    K: tl.constexpr,
    LAST_N: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    previous,
    TILE_INDICES: tl.constexpr,
    SORT: tl.constexpr,
    DIRECT: tl.constexpr,
    GROUPS: tl.constexpr,
    VS: tl.constexpr,
    IS: tl.constexpr,
    INDEX_ORDER: tl.constexpr,
    counts,
):
    tl.static_assert(LAST_N == 0 or (K <= LAST_N and LAST_N < N))
    dtype: tl.constexpr = source.dtype.element_ty
    tl.static_assert(dtype == tl.float32 or dtype == tl.bfloat16)
    bits: tl.constexpr = dtype.primitive_bitwidth
    tl.static_assert(0 < K and K <= N and N <= 32768)
    narrow_keys: tl.constexpr = bits == 16
    input_lanes: tl.constexpr = 128 if narrow_keys else 64
    key_dtype: tl.constexpr = tl.uint16 if narrow_keys else tl.uint32
    output_lanes: tl.constexpr = 128 if bits == 16 else 64
    output_padded: tl.constexpr = ((K + output_lanes - 1) // output_lanes) * output_lanes
    top_digit: tl.constexpr = bits // 8 - 1
    direct_width: tl.constexpr = max(128, triton.next_power_of_2(N if DIRECT else K))
    sort_count: tl.constexpr = N if DIRECT else K

    index_words: tl.constexpr = 2 if WIDE_INDEX else 1
    alignment: tl.constexpr = 512 if narrow_keys else 256
    aligned: tl.constexpr = ((N + alignment - 1) // alignment) * alignment
    padded: tl.constexpr = max(direct_width, aligned) if DIRECT else aligned
    compact: tl.constexpr = padded
    # A repair program owns exactly the rows visited by its filter program.
    # Skip all per-row count loads if that program set no repair flag.
    owners = ROWS if counts is None else ROWS // GROUPS
    if counts is not None:
        active = tl.load(counts + (owners + tl.program_id(0)) * 8)
        end = tla.select(active > 0, owners, 0)
    else:
        end = owners
    for owner in tl.range(tl.program_id(0), end, tl.num_programs(0)):
        with tla.scope.vector():
            if counts is not None:
                found = tl.load(counts + owner * 8)
                start = owner * GROUPS
                stop = start + tla.select((found < K) | (found > 512), GROUPS, 0)
            else:
                start = owner
                stop = start + 1
            for row in tl.range(start, stop):
                data = tla.alloc((padded,), dtype, space="ub")
                keys = tla.alloc((padded,), key_dtype, space="ub")
                if not narrow_keys:
                    bytes_by_digit = tla.alloc((bits // 8, padded), tl.uint8, space="ub")
                picked_width: tl.constexpr = output_padded if not SORT else direct_width
                picked = tla.alloc((picked_width,), tl.uint32, space="ub")
                indices = tla.alloc((K * index_words,), tl.int32, space="ub")
                values = tla.alloc((K,), dtype, space="ub")
                source_indices = None
                if previous is not None:
                    source_indices = tla.alloc((padded,), tl.int32, space="ub")
                base_gm = row * N
                if LAST_N:
                    base_gm -= row // GROUPS * (N - LAST_N)
                    if row % GROUPS == GROUPS - 1:
                        _load_row(source, data, previous, source_indices, base_gm, LAST_N)
                    else:
                        _load_row(source, data, previous, source_indices, base_gm, N)
                    row_n = tla.select(row % GROUPS == GROUPS - 1, LAST_N, N)
                else:
                    _load_row(source, data, previous, source_indices, base_gm, N)
                    row_n = N

                with tla.scope.simd():
                    lanes = simd.vbitcast(simd.vci(0), "uint32")
                    zero32 = simd.vdup(0, tl.uint32)
                    one32 = simd.vdup(1, tl.uint32)
                    sign = simd.vdup(1 << (bits - 1), key_dtype)
                    ones = simd.vdup((1 << bits) - 1, key_dtype)
                    zero = simd.vdup(0, key_dtype)
                    if not DIRECT:
                        # Map numeric order to unsigned key order. Keep the input
                        # values in their original dtype for the final gather.
                        if narrow_keys:
                            # Build the upper-byte histogram while mapping BF16 keys.
                            # Padding maps below -inf, so it cannot consume a TopK slot.
                            if (LAST_N or N % 512) and not (LAST_N % 128 or N % 128):
                                # The unsigned key for raw 0xffff is zero.
                                for pad in range(row_n, padded, 128):
                                    simd.vsts(data[pad], simd.vbitcast(ones, "bfloat16"), dist="NORM_B16")
                                simd.membar("VST_VLD")
                            upper_lo = simd.vdup(0, tl.uint16)
                            upper_hi = simd.vdup(0, tl.uint16)
                            # Independent accumulators break the dependency between
                            # adjacent 256-byte histogram updates.
                            ul = (upper_lo, upper_lo)
                            uh = (upper_hi, upper_hi)
                            for pair in range(0, padded, 512):
                                lnew = ()
                                hnew = ()
                                for hh in tl.static_range(2):
                                    parts = ()
                                    for c in tl.static_range(2):
                                        base = pair + hh * 256 + c * 128
                                        raw = simd.vbitcast(simd.vlds(data[base]), "uint16")
                                        flip = simd.vsel(simd.vcmp(raw, sign, op=simd.CMP.GE), ones, sign)
                                        key = simd.vxor(raw, flip)
                                        if LAST_N % 128 or N % 128:
                                            lane32 = simd.vbitcast(simd.vci(0), "uint32")
                                            lane16, _ = simd.vdintlv(
                                                simd.vbitcast(lane32, "uint16"),
                                                simd.vbitcast(simd.vadds(lane32, 64), "uint16"),
                                            )
                                            real = simd.vcmps(
                                                simd.vadds(lane16, tl.cast(base, tl.uint16)),
                                                tl.cast(row_n, tl.uint16),
                                                op=simd.CMP.LT,
                                            )
                                            key = simd.vsel(real, key, zero)
                                        simd.vsts(keys[base], key, dist="NORM_B16")
                                        parts += (simd.vbitcast(key, "uint8"),)
                                    _, byte = simd.vdintlv(parts[0], parts[1])
                                    lnew += (simd.chistv2(ul[hh], byte, simd.pset(8), 0),)
                                    hnew += (simd.chistv2(uh[hh], byte, simd.pset(8), 1),)
                                ul = lnew
                                uh = hnew
                            upper_lo = simd.vadd(ul[0], ul[1])
                            upper_hi = simd.vadd(uh[0], uh[1])
                        else:
                            for base in range(0, padded, input_lanes):
                                raw = simd.vbitcast(simd.vlds(data[base]), "uint32")
                                magnitude = simd.vand(raw, simd.vdup((1 << (bits - 1)) - 1, key_dtype))
                                raw = simd.vsel(simd.vcmp(magnitude, zero), zero, raw)
                                flip = simd.vsel(simd.vcmp(raw, sign, op=simd.CMP.GE), ones, sign)
                                key = simd.vxor(raw, flip)
                                simd.vsts(keys[base], key, dist="NORM_B32")
                                for plane in tl.static_range(0, bits // 8):
                                    component = simd.vshr(key, simd.vdup(plane * 8, tl.uint32))
                                    simd.vsts(bytes_by_digit[plane, base], component, dist="PK4_B32")
                        simd.membar("VST_VLD")

                    zero16 = simd.vdup(0, tl.uint16)
                    one16 = simd.vdup(1, tl.uint16)
                    rank = simd.vdup(K, tl.uint16)
                    prefix = zero
                    selected_high = simd.vbitcast(zero16, "uint8")
                    lanes16, _ = simd.vdintlv(
                        simd.vbitcast(lanes, "uint16"), simd.vbitcast(simd.vadds(lanes, 64), "uint16")
                    )
                    if not narrow_keys:
                        lanes8, _ = simd.vdintlv(
                            simd.vbitcast(lanes16, "uint8"), simd.vbitcast(simd.vadds(lanes16, 128), "uint8")
                        )
                        selected_bytes = ()
                    if not DIRECT:
                        # Refine the cutoff from the most significant digit. Each
                        # pass sees only keys matching the preceding digits.
                        for digit in tl.static_range(top_digit, -1, -1):
                            hist_low = zero16
                            hist_high = zero16
                            if narrow_keys:
                                # The selected high byte masks the low-byte histogram.
                                if digit == top_digit:
                                    hist_low = upper_lo
                                    hist_high = upper_hi
                                else:
                                    lower = (zero16, zero16)
                                    higher = (zero16, zero16)
                                    for base in range(0, padded, 512):
                                        next_low = ()
                                        next_high = ()
                                        for bank in tl.static_range(2):
                                            off = base + bank * 256
                                            lo8, hi8 = simd.vdintlv(
                                                simd.vbitcast(simd.vlds(keys[off]), "uint8"),
                                                simd.vbitcast(simd.vlds(keys[off + 128]), "uint8"),
                                            )
                                            active = simd.vcmp(hi8, selected_high, op=simd.CMP.EQ)
                                            next_low += (simd.chistv2(lower[bank], lo8, active, 0),)
                                            next_high += (simd.chistv2(higher[bank], lo8, active, 1),)
                                        lower = next_low
                                        higher = next_high
                                    hist_low = simd.vadd(lower[0], lower[1])
                                    hist_high = simd.vadd(higher[0], higher[1])
                            else:
                                # Each 256-lane load contains one byte per input element.
                                for base in range(0, row_n, 256):
                                    last_lane = tl.cast(tl.minimum(255, row_n - base - 1), tl.uint8)
                                    valid8 = simd.vcmps(lanes8, last_lane, op=simd.CMP.LE)
                                    for prior in tl.static_range(top_digit, digit, -1):
                                        previous_byte = simd.vlds(bytes_by_digit[prior, base])
                                        valid8 = simd.vcmp(
                                            previous_byte, selected_bytes[top_digit - prior], mask=valid8
                                        )
                                    digit_bytes = simd.vlds(bytes_by_digit[digit, base])
                                    hist_low = simd.chistv2(hist_low, digit_bytes, valid8, 0)
                                    hist_high = simd.chistv2(hist_high, digit_bytes, valid8, 1)
                            total = simd.vdupv(hist_high, pos=simd.POS.HIGHEST)
                            # Convert the descending rank to an ascending ordinal.
                            # The first cumulative bucket reaching it is the cutoff.
                            target = simd.vadd(simd.vsub(total, rank), one16)
                            below_lo = simd.vsel(simd.vcmp(hist_low, target, op=simd.CMP.LT), one16, zero16)
                            below_hi = simd.vsel(simd.vcmp(hist_high, target, op=simd.CMP.LT), one16, zero16)
                            bucket = simd.vdupv(simd.vreduce(simd.vadd(below_lo, below_hi), "add"))
                            lane16 = simd.vand(bucket, simd.vdup(127, tl.uint16))
                            count = simd.vsel(
                                simd.vcmps(bucket, 128, op=simd.CMP.GE),
                                simd.vselr(hist_high, lane16),
                                simd.vselr(hist_low, lane16),
                            )
                            rank = simd.vsub(rank, simd.vsub(total, count))
                            digit_value = bucket if narrow_keys else simd.vunpack(bucket, tl.uint32)
                            prefix = simd.vor(prefix, simd.vshls(digit_value, digit * 8))
                            if narrow_keys and digit == top_digit:
                                selected_high = simd.vbitcast(simd.vmul(bucket, simd.vdup(257, tl.uint16)), "uint8")
                            if not narrow_keys and digit > 0:
                                repetitions = simd.vmul(bucket, simd.vdup(257, tl.uint16))
                                selected_bytes += (simd.vbitcast(repetitions, "uint8"),)

                        cutoff = simd.vunpack(prefix, tl.uint32) if narrow_keys else prefix
                        strict_end = simd.vsub(simd.vdup(K, tl.uint32), simd.vunpack(rank, tl.uint32))
                        # Pack keys above the cutoff first. Reserve the remaining
                        # slots for the earliest equal keys in this row.
                        strict_pos = zero32
                        equal_pos = strict_end
                        for pair in range(0, compact, 256):
                            for h in tl.static_range(4):
                                base = pair + h * 64
                                if narrow_keys:
                                    # UNPK_B16 zero-extends each key into a 32-bit lane.
                                    key = simd.vbitcast(simd.vlds(keys[base], dist="UNPK_B16"), "uint32")
                                else:
                                    key = simd.vlds(keys[base])
                                index = simd.vadds(lanes, tl.cast(base, tl.uint32))
                                valid = simd.pset(32)
                                if not narrow_keys and (LAST_N or N % 256):
                                    valid = simd.vcmps(index, row_n, op=simd.CMP.LT)
                                greater = simd.vcmp(key, cutoff, mask=valid, op=simd.CMP.GT)
                                equal = simd.vcmp(key, cutoff, mask=valid)
                                greater_count = simd.vdupv(simd.vreduce(one32, "add", mask=greater))
                                equal_count = simd.vdupv(simd.vreduce(one32, "add", mask=equal))
                                strict_offsets = simd.vadd(lanes, strict_pos)
                                equal_offsets = simd.vadd(lanes, equal_pos)
                                strict_mask = simd.vcmp(lanes, greater_count, op=simd.CMP.LT)
                                equal_mask = simd.vcmps(
                                    equal_offsets, K, mask=simd.vcmp(lanes, equal_count, op=simd.CMP.LT), op=simd.CMP.LT
                                )
                                strict_indices = simd.vsqz(index, greater)
                                simd.vscatter(strict_indices, picked, strict_offsets, strict_mask)
                                equal_indices = simd.vsqz(index, equal)
                                simd.vscatter(equal_indices, picked, equal_offsets, equal_mask)
                                strict_pos = simd.vadd(strict_pos, greater_count)
                                equal_pos = simd.vadd(equal_pos, equal_count)

                        simd.membar("VST_VLD")

                    if not SORT:
                        # Gather original values and translate candidate indices
                        # back to positions in the original input during merging.
                        if bits == 16:
                            for start in range(0, K, 128):
                                first = simd.vbitcast(simd.vlds(picked[start]), "uint16")
                                second = simd.vbitcast(simd.vlds(picked[start + 64]), "uint16")
                                selection, _ = simd.vdintlv(first, second)
                                out_mask = simd.vcmps(simd.vadds(lanes16, tl.cast(start, tl.uint16)), K, op=simd.CMP.LT)
                                simd.vsts(
                                    values[start],
                                    simd.vgather(data, selection, out_mask),
                                    dist="NORM_B16",
                                    mask=out_mask,
                                )

                                if previous is not None or TILE_INDICES:
                                    for word in tl.static_range(2):
                                        col = start + word * 64
                                        mask = simd.vcmps(simd.vadds(lanes, tl.cast(col, tl.uint32)), K, op=simd.CMP.LT)
                                        local = simd.vbitcast(first if word == 0 else second, "uint32")
                                        if previous is not None:
                                            orig = simd.vgather(source_indices, local, mask)
                                        else:
                                            orig = simd.vbitcast(
                                                simd.vadds(local, tl.cast((row % GROUPS) * N, tl.uint32)), "int32"
                                            )
                                        simd.vsts(indices[col], orig, mask=mask)
                        if bits == 32 and (previous is not None or TILE_INDICES):
                            for start in range(0, K, 64):
                                out_mask = simd.vcmps(simd.vadds(lanes, tl.cast(start, tl.uint32)), K, op=simd.CMP.LT)
                                selection = simd.vlds(picked[start])
                                simd.vsts(values[start], simd.vgather(data, selection, out_mask), mask=out_mask)
                                if previous is not None:
                                    selection = simd.vbitcast(
                                        simd.vgather(source_indices, selection, out_mask), "uint32"
                                    )
                                elif TILE_INDICES:
                                    selection = simd.vadds(selection, tl.cast((row % GROUPS) * N, tl.uint32))
                                simd.vsts(indices[start], simd.vbitcast(selection, "int32"), mask=out_mask)

                if SORT:
                    # Build FP32 comparison scores and keep original positions
                    # as the proposal payload. Narrow types use an exact encoding.
                    width: tl.constexpr = direct_width
                    scores = tla.alloc((width,), tl.float32, space="ub")
                    positions = tla.alloc((width,), tl.uint32, space="ub")
                    proposals = tla.alloc((2 * width,), tl.float32, space="ub")
                    workspace = tla.alloc((2 * width,), tl.uint32, space="ub")
                    with tla.scope.simd():
                        lanes = simd.vbitcast(simd.vci(0), "uint32")
                        for start in range(0, width, 64):
                            order = simd.vadds(lanes, tl.cast(start, tl.uint32))
                            selected = order if DIRECT else simd.vlds(picked[start])
                            valid = simd.vcmps(order, sort_count, op=simd.CMP.LT)
                            if bits == 32:
                                original = simd.vlds(data[start]) if DIRECT else simd.vgather(data, selected, valid)
                                score = simd.vbitcast(original, "uint32")
                                score = simd.vsel(valid, score, simd.vdup(0xFF800000, tl.uint32))
                            else:
                                original_idx = simd.vbitcast(simd.vgather(source_indices, selected, valid), "uint32")
                                score = simd.vsel(
                                    valid,
                                    simd.vsub(simd.vdup(0x40000000, tl.uint32), original_idx),
                                    simd.vdup(0, tl.uint32),
                                )
                            simd.vsts(scores[start], simd.vbitcast(score, "float32"))
                            simd.vsts(positions[start], simd.vsel(valid, selected, simd.vdup(0xFFFFFFFF, tl.uint32)))
                    tla.sort_pairs(scores, positions, proposals, workspace)
                    if dtype == tl.float32 and sort_count != width:
                        # Padding and genuine worst infinities share a score. Keep
                        # all real positions even if sorting interleaves the two.
                        sorted_positions = tla.alloc((width,), tl.uint32, space="ub")
                        with tla.scope.simd():
                            lane = simd.vbitcast(simd.vci(0), "uint32")
                            written = simd.vdup(0, tl.uint32)
                            for start in range(0, width, 64):
                                _, pos = simd.vdintlv(
                                    simd.vlds(proposals[2 * start]), simd.vlds(proposals[2 * start + 64])
                                )
                                pos = simd.vbitcast(pos, "uint32")
                                real = simd.vcmps(pos, 0xFFFFFFFF, op=simd.CMP.NE)
                                count = simd.vdupv(simd.vreduce(simd.vdup(1, tl.uint32), "add", mask=real))
                                packed_positions = simd.vsqz(pos, real)
                                simd.vscatter(
                                    packed_positions,
                                    sorted_positions,
                                    simd.vadd(lane, written),
                                    simd.vcmp(lane, count, op=simd.CMP.LT),
                                )
                                written = simd.vadd(written, count)
                    # Split the interleaved score/position pairs for output.
                    with tla.scope.simd():
                        lanes = simd.vbitcast(simd.vci(0), "uint32")
                        for start in range(0, K, 64):
                            pair_first = simd.vlds(proposals[2 * start])
                            pair_second = simd.vlds(proposals[2 * start + 64])
                            ordered, index = simd.vdintlv(pair_first, pair_second)
                            ordered = simd.vbitcast(ordered, "uint32")
                            index = simd.vbitcast(index, "uint32")
                            pos = simd.vadds(lanes, tl.cast(start, tl.uint32))
                            valid = simd.vcmps(pos, K, op=simd.CMP.LT)
                            if dtype == tl.float32:
                                if sort_count == width:
                                    value = simd.vbitcast(ordered, "float32")
                                else:
                                    index = simd.vlds(sorted_positions[start])
                                    value = simd.vgather(data, index, valid)
                                simd.vsts(values[start], value, mask=valid)
                            if previous is not None:
                                index = simd.vbitcast(simd.vgather(source_indices, index, valid), "uint32")
                            if WIDE_INDEX:
                                low, high = simd.vintlv(index, simd.vdup(0, tl.uint32))
                                words = simd.vadds(lanes, tl.cast(start * 2, tl.uint32))
                                low_mask = simd.vcmps(words, K * 2, op=simd.CMP.LT)
                                high_mask = simd.vcmps(simd.vadds(words, 64), K * 2, op=simd.CMP.LT)
                                simd.vsts(indices[2 * start], simd.vbitcast(low, "int32"), mask=low_mask)
                                simd.vsts(indices[2 * start + 64], simd.vbitcast(high, "int32"), mask=high_mask)
                            else:
                                simd.vsts(indices[start], simd.vbitcast(index, "int32"), mask=valid)
                if INDEX_ORDER:
                    with tla.scope.simd():
                        for start in range(0, K, 128):
                            p0, a = simd.vdintlv(simd.vlds(proposals[2 * start]), simd.vlds(proposals[2 * start + 64]))
                            p1, b = simd.vdintlv(
                                simd.vlds(proposals[2 * start + 128]), simd.vlds(proposals[2 * start + 192])
                            )
                            local, _ = simd.vdintlv(simd.vbitcast(a, "uint16"), simd.vbitcast(b, "uint16"))
                            lane = simd.vbitcast(simd.vci(0), "uint32")
                            lanes16, _ = simd.vdintlv(
                                simd.vbitcast(lane, "uint16"), simd.vbitcast(simd.vadds(lane, 64), "uint16")
                            )
                            valid = simd.vcmps(simd.vadds(lanes16, tl.cast(start, tl.uint16)), K, op=simd.CMP.LT)
                            simd.vsts(values[start], simd.vgather(data, local, valid), mask=valid)
                if out_values is not None:
                    tla.store_ub_to_gm(values, tla.view(out_values, (K,), offsets=(row * VS,)))
                if previous is None and not SORT and not TILE_INDICES:
                    tla.store_ub_to_gm(
                        tla.subview(picked, (0,), (K,)), tla.view(out_indices, (K,), offsets=(row * IS,))
                    )
                else:
                    tla.store_ub_to_gm(indices, tla.view(out_indices, (K * index_words,), offsets=(row * IS,)))


@tla.jit(do_not_specialize=["batch"])
def _tiled(
    source,
    scratch_v,
    scratch_i,
    values,
    indices,
    counts,
    batch,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    GROUPS: tl.constexpr,
    FP: tl.constexpr,
    ORDER: tl.constexpr,
    VS: tl.constexpr,
    IS: tl.constexpr,
):
    if counts is not None:
        _filter(source, values, indices, counts, batch, N, K, 512, 20480, 16 if K <= 32 else 41, 4)
        tla.sync.sync_all(False)
    _select(
        source,
        scratch_v,
        scratch_i,
        batch * GROUPS,
        TILE,
        K,
        N % TILE,
        False,
        None,
        True,
        False,
        False,
        GROUPS,
        K,
        K,
        False,
        counts,
    )
    tla.sync.sync_all(False)
    _select(
        scratch_v,
        values,
        indices,
        batch,
        GROUPS * K,
        K,
        0,
        FP,
        scratch_i,
        False,
        FP or ORDER,
        False,
        1,
        VS,
        IS,
        ORDER,
        counts,
    )


def _tile_width(batch, n, k, fp, index_order):
    """Bound the number of compiled widths as the request batch changes."""
    if fp:
        return 11264 if k == 512 and n >= 11264 and (not n % 11264 or n % 11264 >= k) else 4096
    if batch == 1 or index_order or n <= 8192:
        return 8192
    if k == 4096:
        return 32768 if n == 32768 else 16384
    # Aim for one wave of tiles, leaving at least K entries in the last tile.
    target = triton.cdiv(n, max(1, 56 // batch))
    if k == 1024 and target >= 8192:
        target = max(11264, target)
    for width in (8192, 11264, 16384, 18944):
        if (target <= width or width == 18944) and (not n % width or n % width >= k):
            return width
    return 8192


def topk(x, k, index_order=False, ret=True):
    batch, n = x.shape
    fp = x.dtype == torch.float32
    chunk = _tile_width(batch, n, k, fp, index_order)
    filtered = fp and n in (155136, 155648) and k <= 100 and batch >= 56 and not index_order
    groups = triton.cdiv(n, chunk)
    if groups > 1 and groups * k <= 8192:
        vs = triton.cdiv(k, 8 if fp else 16) * (8 if fp else 16)
        stride = triton.cdiv(k, 4 if fp else 8) * (4 if fp else 8)
        v = x.new_empty_strided((batch, k), (vs, 1)) if ret else None
        i = x.new_empty_strided((batch, k), (stride, 1), dtype=torch.int64 if fp else torch.int32)
        scratch_v = x.new_empty((batch * groups, k))
        scratch_i = x.new_empty((batch * groups, k), dtype=torch.int32)
        counts = x.new_empty((batch + 56, 8), dtype=torch.int32) if filtered else None
        storage = triton.reinterpret(i, tl.int32) if fp else i
        _tiled[(min(batch * groups, 56),)](
            x,
            scratch_v,
            scratch_i,
            v,
            storage,
            counts,
            batch,
            n,
            k,
            chunk,
            groups,
            fp,
            index_order,
            vs,
            stride * (2 if fp else 1),
            multibuffer=False,
        )
        return v, i
    prev = None
    while True:
        width = min(chunk, n)
        if prev is not None:
            width = min(n, (8192 // k) * k)
        if n <= 8192 and (prev is not None or n <= chunk):
            width = n
        groups = triton.cdiv(n, width)
        last = groups == 1
        wide = fp and last
        rows = batch * groups
        vs = triton.cdiv(k, 8 if fp else 16) * (8 if fp else 16) if last else k
        stride = triton.cdiv(k, 4 if wide else 8) * (4 if wide else 8) if last else k
        v = x.new_empty_strided((rows, k), (vs, 1)) if ret or not last else None
        i = x.new_empty_strided((rows, k), (stride, 1), dtype=torch.int64 if wide else torch.int32)
        storage = triton.reinterpret(i, tl.int32) if wide else i
        if prev is None and not fp and last:
            storage = triton.reinterpret(i, tl.uint32)
        _select[(min(rows, 56),)](
            x,
            v,
            storage,
            rows,
            width,
            k,
            n % width,
            wide,
            prev,
            not last and prev is None,
            SORT=last and (fp or index_order),
            DIRECT=fp and last and n <= 1024 and prev is None,
            GROUPS=groups,
            VS=vs,
            IS=stride * (2 if wide else 1),
            INDEX_ORDER=index_order and last,
            counts=None,
        )
        if last:
            return v, i
        prev = i
        x = v
        n = groups * k
