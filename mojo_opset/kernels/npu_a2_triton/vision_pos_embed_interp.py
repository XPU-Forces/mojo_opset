"""A2/A3 Triton provider for learned position-table interpolation."""

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_vision_pos_embed_interp import _bilinear_value
from mojo_opset.kernels._npu_vision_pos_embed_interp import _coefficient_fp32
from mojo_opset.kernels._npu_vision_pos_embed_interp import _grid_neighbors
from mojo_opset.kernels._npu_vision_pos_embed_interp import _load_grid
from mojo_opset.kernels._npu_vision_pos_embed_interp import _position_neighbors
from mojo_opset.kernels._npu_vision_pos_embed_interp import _scale
from mojo_opset.kernels._npu_vision_pos_embed_interp import launch


@triton.jit
def _bf16_pixel(embed_ptr, pixel, w, hs, ws, G: tl.constexpr, M: tl.constexpr, D: tl.constexpr):
    features = tl.arange(0, D)
    i00, i01, i10, i11, w00, w01, w10, w11 = _position_neighbors(pixel, w, hs, ws, G, M)
    e00 = tl.load(embed_ptr + i00 * D + features)
    e01 = tl.load(embed_ptr + i01 * D + features)
    e10 = tl.load(embed_ptr + i10 * D + features)
    e11 = tl.load(embed_ptr + i11 * D + features)
    return _bilinear_value(e00, e01, e10, e11, w00, w01, w10, w11, tl.bfloat16)


@triton.jit
def _write_product(embed_ptr, output_ptr, pixel, index, weight, R: tl.constexpr, D: tl.constexpr, FIRST: tl.constexpr):
    padded: tl.constexpr = triton.cdiv(D, 16) * 16
    features = tl.arange(0, padded)[None, :]
    addresses = embed_ptr + index[:, None] * D + features
    if padded == D:
        samples = tl.load(addresses)
    else:
        samples = tl.load(addresses, features < D, other=0)
    coeff = weight[:, None].to(tl.bfloat16).to(tl.float32)
    product = (coeff * samples.to(tl.float32)).to(tl.bfloat16)
    if padded != D:
        product = tl.extra.cann.extension.extract_slice(product, [0, 0], [R, D], [1, 1])
    dst = output_ptr + pixel * D + tl.arange(0, R * D)
    if FIRST:
        tl.store(dst, product.reshape(R * D))
    else:
        tl.atomic_add(dst, product.reshape(R * D), sem="relaxed")
    return samples.to(tl.int16, bitcast=True).reshape(R * padded)


@triton.jit
def _may_overflow(bits):
    # Any BF16 magnitude >= 2**125 (including Inf/NaN) has all four
    # high exponent bits set. Masking the rest makes the FP16 reduction
    # finite and avoids promoting the whole vector to int32 for tl.max.
    high = bits & tl.full((), 0x7800, tl.int16)
    return tl.max(high.to(tl.float16, bitcast=True), 0) >= 32768.0


@triton.jit
def _scan_source_rows(
    embed_ptr, begin, end, w, hs, G: tl.constexpr, D: tl.constexpr, R: tl.constexpr, EXACT: tl.constexpr
):
    # These consecutive merge blocks can only access rows [first, last].
    first = begin * R // (2 * w) * 2
    last = (end * R - 1) // (2 * w) * 2 + 1
    start = (first.to(tl.float32) * hs).to(tl.int32) * G * D
    stop = tl.minimum((last.to(tl.float32) * hs).to(tl.int32) + 2, G) * G * D
    size: tl.constexpr = 4096 if EXACT else 12 * D
    mask = tl.full((), 0x7FFF, tl.int16)
    peak = tl.full((size,), 0, tl.int16)
    for block in range(start, stop, size):
        offset = block + tl.arange(0, size)
        values = tl.load(embed_ptr + offset, offset < stop, other=0).to(tl.int16, bitcast=True)
        if EXACT:
            peak = tl.maximum(peak, values & mask)
        else:
            peak = peak | values
    # Four products below 2**125 in magnitude cannot overflow a BF16 sum.
    if EXACT:
        return tl.max(peak, 0) >= 0x7E00
    else:
        return _may_overflow(peak)


@triton.jit
def _store_exact_pixels(embed_ptr, output_ptr, begin, end, w, hs, ws, G: tl.constexpr, D: tl.constexpr):
    for pixel in range(begin, end):
        value = _bf16_pixel(embed_ptr, pixel, w, hs, ws, G, 2, D)
        tl.store(output_ptr + pixel * D + tl.arange(0, D), value)


@triton.jit
def _upsample_tiles(embed_ptr, output_ptr, t, h, w, hs, ws, G: tl.constexpr, D: tl.constexpr):
    # Each program owns consecutive 2x2 merge blocks. A store and three
    # ordered BF16 additions round the four products in reference order.
    padded: tl.constexpr = D % 16 != 0
    rows: tl.constexpr = 4 if padded else 8
    lane = tl.arange(0, rows)
    row_in_tile = lane % 4 // 2
    col_in_tile = lane // 4 * 2 + lane % 2
    tiles = h * w // rows
    per_core = tl.cdiv(tiles, tl.num_programs(0))
    begin = tl.program_id(0) * per_core
    end = tl.minimum(tiles, begin + per_core)
    # DMA accumulation may saturate or discard NaNs. Check padded rows
    # before gathering, so the gather and the output stay vectorized.
    if padded:
        unsafe = _scan_source_rows(embed_ptr, begin, end, w, hs, G, D, rows, False)
    else:
        unsafe = False
    if unsafe:
        _store_exact_pixels(embed_ptr, output_ptr, begin * rows, end * rows, w, hs, ws, G, D)
    else:
        bits = tl.full((rows * D,), 0, tl.int16)
        for tile in range(begin, end):
            row = tile // (2 * w // rows) * 2 + row_in_tile
            first_col = tile % (2 * w // rows) * (rows // 2)
            col = first_col + col_in_tile
            i0, i1, i2, i3, a, b, c, d = _grid_neighbors(row, col, hs, ws, G)
            x0 = _write_product(embed_ptr, output_ptr, tile * rows, i0, a, rows, D, True)
            x1 = _write_product(embed_ptr, output_ptr, tile * rows, i1, b, rows, D, False)
            x2 = _write_product(embed_ptr, output_ptr, tile * rows, i2, c, rows, D, False)
            x3 = _write_product(embed_ptr, output_ptr, tile * rows, i3, d, rows, D, False)
            if not padded:
                # Consecutive source columns advance by at most one. Every right
                # neighbor occurs among the left samples or at the end of this run.
                bits = bits | x0 | x2
                if (tile + 1 == end) | (first_col + rows // 2 == w):
                    bits = bits | x1 | x3

        if not padded:
            # OR can combine unrelated exponents. Confirm a possible overflow
            # by scanning the covered rows before repeating the arithmetic.
            if _may_overflow(bits):
                if _scan_source_rows(embed_ptr, begin, end, w, hs, G, D, rows, True):
                    _store_exact_pixels(embed_ptr, output_ptr, begin * rows, end * rows, w, hs, ws, G, D)
    if padded:
        # Copy the rounded first frame in contiguous blocks on its owning core.
        chunk: tl.constexpr = rows * D * 5
        for block in range(begin * rows * D, end * rows * D, chunk):
            pos = block + tl.arange(0, chunk)
            valid = pos < end * rows * D
            data = tl.load(output_ptr + pos, valid, other=0)
            for frame in range(1, t):
                tl.store(output_ptr + pos + frame * h * w * D, data, valid)


@triton.jit
def _interpolate_feature_rows(
    embed_ptr,
    output_ptr,
    t,
    h,
    w,
    hs,
    ws,
    row_start,
    G: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    C: tl.constexpr,
):
    feature_tiles: tl.constexpr = triton.cdiv(D, C)
    spatial_rows = h * w
    for task in range(tl.program_id(0), spatial_rows * feature_tiles, tl.num_programs(0)):
        pixel = task // feature_tiles
        features = task % feature_tiles * C + tl.arange(0, C)
        mask = features < D
        i00, i01, i10, i11, w00, w01, w10, w11 = _position_neighbors(pixel, w, hs, ws, G, M)
        e00 = tl.load(embed_ptr + i00 * S0 + features * S1, mask, other=0)
        e01 = tl.load(embed_ptr + i01 * S0 + features * S1, mask, other=0)
        e10 = tl.load(embed_ptr + i10 * S0 + features * S1, mask, other=0)
        e11 = tl.load(embed_ptr + i11 * S0 + features * S1, mask, other=0)
        value = _bilinear_value(e00, e01, e10, e11, w00, w01, w10, w11, output_ptr.dtype.element_ty)
        output_row = tl.cast(row_start, tl.int64) + pixel
        for frame in range(t):
            frame_row = output_row + frame.to(tl.int64) * spatial_rows
            tl.store(output_ptr + frame_row * D + features, value, mask)


@triton.jit
def _interpolate_width_spans(
    embed_ptr,
    output_ptr,
    t,
    h,
    hs,
    row_start,
    G: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    span_limit: tl.constexpr = 8,
):
    # Read a contiguous span on the left and clamp right neighbors by column.
    # Zero-weight neighbors still contribute NaNs and signed zero.
    span: tl.constexpr = (span_limit // M) * M
    spans_per_row: tl.constexpr = triton.cdiv(G, span)
    for task in range(tl.program_id(0), h * spans_per_row, tl.num_programs(0)):
        row = task // spans_per_row
        col = task % spans_per_row * span
        hr = row.to(tl.float32) * hs
        hf = hr.to(tl.int32)
        hc = tl.minimum(hf + 1, G - 1)
        dh = hr - hf.to(tl.float32)
        features = tl.arange(0, span * D)
        left_top = embed_ptr + (hf * G + col) * D + features
        left_bottom = embed_ptr + (hc * G + col) * D + features
        if G % span:
            valid = features < (G - col) * D
            e00 = tl.load(left_top, valid, other=0)
            e10 = tl.load(left_bottom, valid, other=0)
        else:
            e00 = tl.load(left_top)
            e10 = tl.load(left_bottom)
        right = tl.minimum(col + tl.arange(0, span) + 1, G - 1)
        offsets = right[:, None] * D + tl.arange(0, D)[None, :]
        e01 = tl.load(embed_ptr + hf * G * D + offsets).reshape(span * D)
        e11 = tl.load(embed_ptr + hc * G * D + offsets).reshape(span * D)
        zero = tl.full((), 0.0, tl.float32)
        value = _bilinear_value(e00, e01, e10, e11, 1.0 - dh, zero, dh, zero, tl.bfloat16, True)
        group = col // M + tl.arange(0, span // M)
        within = tl.arange(0, M * D)
        pixel = (row // M * (G // M) + group[:, None]) * M * M + row % M * M
        tile = value.reshape(span // M, M * D)
        for frame in range(t):
            frame_start = tl.cast(row_start, tl.int64) + frame.to(tl.int64) * h * G
            output = output_ptr + frame_start * D + pixel * D + within[None, :]
            if G % span:
                tl.store(output, tile, group[:, None] < G // M)
            else:
                tl.store(output, tile)


@triton.jit
def _vertical_spans(embed_ptr, output_ptr, h, hs, G: tl.constexpr, M: tl.constexpr, D: tl.constexpr):
    # The horizontal weights are zero. Retain one extra column so we can
    # detect exceptional inputs for both right-hand products as well.
    span: tl.constexpr = 4
    columns: tl.constexpr = span + 1
    flags = tl.full((columns * D,), 0, tl.int16)
    for task in range(tl.program_id(0), h * (G // span), tl.num_programs(0)):
        row = task // (G // span)
        col = task % (G // span) * span
        coordinate = row.to(tl.float32) * hs
        top = coordinate.to(tl.int32)
        bottom = tl.minimum(top + 1, G - 1)
        dy = coordinate - top.to(tl.float32)
        indices = tl.minimum(tl.arange(0, columns) + col, G - 1)[:, None] * D + tl.arange(0, D)[None, :]
        upper = tl.load(embed_ptr + top * G * D + indices).reshape(columns * D)
        lower = tl.load(embed_ptr + bottom * G * D + indices).reshape(columns * D)
        hi = tl.extra.cann.extension.extract_slice(upper, [0], [span * D], [1])
        lo = tl.extra.cann.extension.extract_slice(lower, [0], [span * D], [1])
        p0 = (_coefficient_fp32(1.0 - dy) * hi.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        p2 = (_coefficient_fp32(dy) * lo.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        value = (p0 + p2).to(tl.bfloat16)
        # Omitting the two zero terms can affect NaNs and the sign of zero.
        # Nonzero scales here are at least 2**-24, so rounded products can
        # both be zero only when both inputs are tiny (just hi if dy == 0).
        # Subtracting 0x1000 maps tiny magnitudes and Inf/NaN to the high
        # end of the 15-bit magnitude range. OR gives a conservative bound.
        high_bits = upper.to(tl.int16, bitcast=True)
        low_bits = lower.to(tl.int16, bitcast=True)
        bias = tl.full((), 0x1000, tl.int16)
        if dy == 0.0:
            flags = flags | (high_bits - bias) | low_bits
        else:
            flags = flags | ((high_bits | low_bits) - bias)
        group = col // M + tl.arange(0, span // M)
        pixel = (row // M * (G // M) + group[:, None]) * M * M + row % M * M
        tl.store(output_ptr + pixel * D + tl.arange(0, M * D)[None, :], value.reshape(span // M, M * D))
    if tl.max(flags & tl.full((), 0x7FFF, tl.int16), 0) >= 0x6F80:
        _interpolate_width_spans(embed_ptr, output_ptr, 1, h, hs, 0, G, M, D, span)


@triton.jit(do_not_specialize=["shape", "hs", "ws"])
def _packed_kernel(
    embed_ptr,
    output_ptr,
    shape,
    hs,
    ws,
    G: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    UNIT_WIDTH: tl.constexpr,
    UPSAMPLE: tl.constexpr,
):
    t = shape >> 24
    h = (shape >> 12) & 4095
    w = shape & 4095
    if UNIT_WIDTH:
        if G % 4 == 0 and 4 % M == 0:
            _vertical_spans(embed_ptr, output_ptr, h, hs, G, M, D)
        else:
            _interpolate_width_spans(embed_ptr, output_ptr, 1, h, hs, 0, G, M, D)
        return
    if UPSAMPLE:
        _upsample_tiles(embed_ptr, output_ptr, t, h, w, hs, ws, G, D)
        return
    features = tl.arange(0, D)
    for pixel in range(tl.program_id(0), h * w, tl.num_programs(0)):
        value = _bf16_pixel(embed_ptr, pixel, w, hs, ws, G, M, D)
        if N == 1:
            tl.store(output_ptr + pixel * D + features, value)
        else:
            frames = tl.arange(0, N)
            addr = (pixel + frames[:, None] * h * w) * D + features[None, :]
            tl.store(output_ptr + addr, tl.broadcast_to(value[None, :], (N, D)), frames[:, None] < t)


@triton.jit
def _interpolate_image(
    embed_ptr,
    output_ptr,
    t,
    h,
    w,
    hs,
    ws,
    row_start,
    G: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    C: tl.constexpr,
    WIDTH_SPAN: tl.constexpr,
):
    if WIDTH_SPAN:
        if w == G:
            _interpolate_width_spans(embed_ptr, output_ptr, t, h, hs, row_start, G, M, D)
        else:
            _interpolate_feature_rows(embed_ptr, output_ptr, t, h, w, hs, ws, row_start, G, M, D, S0, S1, C)
    else:
        _interpolate_feature_rows(embed_ptr, output_ptr, t, h, w, hs, ws, row_start, G, M, D, S0, S1, C)


@triton.jit(do_not_specialize=["t", "h", "w", "hs", "ws"])
def _single_kernel(
    embed_ptr,
    output_ptr,
    t,
    h,
    w,
    hs,
    ws,
    G: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH_SPAN: tl.constexpr,
):
    _interpolate_image(embed_ptr, output_ptr, t, h, w, hs, ws, 0, G, M, D, S0, S1, C, WIDTH_SPAN)


@triton.jit(do_not_specialize=["grid_count"])
def _batch_kernel(
    embed_ptr,
    output_ptr,
    metadata_ptr,
    grid_count,
    G: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH_SPAN: tl.constexpr,
):
    for image in range(grid_count):
        t, h, w, hs, ws, row_start = _load_grid(metadata_ptr, image)
        _interpolate_image(embed_ptr, output_ptr, t, h, w, hs, ws, row_start, G, M, D, S0, S1, C, WIDTH_SPAN)


@torch.library.custom_op("mojo_npu_triton_a2::vision_pos_embed_interp_batch_fwd", mutates_args=())
def vision_pos_embed_interp_batch_fwd(
    embed_weight: torch.Tensor,
    grids: list[int],
    num_grid_per_side: int,
    m_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    d = embed_weight.shape[1]
    contiguous_features = embed_weight.stride(1) == 1
    block_cols = min(2048, d) if contiguous_features else min(128, triton.next_power_of_2(d))
    compact_bf16 = (
        embed_weight.dtype == dtype == torch.bfloat16
        and embed_weight.is_contiguous()
        and num_grid_per_side > 1
        and m_size <= 8
        and d <= 1152
        and d % 8 == 0
    )
    width_span = compact_bf16 and d % 16 == 0
    # A single spatial lookup can feed all frames. Pack the three runtime
    # sizes into one scalar to fit the A2/A3 launch arguments in 64 bytes.
    if compact_bf16 and len(grids) == 3:
        t, h, w = grids
        g = num_grid_per_side
        frames = 1 if t == 1 else (4 if t <= 4 else 16)
        use_span = width_span and t == 1 and w == g
        if t <= 16 and h < 4096 and w < 4096 and embed_weight.numel() < 1 << 31 and frames * h * w * d < 1 << 31:
            upsample = m_size == 2 and h >= g and g < w <= 2048 and w % 4 == 0
            single_tiles = upsample and width_span and t == 1
            video_tiles = upsample and not width_span and 1 < t <= 4
            vertical = use_span and g % 4 == 0 and 4 % m_size == 0
            shape = (t << 24) | (h << 12) | w
            with torch.npu.device(embed_weight.device):
                output = embed_weight.new_empty((t * h * w, d))
                _packed_kernel[(min(h * w, get_num_cores()),)](
                    embed_weight,
                    output,
                    shape,
                    _scale(g, h),
                    _scale(g, w),
                    g,
                    m_size,
                    d,
                    frames,
                    use_span,
                    single_tiles or video_tiles,
                    enable_fp_fusion=False,
                    multibuffer=vertical or not (use_span or single_tiles),
                )
                return output
    only_width_spans = width_span and all(w == num_grid_per_side for w in grids[2::3])
    return launch(
        _single_kernel,
        _batch_kernel,
        embed_weight,
        grids,
        num_grid_per_side,
        m_size,
        dtype,
        block_rows=1,
        block_cols=block_cols,
        WIDTH_SPAN=width_span,
        enable_fp_fusion=False,
        multibuffer=not only_width_spans,
    )


@vision_pos_embed_interp_batch_fwd.register_fake
def _batch_fake(embed_weight, grids, num_grid_per_side, m_size, dtype):
    total = sum(t * h * w for t, h, w in zip(grids[::3], grids[1::3], grids[2::3]))
    return embed_weight.new_empty((total, embed_weight.shape[1]), dtype=dtype)


def vision_pos_embed_interp_fwd(embed_weight, t, h, w, num_grid_per_side, m_size, dtype):
    return vision_pos_embed_interp_batch_fwd(embed_weight, [t, h, w], num_grid_per_side, m_size, dtype)
