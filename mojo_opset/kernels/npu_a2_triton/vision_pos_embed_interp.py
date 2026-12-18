"""A2/A3 Triton provider for learned position-table interpolation."""

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_vision_pos_embed_interp import _bilinear_value
from mojo_opset.kernels._npu_vision_pos_embed_interp import _coefficient_fp32
from mojo_opset.kernels._npu_vision_pos_embed_interp import _load_grid
from mojo_opset.kernels._npu_vision_pos_embed_interp import _position_neighbors
from mojo_opset.kernels._npu_vision_pos_embed_interp import _scale
from mojo_opset.kernels._npu_vision_pos_embed_interp import al
from mojo_opset.kernels._npu_vision_pos_embed_interp import launch
from mojo_opset.kernels._npu_vision_pos_embed_interp import load_bitcode

_BITCODE, _DIGEST = load_bitcode("npu_a2")

if _BITCODE:

    @al.register_custom_op
    class mojo_vision_pos_embed_a2:
        symbol = "mojo_vision_pos_embed_a2"
        core = al.CORE.VECTOR
        pipe = (al.PIPE.PIPE_MTE2, al.PIPE.PIPE_MTE3)
        mode = al.MODE.SIMD
        bitcode = _BITCODE

        def __init__(self, *args):
            # Two FP32 input windows, six product rows and two BF16 output tiles.
            self.extra_buffers = [(tl.float32, 22 * 1152 + 128), (tl.bfloat16, 40 * 1152)]

    @al.register_custom_op
    class mojo_vision_pos_embed_bf16_span4:
        core = al.CORE.VECTOR
        pipe = al.PIPE.PIPE_V
        mode = al.MODE.SIMD
        symbol = "mojo_vision_pos_embed_bf16_span4"
        bitcode = _BITCODE

        def __init__(self, top, bottom, dh, col0, base, ws, pad, maxcol, out=None):
            # Pad the four product planes to separate their UB banks.
            elements = 4 * (out.numel + (64 - out.numel % 128) % 128)
            self.extra_buffers = [(tl.float32, elements), (tl.bfloat16, elements)]

    @al.register_custom_op
    class mojo_vision_pos_embed_bf16_integral8:
        core = al.CORE.VECTOR
        pipe = al.PIPE.PIPE_V
        mode = al.MODE.SIMD
        symbol = "mojo_vision_pos_embed_bf16_integral8"
        bitcode = _BITCODE

        def __init__(self, top, bottom, q0, q2, width, edge, out=None):
            self.extra_buffers = [(tl.float32, out.numel * 3 + top.numel // 9 + 64)]


@triton.jit(do_not_specialize=["shape", "hs", "ws"])
def _stream_kernel(
    embed_ptr, output_ptr, shape, hs, ws, G: tl.constexpr, M: tl.constexpr, D: tl.constexpr, BITCODE_HASH: tl.constexpr
):
    h = (shape >> 12) & 4095
    w = shape & 4095
    al.custom(
        "mojo_vision_pos_embed_a2",
        embed_ptr.to(tl.uint64),
        output_ptr.to(tl.uint64),
        tl.program_id(0),
        h,
        w,
        tl.full((), G, tl.int32),
        tl.full((), D, tl.int32),
        tl.num_programs(0),
        hs,
        ws,
    )


@triton.jit(do_not_specialize=["h", "hs"])
def _integral_kernel(
    embed_ptr,
    output_ptr,
    h,
    G: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    hs,
    CORES: tl.constexpr,
    BITCODE_HASH: tl.constexpr,
):
    w = G
    R: tl.constexpr = 8
    for task in range(tl.program_id(0), h * triton.cdiv(G, R), CORES):
        row = task // triton.cdiv(G, R)
        col0 = task % triton.cdiv(G, R) * R
        hr = row.to(tl.float32) * hs
        hf = hr.to(tl.int32)
        hc = tl.minimum(hf + 1, G - 1)
        dh = hr - hf.to(tl.float32)
        source = tl.arange(0, (R + 1) * D)
        top = tl.load(embed_ptr + (hf * G + col0) * D + source, source < (G - col0) * D, 0)
        bottom = tl.load(embed_ptr + (hc * G + col0) * D + source, source < (G - col0) * D, 0)
        value = al.custom(
            "mojo_vision_pos_embed_bf16_integral8",
            top,
            bottom,
            _coefficient_fp32(1.0 - dh),
            _coefficient_fp32(dh),
            tl.full((), D, tl.int32),
            (col0 + R >= w).to(tl.int32),
            out=tl.full((R * D,), 0, tl.bfloat16),
        )
        group = col0 // M + tl.arange(0, R // M)
        features = tl.arange(0, M * D)
        pixel_base = ((row // M) * (w // M) + group[:, None]) * M * M
        address = (pixel_base + row % M * M) * D + features[None, :]
        tl.store(output_ptr + address, value.reshape(R // M, M * D))


@triton.jit(do_not_specialize=["shape", "hs", "ws"])
def _span_kernel(
    embed_ptr,
    output_ptr,
    shape,
    G: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    hs,
    ws,
    CORES: tl.constexpr,
    BITCODE_HASH: tl.constexpr,
):
    # With a horizontal scale <= 3/5, three steps span at most two source intervals.
    S: tl.constexpr = 4
    t = shape >> 24
    h = (shape >> 12) & 4095
    w = shape & 4095
    for task in range(tl.program_id(0), h * (w // 4), CORES):
        row = task // (w // 4)
        col0 = task % (w // 4) * 4
        hr = row.to(tl.float32) * hs
        hf = hr.to(tl.int32)
        hc = tl.minimum(hf + 1, G - 1)
        dh = hr - hf.to(tl.float32)
        base = (col0.to(tl.float32) * ws).to(tl.int32)
        source_cols = tl.arange(0, S)
        features = tl.arange(0, C)
        offsets = (base + source_cols[:, None]) * D + features[None, :]
        mask = (base + source_cols[:, None] < G) & (features[None, :] < D)
        top = tl.load(embed_ptr + hf * G * D + offsets, mask, 0).reshape(S * C)
        bottom = tl.load(embed_ptr + hc * G * D + offsets, mask, 0).reshape(S * C)
        PAD: tl.constexpr = (64 - (4 * C) % 128) % 128
        value = al.custom(
            "mojo_vision_pos_embed_bf16_span4",
            top,
            bottom,
            dh,
            col0,
            base,
            ws,
            tl.full((), PAD, tl.int32),
            tl.full((), G - 1, tl.int32),
            out=tl.full((4 * C,), 0, tl.bfloat16),
        )
        frames = tl.arange(0, 4)
        for j in tl.static_range(4):
            col = col0 + j
            pixel = ((row // M) * (w // M) + col // M) * M * M + row % M * M + col % M
            part = al.extract_slice(value, (j * C,), (C,), (1,))
            repeated = tl.broadcast_to(part[None, :], (4, C))
            tl.store(
                output_ptr + (frames[:, None] * h * w + pixel) * D + features[None, :],
                repeated,
                (frames[:, None] < t) & (features[None, :] < D),
            )


@triton.jit(do_not_specialize=["shape", "hs", "ws"])
def _repeat_kernel(
    embed_ptr, output_ptr, shape, hs, ws, G: tl.constexpr, M: tl.constexpr, D: tl.constexpr, N: tl.constexpr
):
    t = shape >> 24
    h = (shape >> 12) & 4095
    w = shape & 4095
    features = tl.arange(0, D)
    for pixel in range(tl.program_id(0), h * w, tl.num_programs(0)):
        i00, i01, i10, i11, w00, w01, w10, w11 = _position_neighbors(pixel, w, hs, ws, G, M)
        e00 = tl.load(embed_ptr + i00 * D + features)
        e01 = tl.load(embed_ptr + i01 * D + features)
        e10 = tl.load(embed_ptr + i10 * D + features)
        e11 = tl.load(embed_ptr + i11 * D + features)
        value = _bilinear_value(e00, e01, e10, e11, w00, w01, w10, w11, tl.bfloat16)
        frames = tl.arange(0, N)
        addr = (pixel + frames[:, None] * h * w) * D + features[None, :]
        tl.store(output_ptr + addr, tl.broadcast_to(value[None, :], (N, D)), frames[:, None] < t)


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
):
    # Unit horizontal scale lets the four neighbors be read as contiguous
    # spans. The zero-weight neighbors still contribute NaNs and signed zero.
    span: tl.constexpr = (8 // M) * M
    spans_per_row: tl.constexpr = triton.cdiv(G, span)
    for task in range(tl.program_id(0), h * spans_per_row, tl.num_programs(0)):
        row = task // spans_per_row
        col = task % spans_per_row * span
        hr = row.to(tl.float32) * hs
        hf = hr.to(tl.int32)
        hc = tl.minimum(hf + 1, G - 1)
        dh = hr - hf.to(tl.float32)
        features = tl.arange(0, span * D)
        valid = features < (G - col) * D
        right_valid = features < (G - col - 1) * D
        e00 = tl.load(embed_ptr + (hf * G + col) * D + features, valid, other=0)
        e10 = tl.load(embed_ptr + (hc * G + col) * D + features, valid, other=0)
        right_top = tl.load(embed_ptr + (hf * G + col + 1) * D + features, right_valid, other=0)
        right_bottom = tl.load(embed_ptr + (hc * G + col + 1) * D + features, right_valid, other=0)
        e01 = tl.where(right_valid, right_top, e00)
        e11 = tl.where(right_valid, right_bottom, e10)
        zero = tl.full((), 0.0, tl.float32)
        value = _bilinear_value(e00, e01, e10, e11, 1.0 - dh, zero, dh, zero, tl.bfloat16, True)
        group = col // M + tl.arange(0, span // M)
        within = tl.arange(0, M * D)
        pixel = (row // M * (G // M) + group[:, None]) * M * M + row % M * M
        mask = group[:, None] < G // M
        tile = value.reshape(span // M, M * D)
        for frame in range(t):
            frame_start = tl.cast(row_start, tl.int64) + frame.to(tl.int64) * h * G
            tl.store(output_ptr + frame_start * D + pixel * D + within[None, :], tile, mask)


@triton.jit
def _upsample_spans(embed_ptr, output_ptr, t, h, w, hs, ws, G: tl.constexpr, M: tl.constexpr, D: tl.constexpr):
    # At ws <= 2/3, seven steps advance the floor by at most five.
    # Two seven-column windows therefore cover all four neighbors.
    spans = w // 8
    offsets = tl.arange(0, 7 * D)
    for task in range(tl.program_id(0), h * spans, tl.num_programs(0)):
        row = task // spans
        col = task % spans * 8
        hr = row.to(tl.float32) * hs
        hf = hr.to(tl.int32)
        hc = tl.minimum(hf + 1, G - 1)
        dh = hr - hf.to(tl.float32)
        base = (col.to(tl.float32) * ws).to(tl.int32)
        valid = offsets < (G - base) * D
        top = tl.load(embed_ptr + (hf * G + base) * D + offsets, valid, 0).reshape(7, D).to(tl.float32)
        bottom = tl.load(embed_ptr + (hc * G + base) * D + offsets, valid, 0).reshape(7, D).to(tl.float32)

        # Round an entire span at once, preserving the product and sum order.
        result = tl.full((8, D), 0.0, tl.float32)
        for stage in tl.static_range(4):
            products = tl.full((8, D), 0.0, tl.float32)
            source = top if stage < 2 else bottom
            for lane in tl.static_range(8):
                wr = (col + lane).to(tl.float32) * ws
                wf = wr.to(tl.int32)
                wc = tl.minimum(wf + 1, G - 1)
                dw = wr - wf.to(tl.float32)
                w11 = dh * dw
                # Triton-Ascend 3.2 treats a tuple of scalar weights as a
                # tensor. Select the coefficient while unrolling the stages.
                if stage == 0:
                    weight = 1.0 - dh - (dw - w11)
                elif stage == 1:
                    weight = dw - w11
                elif stage == 2:
                    weight = dh - w11
                else:
                    weight = w11
                index = (wf if stage % 2 == 0 else wc) - base
                values = al.extract_slice(source, (index, 0), (1, D), (1, 1))
                product = values * _coefficient_fp32(weight)
                products = al.insert_slice(products, product, (lane, 0), (1, D), (1, 1))
            rounded = products.to(tl.bfloat16).to(tl.float32)
            if stage == 0:
                result = rounded
            else:
                result = (result + rounded).to(tl.bfloat16).to(tl.float32)

        group = col // M + tl.arange(0, 8 // M)
        pixel = (row // M * (w // M) + group[:, None]) * M * M + row % M * M
        indices = pixel * D + tl.arange(0, M * D)[None, :]
        for frame in range(t):
            frame_start = frame.to(tl.int64) * h * w * D
            tl.store(output_ptr + frame_start + indices, result.reshape(8 // M, M * D))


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
    if R == 8:
        _upsample_spans(embed_ptr, output_ptr, t, h, w, hs, ws, G, M, D)
    else:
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


def _launch_bf16(weight, grids, grid, merge):
    t, h, w = grids
    d = weight.shape[1]
    # Pack the runtime grid into one scalar (12 bits each for width and
    # height). This keeps the A2/A3 kernel launch parameters within 64 bytes.
    # Masked repeat stores may form offsets for up to 16 frames.
    if not (1 < grid and 1 < h < 4096 and 1 < w < 4096 and t <= 16 and d <= 1152):
        return None
    if weight.numel() >= 1 << 31 or 16 * h * w * d >= 1 << 31:
        return None
    shape = (t << 24) | (h << 12) | w
    hs, ws = _scale(grid, h), _scale(grid, w)
    upsample = 5 * (grid - 1) <= 3 * (w - 1)
    with torch.npu.device(weight.device):
        cores = get_num_cores()
        if t == 1 and d % 16 == 0 and w == grid and w % 8 == 0 and h * w >= 512:
            kernel = _integral_kernel
            args = (h, grid, merge, d, hs, cores, _DIGEST)
        elif t == 1 and upsample and h >= grid and w % 10 == 0 and d % 128 == 0 and 512 <= h * w <= 16384:
            kernel = _stream_kernel
            args = (shape, hs, ws, grid, merge, d, _DIGEST)
        elif t > 1 and d % 16 == 0:
            kernel = _repeat_kernel
            args = (shape, hs, ws, grid, merge, d, 4 if t <= 4 else 16)
        elif 1 < t <= 4 and upsample and w % 4 == 0 and d <= 1008 and hasattr(al, "extract_slice"):
            kernel = _span_kernel
            args = (shape, grid, merge, d, triton.cdiv(d, 16) * 16, hs, ws, cores, _DIGEST)
        else:
            return None
        output = weight.new_empty((t * h * w, d))
        kernel[(cores,)](weight, output, *args, enable_fp_fusion=False, multibuffer=t > 1)
        return output


@torch.library.custom_op("mojo_npu_triton_a2::vision_pos_embed_interp_batch_fwd", mutates_args=())
def vision_pos_embed_interp_batch_fwd(
    embed_weight: torch.Tensor,
    grids: list[int],
    num_grid_per_side: int,
    m_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    d = embed_weight.shape[1]
    if (
        _BITCODE
        and m_size == 2
        and len(grids) == 3
        and dtype == embed_weight.dtype == torch.bfloat16
        and embed_weight.is_contiguous()
    ):
        output = _launch_bf16(embed_weight, grids, num_grid_per_side, m_size)
        if output is not None:
            return output
    contiguous_features = embed_weight.stride(1) == 1
    block_cols = min(2048, d) if contiguous_features else min(128, triton.next_power_of_2(d))
    width_span = (
        embed_weight.dtype == dtype == torch.bfloat16
        and embed_weight.is_contiguous()
        and num_grid_per_side > 1
        and m_size <= 8
        and d <= 1152
        and d % 16 == 0
    )
    only_width_spans = width_span and all(w == num_grid_per_side for w in grids[2::3])
    upsample = (
        width_span
        # Leave room in the 192 KiB UB for the input windows and temporary
        # copies made by Triton-Ascend 3.2. Wider rows use feature tiles.
        and d <= 896
        and len(grids) == 3
        and 8 % m_size == 0
        and grids[2] % 8 == 0
        and 512 <= grids[1] * grids[2] <= 16384
        and embed_weight.numel() < 1 << 31
        and 3 * (num_grid_per_side - 1) <= 2 * (grids[2] - 1)
        and hasattr(al, "extract_slice")
        and hasattr(al, "insert_slice")
    )
    return launch(
        _single_kernel,
        _batch_kernel,
        embed_weight,
        grids,
        num_grid_per_side,
        m_size,
        dtype,
        block_rows=8 if upsample else 1,
        block_cols=block_cols,
        WIDTH_SPAN=width_span,
        enable_fp_fusion=False,
        multibuffer=not (only_width_spans or upsample),
    )


@vision_pos_embed_interp_batch_fwd.register_fake
def _batch_fake(embed_weight, grids, num_grid_per_side, m_size, dtype):
    total = sum(t * h * w for t, h, w in zip(grids[::3], grids[1::3], grids[2::3]))
    return embed_weight.new_empty((total, embed_weight.shape[1]), dtype=dtype)


def vision_pos_embed_interp_fwd(embed_weight, t, h, w, num_grid_per_side, m_size, dtype):
    return vision_pos_embed_interp_batch_fwd(embed_weight, [t, h, w], num_grid_per_side, m_size, dtype)
