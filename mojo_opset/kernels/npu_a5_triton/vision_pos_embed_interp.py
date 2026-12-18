"""Ascend 950 SIMT provider for learned position-table interpolation."""

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_vision_pos_embed_interp import _bilinear_value
from mojo_opset.kernels._npu_vision_pos_embed_interp import _load_grid
from mojo_opset.kernels._npu_vision_pos_embed_interp import _position_neighbors
from mojo_opset.kernels._npu_vision_pos_embed_interp import al
from mojo_opset.kernels._npu_vision_pos_embed_interp import launch
from mojo_opset.kernels._npu_vision_pos_embed_interp import launch_bf16_span
from mojo_opset.kernels._npu_vision_pos_embed_interp import load_bitcode

_BITCODE, _DIGEST = load_bitcode("npu_a5.sku_950pr")

if _BITCODE:

    @al.register_custom_op
    class mojo_vision_pos_embed_a5:
        core = al.CORE.VECTOR
        pipe = al.PIPE.PIPE_V
        mode = al.MODE.SIMD
        symbol = "mojo_vision_pos_embed_a5"
        bitcode = _BITCODE

        def __init__(self, top, bottom, dh, col0, base, ws, columns, maxcol, out=None):
            pass


@triton.jit(do_not_specialize=["h", "w", "hs", "ws"])
def _vector_kernel(
    embed_ptr, output_ptr, h, w, hs, ws, G: tl.constexpr, M: tl.constexpr, D: tl.constexpr, BITCODE_HASH: tl.constexpr
):
    # Each 16-column span covers complete merge groups. Reuse the same
    # two source windows across all 16 bilinear interpolations.
    spans = w // 16
    for task in range(tl.program_id(0), h * spans, tl.num_programs(0)):
        row = task // spans
        col = task % spans * 16
        hr = row.to(tl.float32) * hs
        hf = hr.to(tl.int32)
        hc = tl.minimum(hf + 1, G - 1)
        dh = hr - hf.to(tl.float32)
        base = (col.to(tl.float32) * ws).to(tl.int32)
        source = tl.arange(0, 12 * D)
        valid = source < (G - base) * D
        top = tl.load(embed_ptr + (hf * G + base) * D + source, valid, 0)
        bottom = tl.load(embed_ptr + (hc * G + base) * D + source, valid, 0)
        value = al.custom(
            "mojo_vision_pos_embed_a5",
            top,
            bottom,
            dh,
            col,
            base,
            ws,
            tl.full((), 16, tl.int32),
            tl.full((), G - 1, tl.int32),
            out=tl.full((16 * D,), 0, tl.bfloat16),
        )
        group = col // M + tl.arange(0, 16 // M)
        pixel = (row // M * (w // M) + group[:, None]) * M * M + row % M * M
        address = pixel * D + tl.arange(0, M * D)[None, :]
        tl.store(output_ptr + address, value.reshape(16 // M, M * D))


@triton.jit
def _interpolate_grid(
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
    R: tl.constexpr,
    C: tl.constexpr,
    GROUP: tl.constexpr,
    FULL_TILES: tl.constexpr,
    SINGLE_FRAME: tl.constexpr,
    UNIT_WIDTH: tl.constexpr,
):
    groups: tl.constexpr = triton.cdiv(D, C * GROUP)
    pixels = h * w
    tiles = tl.cdiv(pixels, R) * groups
    dtype: tl.constexpr = output_ptr.dtype.element_ty
    index_type: tl.constexpr = tl.int32 if FULL_TILES else tl.int64
    store_stride = pixels.to(index_type) * D

    for tile_id in range(tl.program_id(0), tiles, tl.num_programs(0)):
        tile = tile_id.to(tl.uint32)
        pixel = tile // groups * R + tl.arange(0, R).to(tl.uint32)
        feature_group = tile % groups
        if UNIT_WIDTH:
            i00, i01, i10, i11, w00, w01, w10, w11 = _position_neighbors(pixel, G, hs, 1.0, G, M)
        else:
            i00, i01, i10, i11, w00, w01, w10, w11 = _position_neighbors(pixel, w.to(tl.uint32), hs, ws, G, M)
        w00, w01, w10, w11 = w00[:, None], w01[:, None], w10[:, None], w11[:, None]
        p00 = embed_ptr + i00[:, None] * S0
        p01 = embed_ptr + i01[:, None] * S0
        p10 = embed_ptr + i10[:, None] * S0
        p11 = embed_ptr + i11[:, None] * S0
        output_rows = (tl.cast(row_start, index_type) + pixel.to(index_type))[:, None] * D

        # Reuse coordinates across the feature tiles assigned to this program.
        for part in tl.range(GROUP, loop_unroll_factor=GROUP):
            feature = (feature_group * GROUP + part) * C + tl.arange(0, C).to(tl.uint32)
            mask = tl.full((R, C), True, tl.int1)
            if not FULL_TILES:
                mask = mask & (pixel[:, None] < pixels)
            if D % (GROUP * C):
                mask = mask & (feature[None, :] < D)
            columns = feature[None, :] * S1
            e00 = tl.load(p00 + columns, mask, 0)
            e01 = tl.load(p01 + columns, mask, 0)
            e10 = tl.load(p10 + columns, mask, 0)
            e11 = tl.load(p11 + columns, mask, 0)
            value = _bilinear_value(e00, e01, e10, e11, w00, w01, w10, w11, dtype)
            output = output_ptr + output_rows + feature[None, :]
            tl.store(output, value, mask)
            if not SINGLE_FRAME:
                for frame in range(1, t):
                    tl.store(output + frame * store_stride, value, mask)


@triton.jit(do_not_specialize=["t", "h", "w", "hs", "ws"])
def _single_grid_kernel(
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
    FULL_TILES: tl.constexpr,
    SINGLE_FRAME: tl.constexpr,
    UNIT_WIDTH: tl.constexpr,
):
    _interpolate_grid(
        embed_ptr, output_ptr, t, h, w, hs, ws, 0, G, M, D, S0, S1, R, C, GROUP, FULL_TILES, SINGLE_FRAME, UNIT_WIDTH
    )


@triton.jit(do_not_specialize=["grid_count"])
def _batch_grid_kernel(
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
    FULL_TILES: tl.constexpr,
    SINGLE_FRAME: tl.constexpr,
    UNIT_WIDTH: tl.constexpr,
):
    for image in range(grid_count):
        t, h, w, hs, ws, row_start = _load_grid(metadata_ptr, image)
        _interpolate_grid(
            embed_ptr,
            output_ptr,
            t,
            h,
            w,
            hs,
            ws,
            row_start,
            G,
            M,
            D,
            S0,
            S1,
            R,
            C,
            GROUP,
            FULL_TILES,
            SINGLE_FRAME,
            UNIT_WIDTH,
        )


@torch.library.custom_op("mojo_npu_triton_a5::vision_pos_embed_interp_batch_fwd", mutates_args=())
def vision_pos_embed_interp_batch_fwd(
    embed_weight: torch.Tensor,
    grids: list[int],
    num_grid_per_side: int,
    m_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    hidden = embed_weight.shape[1]
    if _BITCODE and len(grids) == 3 and grids[2] % 16 == 0 and 16 % m_size == 0:
        output = launch_bf16_span(
            _vector_kernel, _DIGEST, embed_weight, grids, num_grid_per_side, m_size, dtype, compile_mode="simd"
        )
        if output is not None:
            return output
    block_rows, block_cols = 16, 128
    shapes = list(zip(grids[::3], grids[1::3], grids[2::3]))
    large_grid = any(h * w >= 512 for _, h, w in shapes)
    feature_group = 1
    if large_grid and embed_weight.stride(1) == 1:
        feature_group = min(triton.cdiv(hidden, block_cols), 3 if len(shapes) > 1 else 9)
    # Elide spatial masks only when every image fills its last tile and
    # every frame offset in the concatenated output fits a signed index.
    output_elements = hidden * sum(t * h * w for t, h, w in shapes)
    full_tiles = output_elements < 1 << 31 and all(h * w % block_rows == 0 for _, h, w in shapes)
    return launch(
        _single_grid_kernel,
        _batch_grid_kernel,
        embed_weight,
        grids,
        num_grid_per_side,
        m_size,
        dtype,
        block_rows=block_rows,
        block_cols=block_cols,
        feature_group=feature_group,
        FULL_TILES=full_tiles,
        SINGLE_FRAME=all(t == 1 for t, _, _ in shapes),
        UNIT_WIDTH=all(w == num_grid_per_side for _, _, w in shapes),
        compile_mode="simt_only",
        num_warps=16,
        disable_fma=True,
        enable_fp_fusion=False,
    )


@vision_pos_embed_interp_batch_fwd.register_fake
def _batch_fake(embed_weight, grids, num_grid_per_side, m_size, dtype):
    total = sum(grids[i] * grids[i + 1] * grids[i + 2] for i in range(0, len(grids), 3))
    return embed_weight.new_empty((total, embed_weight.shape[1]), dtype=dtype)


def vision_pos_embed_interp_fwd(embed_weight, t, h, w, num_grid_per_side, m_size, dtype):
    return vision_pos_embed_interp_batch_fwd(embed_weight, [t, h, w], num_grid_per_side, m_size, dtype)
