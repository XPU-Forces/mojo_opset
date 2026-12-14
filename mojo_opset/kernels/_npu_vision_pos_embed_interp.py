# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime grid metadata and shared Triton interpolation math."""

import struct

from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import torch
import triton
import triton.language as tl

from ._npu_triton_utils import get_num_cores

try:
    from triton.language.extra.cann import extension as al
except ImportError:
    al = None


@triton.jit
def _coefficient_fp32(value):
    if len(value.shape) == 0:
        # A2/A3 promote scalar bf16 casts back to f32 without narrowing.
        # Coefficients are finite, so integer round-to-nearest-even preserves
        # the BF16 value without relying on a scalar bf16 representation.
        bits = value.to(tl.uint32, bitcast=True)
        bits = (bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000
        return bits.to(tl.float32, bitcast=True)
    else:
        return value.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _bilinear_value(
    e00,
    e01,
    e10,
    e11,
    w00,
    w01,
    w10,
    w11,
    DTYPE: tl.constexpr,
    ZERO_HORIZONTAL: tl.constexpr = False,
):
    if DTYPE == tl.bfloat16 and e00.dtype == tl.bfloat16:
        if ZERO_HORIZONTAL:
            # Integral width coordinates give exactly zero w01 and w11.
            # Their products, and p00 + p01, are already representable in
            # BF16. The last addend is also zero or NaN, so rounding the
            # preceding sum can wait until the final cast. A sum of BF16
            # values cannot underflow below the smallest BF16 subnormal.
            # Keep every arithmetic operation, including signed-zero/NaN
            # propagation, while avoiding redundant conversion pairs.
            p00 = (_coefficient_fp32(w00) * e00.to(tl.float32)).to(DTYPE).to(tl.float32)
            p01 = w01 * e01.to(tl.float32)
            p10 = (_coefficient_fp32(w10) * e10.to(tl.float32)).to(DTYPE).to(tl.float32)
            p11 = w11 * e11.to(tl.float32)
            partial = (p00 + p01) + p10
            return (partial + p11).to(DTYPE)
        # Explicit narrowing retains four BF16 products and three additions;
        # implicit bf16 arithmetic is otherwise promoted by the backend.
        p00 = (_coefficient_fp32(w00) * e00.to(tl.float32)).to(DTYPE).to(tl.float32)
        p01 = (_coefficient_fp32(w01) * e01.to(tl.float32)).to(DTYPE).to(tl.float32)
        p10 = (_coefficient_fp32(w10) * e10.to(tl.float32)).to(DTYPE).to(tl.float32)
        p11 = (_coefficient_fp32(w11) * e11.to(tl.float32)).to(DTYPE).to(tl.float32)
        partial = (p00 + p01).to(DTYPE).to(tl.float32)
        partial = (partial + p10).to(DTYPE).to(tl.float32)
        return (partial + p11).to(DTYPE)
    elif DTYPE == tl.bfloat16:
        # FP32 tables retain FP32 products, but weights still narrow to BF16.
        return (
            _coefficient_fp32(w00) * e00
            + _coefficient_fp32(w01) * e01
            + _coefficient_fp32(w10) * e10
            + _coefficient_fp32(w11) * e11
        )
    else:
        return w00.to(DTYPE) * e00 + w01.to(DTYPE) * e01 + w10.to(DTYPE) * e10 + w11.to(DTYPE) * e11


@triton.jit
def _position_neighbors(pixel, w, hs, ws, G: tl.constexpr, M: tl.constexpr):
    merge = pixel // (M * M)
    local = pixel % (M * M)
    row = merge // (w // M) * M + local // M
    col = merge % (w // M) * M + local % M
    h_coord = row.to(tl.float32) * hs
    w_coord = col.to(tl.float32) * ws
    hf, wf = h_coord.to(tl.int32), w_coord.to(tl.int32)
    hc, wc = tl.minimum(hf + 1, G - 1), tl.minimum(wf + 1, G - 1)
    dh, dw = h_coord - hf.to(tl.float32), w_coord - wf.to(tl.float32)
    w11 = dh * dw
    w10, w01 = dh - w11, dw - w11
    w00 = 1.0 - dh - w01
    return hf * G + wf, hf * G + wc, hc * G + wf, hc * G + wc, w00, w01, w10, w11


@triton.jit
def _load_grid(metadata_ptr, image):
    grid = metadata_ptr + image * 6
    t = tl.load(grid).to(tl.int32)
    h = tl.load(grid + 1).to(tl.int32)
    w = tl.load(grid + 2).to(tl.int32)
    hs = tl.load(grid + 3).to(tl.int32).to(tl.float32, bitcast=True)
    ws = tl.load(grid + 4).to(tl.int32).to(tl.float32, bitcast=True)
    row_start = tl.load(grid + 5)
    return t, h, w, hs, ws, row_start


def _scale(g, size):
    return (g - 1) / (size - 1) if size > 1 else 0.0


def _scale_bits(scale):
    return struct.unpack("=i", struct.pack("=f", scale))[0]


def load_bitcode(provider):
    """Resolve the optional provider lib once, including its contents in the JIT key."""
    if not all(hasattr(al, name) for name in ("register_custom_op", "custom", "CORE", "PIPE", "MODE")):
        return None, None
    try:
        spec = find_spec(f"mojo_opset_lib.{provider}")
    except ModuleNotFoundError:
        return None, None
    if spec is None or not spec.origin:
        return None, None
    path = Path(spec.origin).with_name("vision_pos_embed_interp.bc")
    if not path.is_file():
        return None, None
    return str(path), sha256(path.read_bytes()).hexdigest()


def launch_bf16_span(kernel, digest, weight, grids, g, m, dtype, **options):
    if (
        grids[0] != 1
        or weight.dtype != torch.bfloat16
        or dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.numel() >= 1 << 31
    ):
        return None
    _, h, w = grids
    d = weight.shape[1]
    # At most 3/5 of a source column per step keeps both windows in bounds
    # even with FP32 rounding at the rightmost pixel.
    if g <= 1 or 5 * (g - 1) > 3 * (w - 1) or not 512 <= h * w <= 16384 or d % 128 or not 0 < d <= 1152:
        return None
    with torch.npu.device(weight.device):
        output = weight.new_empty((h * w, d))
        kernel[(get_num_cores(),)](
            weight,
            output,
            h,
            w,
            _scale(g, h),
            _scale(g, w),
            g,
            m,
            d,
            digest,
            enable_fp_fusion=False,
            multibuffer=False,
            **options,
        )
        return output


def launch(
    single_kernel,
    batch_kernel,
    embed_weight,
    flat_grids,
    g,
    m,
    dtype,
    *,
    block_rows,
    block_cols,
    feature_group=1,
    **kernel_options,
):
    grids = list(zip(flat_grids[::3], flat_grids[1::3], flat_grids[2::3]))
    d = embed_weight.shape[1]
    if not grids:
        return embed_weight.new_empty((0, d), dtype=dtype)

    total_rows = sum(t * h * w for t, h, w in grids)
    feature_tiles = triton.cdiv(triton.cdiv(d, block_cols), feature_group)
    max_tiles = max(triton.cdiv(h * w, block_rows) * feature_tiles for _, h, w in grids)
    tile_args = (g, m, d, *embed_weight.stride(), block_rows, block_cols, feature_group)
    with torch.npu.device(embed_weight.device):
        output = embed_weight.new_empty((total_rows, d), dtype=dtype)
        grid = (min(max_tiles, get_num_cores()),)
        if len(grids) == 1:
            t, h, w = grids[0]
            single_kernel[grid](embed_weight, output, t, h, w, _scale(g, h), _scale(g, w), *tile_args, **kernel_options)
        else:
            # Bitcast the host FP32 scales in the kernel so single and batch
            # use the same rounding without divisions on the device.
            metadata = []
            row_start = 0
            for t, h, w in grids:
                metadata.append((t, h, w, _scale_bits(_scale(g, h)), _scale_bits(_scale(g, w)), row_start))
                row_start += t * h * w
            grid_metadata = torch.tensor(metadata, dtype=torch.int64, device=embed_weight.device)
            batch_kernel[grid](embed_weight, output, grid_metadata, len(grids), *tile_args, **kernel_options)
    return output
