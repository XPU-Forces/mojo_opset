"""Ascend A5 (950) Triton MXFP4 index-cache write + dense query formatting.

The kernel body is migrated byte-for-byte from
``workdir/week5/_write_mxfp4_indexer_cache_kernel/src/write_mxfp4_indexer_cache.py``
(r07 adopted state, SHA256 8ad861ccb0f922ee42456f839253bf0bad2c359b9068971dae30ae41bcdc2333).
Only host-side placement differs: validation stays in the public function and
output allocation plus the launch live behind ``torch.library`` custom ops.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from mojo_opset.kernels.npu_a5_triton.fold_indexer_cache_rows import FOLDED_GROUP_ROWS
from mojo_opset.kernels.npu_a5_triton.fold_indexer_cache_rows import FOLDED_ROW_BYTES

_INDEXER_WIDTH = 128
_GROUP_SIZE = 32
_GROUP_COUNT = _INDEXER_WIDTH // _GROUP_SIZE
_PACKED_WIDTH = _INDEXER_WIDTH // 2
_ROWS_PER_PROGRAM = 16


@triton.jit
def _select_group_value(group, value0, value1, value2, value3):
    return tl.where(
        group == 0,
        value0,
        tl.where(group == 1, value1, tl.where(group == 2, value2, value3)),
    )


@triton.jit
def _ceil_e8m0_scale_byte(scale):
    """Encode ceil(log2(scale)) as a finite E8M0 exponent byte."""
    bits = scale.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    exponent += mantissa != 0
    return tl.minimum(tl.maximum(exponent, 1), 254)


@triton.jit
def _fp4_e2m1_code(value):
    """Match the reference's lower-code tie break and signed-zero encoding."""
    magnitude = tl.minimum(tl.abs(value), 6.0)
    # r07 (#7)：7 次阈值比较 + extui 累加改为分段公式（与 quantize r01/p02 采纳态一致）。
    # 步长 0.5 的段内等价于向下取整到网格：code = min(ceil(2m - 0.5), 4)；
    # m > 2.5 后网格步长变为 1 / 1 / 2，用三段常量覆盖。
    linear = tl.minimum(tl.ceil(magnitude * 2.0 - 0.5), 4.0)
    code = tl.where(
        magnitude <= 2.5,
        linear,
        tl.where(magnitude <= 3.5, 5.0, tl.where(magnitude <= 5.0, 6.0, 7.0)),
    ).to(tl.uint8)
    # Keep a negative-zero code for negative values quantized to zero, exactly
    # like ``_pack_fp4``. IEEE negative zero itself compares equal to zero.
    sign = (value < 0).to(tl.uint8)
    return code | (sign << 3)


@triton.jit
def _write_mxfp4_indexer_cache_kernel(
    input_ptr,
    slots_ptr,
    data_cache_ptr,
    scale_cache_ptr,
    folded_ptr,
    query_sf_ptr,
    head_weight_ptr,
    dense_sf_ptr,
    bf16_weight_ptr,
    Heads: tl.constexpr,
    token_heads,
    total_rows,
    DATA_PAGE_STRIDE,
    DATA_ROW_STRIDE,
    SCALE_PAGE_STRIDE,
    SCALE_ROW_STRIDE,
    folded_page_stride,
    folded_group_stride,
    FoldRows: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    GROUP_COUNT: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    row = tl.program_id(0) * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    row_mask = row < total_rows
    # Index K may be padding while the corresponding decode query is live.
    # Format every query row, independently of the K write mask below.
    if Heads:
        i = row[:, None] * Heads + tl.arange(0, Heads)[None, :]
        packed_sf = tl.load(query_sf_ptr + i, mask=row_mask[:, None])
        tl.store(dense_sf_ptr + i, packed_sf.to(tl.int16), mask=row_mask[:, None])
        packed_scale_word_bits: tl.constexpr = 16
        tl.store(
            dense_sf_ptr + token_heads + i,
            (packed_sf >> packed_scale_word_bits).to(tl.int16),
            mask=row_mask[:, None],
        )
        tl.store(
            bf16_weight_ptr + i,
            tl.load(head_weight_ptr + i, mask=row_mask[:, None]).to(tl.bfloat16),
            mask=row_mask[:, None],
        )
    # Cache page strides can make the byte offset exceed INT32_MAX even when
    # the page index itself fits in int32 (for example, page 16384 with a
    # 128-KiB page starts at byte 2**31).  Widen before multiplying by the
    # strides so Triton performs the address calculation in 64 bits.
    page = tl.load(slots_ptr + row * 2, mask=row_mask, other=-1).to(tl.int64)
    slot = tl.load(slots_ptr + row * 2 + 1, mask=row_mask, other=-1).to(tl.int64)
    valid = (page >= 0) & (slot >= 0) & row_mask
    offsets = tl.arange(0, BLOCK_WIDTH)
    values = tl.load(
        input_ptr + row[:, None] * BLOCK_WIDTH + offsets[None, :],
        mask=row_mask[:, None],
    ).to(tl.float32)
    magnitudes = tl.abs(values)

    grouped = tl.reshape(magnitudes, (ROWS_PER_PROGRAM, GROUP_COUNT, GROUP_SIZE))
    amax = tl.max(grouped, axis=2)
    min_amax = 6.0 * 2.0**-126
    exponents = _ceil_e8m0_scale_byte(tl.maximum(amax, min_amax) / 6.0)

    group_offsets = tl.arange(0, GROUP_COUNT)
    scale_base = page * SCALE_PAGE_STRIDE + slot * SCALE_ROW_STRIDE
    tl.store(
        scale_cache_ptr + scale_base[:, None] + group_offsets[None, :],
        exponents,
        mask=valid[:, None],
    )

    pair_offsets = tl.arange(0, BLOCK_WIDTH // 2)
    even_offsets = pair_offsets * 2
    odd_offsets = even_offsets + 1
    pair_exponent = tl.reshape(
        tl.broadcast_to(
            exponents[:, :, None],
            (ROWS_PER_PROGRAM, GROUP_COUNT, GROUP_SIZE // 2),
        ),
        (ROWS_PER_PROGRAM, BLOCK_WIDTH // 2),
    )
    even_scale = (pair_exponent << 23).to(tl.float32, bitcast=True)
    odd_scale = even_scale
    even = tl.load(
        input_ptr + row[:, None] * BLOCK_WIDTH + even_offsets[None, :],
        mask=row_mask[:, None],
    ).to(tl.float32) / even_scale
    odd = tl.load(
        input_ptr + row[:, None] * BLOCK_WIDTH + odd_offsets[None, :],
        mask=row_mask[:, None],
    ).to(tl.float32) / odd_scale
    packed = (_fp4_e2m1_code(even) & 0x0F) | ((_fp4_e2m1_code(odd) & 0x0F) << 4)
    data_base = page * DATA_PAGE_STRIDE + slot * DATA_ROW_STRIDE
    tl.store(
        data_cache_ptr + data_base[:, None] + pair_offsets[None, :],
        packed,
        mask=valid[:, None],
    )
    if FoldRows:
        group = slot // FoldRows
        lane = slot % FoldRows
        group_base = folded_ptr + page * folded_page_stride + group * folded_group_stride
        key_bytes = BLOCK_WIDTH // 2
        tl.store(
            group_base[:, None] + lane[:, None] * key_bytes + pair_offsets[None, :],
            packed,
            mask=valid[:, None],
        )
        tl.store(
            group_base[:, None]
            + FoldRows * key_bytes
            + lane[:, None] * GROUP_COUNT
            + group_offsets[None, :],
            exponents,
            mask=valid[:, None],
        )


def _write_mxfp4_indexer_cache_impl(
    x, slots, data_cache, scale_cache, folded, query_sf, weights, dense_sf, bf16_weights, heads
):
    if x.shape[0] == 0:
        return
    _write_mxfp4_indexer_cache_kernel[
        ((x.shape[0] + _ROWS_PER_PROGRAM - 1) // _ROWS_PER_PROGRAM,)
    ](
        x,
        slots,
        data_cache,
        scale_cache,
        folded,
        query_sf,
        weights,
        dense_sf,
        bf16_weights,
        heads,
        heads * x.shape[0] if heads else 0,
        x.shape[0],
        data_cache.stride(0),
        data_cache.stride(1),
        scale_cache.stride(0),
        scale_cache.stride(1),
        folded.stride(0) if folded is not None else 0,
        folded.stride(1) if folded is not None else 0,
        FoldRows=FOLDED_GROUP_ROWS if folded is not None else 0,
        BLOCK_WIDTH=_INDEXER_WIDTH,
        GROUP_SIZE=_GROUP_SIZE,
        GROUP_COUNT=_GROUP_COUNT,
        ROWS_PER_PROGRAM=_ROWS_PER_PROGRAM,
    )


@torch.library.custom_op(
    "mojo_npu_triton_a5::write_mxfp4_indexer_cache",
    mutates_args=("data_cache", "scale_cache", "folded", "dense_sf", "bf16_weights"),
)
def _write_mxfp4_indexer_cache_leaf(
    x: torch.Tensor,
    slots: torch.Tensor,
    data_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    folded: Optional[torch.Tensor],
    query_sf: Optional[torch.Tensor],
    weights: Optional[torch.Tensor],
    dense_sf: Optional[torch.Tensor],
    bf16_weights: Optional[torch.Tensor],
    heads: int,
) -> None:
    _write_mxfp4_indexer_cache_impl(
        x, slots, data_cache, scale_cache, folded, query_sf, weights, dense_sf, bf16_weights, heads
    )


@_write_mxfp4_indexer_cache_leaf.register_fake
def _write_mxfp4_indexer_cache_fake(
    x, slots, data_cache, scale_cache, folded, query_sf, weights, dense_sf, bf16_weights, heads
) -> None:
    return None


def write_mxfp4_indexer_cache_fwd(x, slots, data_cache, scale_cache, folded, query_sf, weights, heads):
    x = x.contiguous()
    slots = slots.contiguous()
    dense_sf = bf16_weights = None
    if heads:
        numel = weights.numel()
        dense_sf = torch.empty_strided((numel, 2), (1, numel), dtype=torch.int16, device=weights.device)
        bf16_weights = torch.empty_like(weights, dtype=torch.bfloat16)
    _write_mxfp4_indexer_cache_leaf(
        x, slots, data_cache, scale_cache, folded, query_sf, weights, dense_sf, bf16_weights, heads
    )
    return None if dense_sf is None else (dense_sf, bf16_weights)
