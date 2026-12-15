"""A5 Triton provider for the MXFP4 indexer query quantizer."""

import torch
import triton
import triton.language as tl

_INDEXER_WIDTH = 128
_GROUP_SIZE = 32
# r01/p02 (#6)：group 索引用右移代替整除（操作数非负、除数为 2 的幂，逐位等价）。
_GROUP_SHIFT = _GROUP_SIZE.bit_length() - 1
_GROUP_COUNT = _INDEXER_WIDTH // _GROUP_SIZE
_PACKED_WIDTH = _INDEXER_WIDTH // 2
# r01/p01 (#3 分核)：每 program 处理的行数，用于摊薄每行的标量地址与同步固定开销。
# r01/p01b (#12 Grid 形状特化)：按 rows 分档。rows/R 低于 A5 的 vector_core_num 时
# 并行度不足（p01 实测 R=64 在 1536 行只有 24 program，回退 23%），故小 rows 用 32。
_ROWS_PER_PROGRAM_SMALL = 32
_ROWS_PER_PROGRAM_LARGE = 64
_DEFAULT_VECTOR_CORES = 56  # Ascend950PR_9579 实测 vector_core_num
_vector_cores: dict[int, int] = {}


def _vector_core_count(index: int) -> int:
    if index not in _vector_cores:
        try:
            cores = int(torch.npu.get_device_properties(index).vector_core_num)
        except Exception:
            cores = 0
        _vector_cores[index] = cores if cores > 0 else _DEFAULT_VECTOR_CORES
    return _vector_cores[index]


def _rows_per_program(rows: int, device: torch.device) -> int:
    index = device.index if device.index is not None else torch.npu.current_device()
    if rows >= _ROWS_PER_PROGRAM_LARGE * _vector_core_count(index):
        return _ROWS_PER_PROGRAM_LARGE
    return _ROWS_PER_PROGRAM_SMALL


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
    # r01/p02 (#6)：7 次阈值比较 + extui 累加改为分段公式。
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
def _quantize_mxfp4_indexer_kernel(
    input_ptr,
    data_ptr,
    scale_ptr,
    n_rows,
    BLOCK_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    GROUP_SHIFT: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    row_offsets = tl.program_id(0) * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    row_mask = row_offsets < n_rows
    cols = tl.arange(0, BLOCK_WIDTH)
    row_base = row_offsets[:, None] * BLOCK_WIDTH
    values = tl.load(
        input_ptr + row_base + cols[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    # r01/p04 (#11)：even/odd 两次载入提前到归约之前，让 3 组 DMA 与归约/编码 overlap，
    # 而不是串行等待在 scale 计算之后。数据流与数值不变，只改发射顺序。
    pair_offsets = tl.arange(0, BLOCK_WIDTH // 2)
    even_offsets = pair_offsets * 2
    odd_offsets = even_offsets + 1
    even_raw = tl.load(
        input_ptr + row_base + even_offsets[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    odd_raw = tl.load(
        input_ptr + row_base + odd_offsets[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    magnitudes = tl.abs(values)

    amax0 = tl.max(tl.where(cols[None, :] < GROUP_SIZE, magnitudes, 0.0), axis=1)
    amax1 = tl.max(
        tl.where((cols[None, :] >= GROUP_SIZE) & (cols[None, :] < 2 * GROUP_SIZE), magnitudes, 0.0),
        axis=1,
    )
    amax2 = tl.max(
        tl.where((cols[None, :] >= 2 * GROUP_SIZE) & (cols[None, :] < 3 * GROUP_SIZE), magnitudes, 0.0),
        axis=1,
    )
    amax3 = tl.max(tl.where(cols[None, :] >= 3 * GROUP_SIZE, magnitudes, 0.0), axis=1)

    # The eager golden computes ceil(log2(max(amax, 6*2^-126) / 6)).
    # Dividing the minimum by six yields the smallest finite E8M0 scale.
    min_amax = 6.0 * 2.0**-126
    scale0 = tl.maximum(amax0, min_amax) / 6.0
    scale1 = tl.maximum(amax1, min_amax) / 6.0
    scale2 = tl.maximum(amax2, min_amax) / 6.0
    scale3 = tl.maximum(amax3, min_amax) / 6.0

    exponent0 = _ceil_e8m0_scale_byte(scale0)
    exponent1 = _ceil_e8m0_scale_byte(scale1)
    exponent2 = _ceil_e8m0_scale_byte(scale2)
    exponent3 = _ceil_e8m0_scale_byte(scale3)
    packed_scale = exponent0 | (exponent1 << 8) | (exponent2 << 16) | (exponent3 << 24)
    tl.store(scale_ptr + row_offsets, packed_scale, mask=row_mask)

    even_group = (even_offsets >> GROUP_SHIFT)[None, :]
    odd_group = (odd_offsets >> GROUP_SHIFT)[None, :]
    even_exponent = _select_group_value(
        even_group,
        exponent0[:, None],
        exponent1[:, None],
        exponent2[:, None],
        exponent3[:, None],
    )
    odd_exponent = _select_group_value(
        odd_group,
        exponent0[:, None],
        exponent1[:, None],
        exponent2[:, None],
        exponent3[:, None],
    )
    even_scale = (even_exponent << 23).to(tl.float32, bitcast=True)
    odd_scale = (odd_exponent << 23).to(tl.float32, bitcast=True)
    even = even_raw / even_scale
    odd = odd_raw / odd_scale
    even_code = _fp4_e2m1_code(even)
    odd_code = _fp4_e2m1_code(odd)
    packed = (even_code & 0x0F) | ((odd_code & 0x0F) << 4)
    tl.store(
        data_ptr + row_offsets[:, None] * (BLOCK_WIDTH // 2) + pair_offsets[None, :],
        packed,
        mask=row_mask[:, None],
    )


@torch.library.custom_op("mojo_npu_triton_a5::quantize_mxfp4_indexer_fwd", mutates_args=())
def quantize_mxfp4_indexer_fwd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _quantize_mxfp4_indexer_infer_impl(x)


@quantize_mxfp4_indexer_fwd.register_fake
def _quantize_mxfp4_indexer_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    data = x.new_empty((*x.shape[:-1], _PACKED_WIDTH), dtype=torch.uint8)
    scale = x.new_empty((*x.shape[:-1], _GROUP_COUNT), dtype=torch.uint8)
    return data, scale


def _quantize_mxfp4_indexer_infer_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous 128-wide rows to packed E2M1 and E8M0 scales.

    The result preserves the caller's leading dimensions: data has a final
    width of 64 bytes and scale has a final width of four bytes.
    """
    contiguous = x.contiguous()
    rows = contiguous.numel() // _INDEXER_WIDTH
    data_i8 = torch.empty((rows, _PACKED_WIDTH), dtype=torch.int8, device=x.device)
    packed_scale = torch.empty((rows,), dtype=torch.int32, device=x.device)
    if rows:
        rows_per_program = _rows_per_program(rows, x.device)
        _quantize_mxfp4_indexer_kernel[(triton.cdiv(rows, rows_per_program),)](
            contiguous,
            data_i8,
            packed_scale,
            rows,
            BLOCK_WIDTH=_INDEXER_WIDTH,
            GROUP_SIZE=_GROUP_SIZE,
            GROUP_SHIFT=_GROUP_SHIFT,
            ROWS_PER_PROGRAM=rows_per_program,
        )
    leading_shape = tuple(x.shape[:-1])
    data = data_i8.view(torch.uint8).reshape(*leading_shape, _PACKED_WIDTH)
    scale = packed_scale.view(torch.uint8).reshape(*leading_shape, _GROUP_COUNT)
    return data, scale
