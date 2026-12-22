"""Tests for functions.indexer_k_norm_rope_store: FP8 values at tolerance, scales
and untouched bytes exact (``_check``)."""

import math
import struct

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from mojo_opset.kernels.torch.indexer_k_norm_rope_store import indexer_k_norm_rope_store_fwd
from tests._checks import _relocate_callable
from tests._checks import assert_bitwise_equal
from tests._checks import assert_close
from tests._checks import assert_dual_close
from tests._compile import compile_fullgraph

HEAD_SIZE = 128
ROPE_DIM = 64
RECORD_BYTES = HEAD_SIZE + 4
MAX_POS = 4096
EPS = 1e-20
FP8_DTYPE = torch.float8_e4m3fn
FP8_TOL = (2.0**-3, 2.0**-3)
# Rows past num_tokens in k_pre and positions hold NaN and a position outside the table.
PAD_ROWS = 3

# Token counts on both sides of the tile thresholds (48, 512), with tails in the last
# 8- and 16-row tiles (103, 257, 300, 511, 513, 527), and production sizes.
SHAPE_CASES = [
    ("T1", 1),
    ("T17", 17),
    ("T47", 47),
    ("T48", 48),
    ("T103", 103),
    ("T257", 257),
    ("T300", 300),
    ("T511", 511),
    ("T512", 512),
    ("T513", 513),
    ("T527", 527),
    ("T2048", 2048),
    ("T8192", 8192),
]


def _case(
    num_tokens,
    compress_ratio,
    scale_fmt="fp32",
    block_size=64,
    page_pad=0,
    index_dtype=torch.int64,
    table_dtype=torch.float32,
    weight_dtype=torch.bfloat16,
    seed=0,
    kind="scatter",
    slots=None,
    pages=None,
    random_backing=True,
):
    """CPU inputs; the op reads the first ``num_tokens`` rows of ``k_pre``. ``kind`` picks
    the slots: ``scatter`` (random, every 7th from 5 skipped), ``garbage`` (skipped rows
    hold NaN and an out-of-table position), ``all_skip``, ``run`` (page-table order),
    ``solid`` (every token writes), ``non_tail`` (nothing written)."""
    g = torch.Generator().manual_seed(seed)
    k_pre = torch.randn(num_tokens + PAD_ROWS, HEAD_SIZE, generator=g).to(torch.bfloat16)
    weight = torch.randn(HEAD_SIZE, generator=g).to(weight_dtype)
    positions = torch.randint(0, MAX_POS, (num_tokens + PAD_ROWS,), generator=g, dtype=index_dtype)
    angles = torch.randn(MAX_POS, ROPE_DIM // 2, generator=g)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).to(table_dtype)
    pages = 2 * num_tokens // block_size + 2 if pages is None else pages
    page_elems = block_size * RECORD_BYTES + page_pad
    if slots is None:
        slots = torch.randperm(pages * block_size, generator=g)[:num_tokens].to(index_dtype)
        if kind in ("scatter", "garbage") and num_tokens >= 7:
            slots[5::7] = -1
        elif kind == "all_skip":
            slots.fill_(-1)
        elif kind == "run":
            # Slots follow the page table: consecutive inside a page, pages in random order.
            need = num_tokens // block_size + 1
            page_of = torch.randperm(pages, generator=g)[:need]
            slots = (
                page_of[torch.arange(num_tokens) // block_size] * block_size + torch.arange(num_tokens) % block_size
            ).to(index_dtype)
            slots[5::37] = -1
    if kind == "non_tail":
        positions[:num_tokens] = (positions[:num_tokens] // compress_ratio) * compress_ratio
    if num_tokens == 1:
        # A single-token batch is a group tail.
        positions[0] = compress_ratio - 1
    backing = torch.randint(0, 256, (pages * page_elems,), generator=g, dtype=torch.uint8) if random_backing else None
    if kind == "garbage":
        skipped = (slots[:num_tokens] < 0) | ((positions[:num_tokens] + 1) % compress_ratio != 0)
        assert 0 < int(skipped.sum()) < num_tokens
        k_pre[:num_tokens][skipped] = float("nan")
        positions[:num_tokens][skipped] = MAX_POS + 10
    positions[num_tokens:] = MAX_POS + 10
    k_pre[num_tokens:] = float("nan")
    return dict(
        num_tokens=num_tokens,
        compress_ratio=compress_ratio,
        scale_fmt=scale_fmt,
        block_size=block_size,
        pages=pages,
        page_elems=page_elems,
        k_pre=k_pre,
        positions=positions,
        cos_sin=cos_sin,
        weight=weight,
        slots=slots,
        backing=backing,
    )


def _cache_view(case, backing):
    pages, page_elems, block_size = case["pages"], case["page_elems"], case["block_size"]
    return backing.view(pages, page_elems).as_strided((pages, block_size, RECORD_BYTES), (page_elems, RECORD_BYTES, 1))


def _active(case, device):
    num_tokens = case["num_tokens"]
    positions = case["positions"][:num_tokens].to(device)
    slots = case["slots"].to(device)
    return ((slots >= 0) & ((positions + 1) % case["compress_ratio"] == 0)).nonzero().flatten()


def _cells(case, index, device):
    slots = case["slots"].to(device)[index].long()
    page_base = (slots // case["block_size"]) * case["page_elems"]
    row = slots % case["block_size"]
    value = page_base[:, None] + row[:, None] * HEAD_SIZE + torch.arange(HEAD_SIZE, device=device)
    scale = page_base[:, None] + case["block_size"] * HEAD_SIZE + row[:, None] * 4 + torch.arange(4, device=device)
    return value, scale


def _skip_without_fp8(target, implementation, call):
    if target.startswith("npu.a2") and implementation != "torch":
        pytest.skip("910B (A2) has no FP8 cast: indexer_k_norm_rope_store is not registered there")
    return call()


def _call(implementation, target, case, backing, device):
    def invoke():
        return F.indexer_k_norm_rope_store(
            case["k_pre"].to(device),
            case["positions"].to(device),
            case["cos_sin"].to(device),
            case["weight"].to(device),
            EPS,
            _cache_view(case, backing),
            case["slots"].to(device),
            case["compress_ratio"],
            scale_fmt=case["scale_fmt"],
            implementation=implementation,
        )

    return _skip_without_fp8(target, implementation, invoke)


def _scale_values(scale_bytes, scale_fmt):
    if scale_fmt == "mxfp8":
        return torch.exp2(scale_bytes[:, 0].to(torch.float32) - 127)
    return scale_bytes.contiguous().view(torch.float32)[:, 0]


def _is_pow2_scale(scale_bytes, scale_fmt):
    if scale_fmt == "mxfp8":
        return ((scale_bytes == scale_bytes[:, :1]).all(dim=-1)) & (scale_bytes[:, 0] != 0xFF)
    bits = scale_bytes.contiguous().view(torch.int32)[:, 0]
    exponent = (bits >> 23) & 0xFF
    return ((bits & 0x7FFFFF) == 0) & (exponent != 0) & (exponent != 0xFF)


def _check(actual, expected, case, device):
    """Values within the FP8 tolerance, scales and all other bytes exact; a differing
    scale passes when both scales are finite powers of two and the dequantized
    values match."""
    index = _active(case, device)
    value, scale = _cells(case, index, device)
    actual, expected = actual.view(-1), expected.view(-1)
    actual_values = actual[value].view(FP8_DTYPE).float()
    expected_values = expected[value].view(FP8_DTYPE).float()
    actual_scale, expected_scale = actual[scale], expected[scale]
    same_scale = (actual_scale == expected_scale).all(dim=-1)
    assert_close(
        actual_values[same_scale],
        expected_values[same_scale],
        rtol=FP8_TOL[0],
        atol=FP8_TOL[1],
        name="values",
    )
    other = ~same_scale
    if bool(other.any()):
        actual_scale, expected_scale = actual_scale[other].cpu(), expected_scale[other].cpu()
        fmt = case["scale_fmt"]
        pow2 = _is_pow2_scale(actual_scale, fmt) & _is_pow2_scale(expected_scale, fmt)
        assert bool(pow2.all()), f"scale bytes differ on {int((~pow2).sum())} tokens that are not powers of two"
        ratio = (_scale_values(actual_scale, fmt) / _scale_values(expected_scale, fmt))[:, None]
        assert_close(
            actual_values[other].cpu() * ratio,
            expected_values[other].cpu(),
            rtol=FP8_TOL[0],
            atol=FP8_TOL[1],
            name="values with a differing scale",
        )
    differing = actual != expected
    differing[value] = False
    differing[scale] = False
    assert not bool(differing.any()), "bytes outside the written cells differ"


def _run(implementation, target, case, device, expect_written=True):
    actual = case["backing"].to(device)
    expected = case["backing"].to(device)
    returned = _call(implementation, target, case, actual, device)
    _call("torch", target, case, expected, device)
    assert returned.data_ptr() == actual.data_ptr()
    if expect_written:
        assert _active(case, device).numel() > 0
    _check(actual, expected, case, device)
    return actual


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("compress_ratio", [1, 2], ids=["cr1", "cr2"])
@pytest.mark.parametrize("num_tokens", [case[1] for case in SHAPE_CASES], ids=[case[0] for case in SHAPE_CASES])
def test_indexer_k_norm_rope_store_shapes(accuracy_backend, num_tokens, compress_ratio):
    implementation, target, device = accuracy_backend
    _run(implementation, target, _case(num_tokens, compress_ratio, seed=num_tokens), device)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens", [1, 17, 2048], ids=["T1", "T17", "T2048"])
@pytest.mark.parametrize("scale_fmt", ["fp32", "mxfp8"])
def test_indexer_k_norm_rope_store_scale_formats(accuracy_backend, num_tokens, scale_fmt):
    implementation, target, device = accuracy_backend
    _run(implementation, target, _case(num_tokens, 2, scale_fmt=scale_fmt, seed=3), device)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("page_pad", [0, 512], ids=["tight", "padded"])
@pytest.mark.parametrize("block_size", [1, 8, 64, 128], ids=["block1", "block8", "block64", "block128"])
def test_indexer_k_norm_rope_store_page_geometry(accuracy_backend, block_size, page_pad):
    implementation, target, device = accuracy_backend
    _run(implementation, target, _case(300, 2, block_size=block_size, page_pad=page_pad, seed=block_size), device)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens", [17, 300], ids=["T17", "T300"])
def test_indexer_k_norm_rope_store_page_table_slots(accuracy_backend, num_tokens):
    implementation, target, device = accuracy_backend
    _run(implementation, target, _case(num_tokens, 1, kind="run", block_size=64, page_pad=128, seed=5), device)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens", [17, 300], ids=["T17", "T300"])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_indexer_k_norm_rope_store_index_dtypes(accuracy_backend, num_tokens, index_dtype):
    implementation, target, device = accuracy_backend
    _run(implementation, target, _case(num_tokens, 2, index_dtype=index_dtype, seed=7), device)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("table_dtype", [torch.float32, torch.bfloat16], ids=["cos_sin_fp32", "cos_sin_bf16"])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32], ids=["weight_bf16", "weight_fp32"])
def test_indexer_k_norm_rope_store_table_dtypes(accuracy_backend, table_dtype, weight_dtype):
    implementation, target, device = accuracy_backend
    for num_tokens in (17, 300):
        _run(
            implementation,
            target,
            _case(num_tokens, 2, table_dtype=table_dtype, weight_dtype=weight_dtype, seed=11),
            device,
        )


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens", [17, 300], ids=["T17", "T300"])
def test_indexer_k_norm_rope_store_input_layouts(accuracy_backend, num_tokens):
    implementation, target, device = accuracy_backend
    case = _case(num_tokens, 2, seed=13)
    # The wide buffers live on the device: a host-to-device copy of a sliced view comes out contiguous.
    k_pre = torch.zeros(num_tokens + PAD_ROWS, 256, dtype=torch.bfloat16, device=device)
    k_pre[:, :HEAD_SIZE] = case["k_pre"].to(device)
    case["k_pre"] = k_pre[:, :HEAD_SIZE]
    table = torch.zeros(MAX_POS + 8, 128, dtype=case["cos_sin"].dtype, device=device)
    table[:MAX_POS, :ROPE_DIM] = case["cos_sin"].to(device)
    case["cos_sin"] = table[:, :ROPE_DIM]
    assert case["k_pre"].stride(0) == 256 and case["cos_sin"].stride(0) == 128
    _run(implementation, target, case, device)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("kind", ["all_skip", "non_tail", "garbage"])
def test_indexer_k_norm_rope_store_skipped_tokens(accuracy_backend, kind):
    implementation, target, device = accuracy_backend
    for num_tokens in (17, 300):
        case = _case(num_tokens, 2, kind=kind, block_size=64, page_pad=128, seed=17 + num_tokens)
        untouched = kind in ("all_skip", "non_tail")
        actual = _run(implementation, target, case, device, expect_written=not untouched)
        if untouched:
            assert torch.equal(actual, case["backing"].to(device))


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens", [17, 300], ids=["T17", "T300"])
@pytest.mark.parametrize("scale_fmt", ["fp32", "mxfp8"])
def test_indexer_k_norm_rope_store_zero_rows(accuracy_backend, num_tokens, scale_fmt):
    implementation, target, device = accuracy_backend
    case = _case(num_tokens, 1, scale_fmt=scale_fmt, seed=19)
    case["k_pre"][:num_tokens].zero_()
    actual = _run(implementation, target, case, device)
    value, scale = _cells(case, _active(case, device), device)
    if scale_fmt == "fp32":
        expected_scale = torch.tensor(list(struct.pack("<f", 2.0**-22)), dtype=torch.uint8, device=device)
    else:
        expected_scale = torch.full((4,), 127 - 22, dtype=torch.uint8, device=device)
    assert torch.equal(actual.view(-1)[scale], expected_scale.expand(scale.shape))
    assert bool((actual.view(-1)[value] & 0x7F == 0).all())


def _boundary_rows(count, weight, seed):
    """Rows whose normed head value lands just at the ``224 * 2**k`` bf16 code with the
    tail safely below it, so the scale boundary is hit deterministically; returns
    ``(rows, columns, k)``."""
    g = torch.Generator().manual_seed(seed)
    rows, columns, exponents = [], [], []
    while len(rows) < count:
        candidates = torch.randn(4096, HEAD_SIZE, generator=g).to(torch.bfloat16)
        x = candidates.double()
        normed = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * weight.double()
        head_value, column = normed[:, :ROPE_DIM].abs().max(-1)
        # A rotated pair keeps its norm, so the tail can reach the largest pair norm.
        even, odd = normed[:, ROPE_DIM::2], normed[:, ROPE_DIM + 1 :: 2]
        tail_value = (even.square() + odd.square()).sqrt().amax(-1)
        mantissa = head_value / torch.exp2(head_value.log2().floor())
        grid = (mantissa - 1) * 128
        # Just above the 224 code, or just below it (in the last fifth of the 223 bin).
        on_boundary = ((grid.floor() == 224 - 128) & (grid - 96 < 0.2)) | (
            (grid.floor() == 223 - 128) & (grid - 95 > 0.8)
        )
        # The tail stays 3% below the head value, which is the absmax on both sides.
        keep = on_boundary & (tail_value < 0.97 * head_value)
        for i in keep.nonzero().flatten().tolist():
            rows.append(candidates[i])
            columns.append(int(column[i]))
            # absmax = 224 * 2**k, so the scale is 2**(k - 1).
            exponents.append(int(head_value[i].log2().floor()) - 7)
    return torch.stack(rows[:count]), torch.tensor(columns[:count]), exponents[:count]


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens", [17, 96], ids=["T17", "T96"])
@pytest.mark.parametrize("scale_fmt", ["fp32", "mxfp8"])
def test_indexer_k_norm_rope_store_scale_boundary(accuracy_backend, num_tokens, scale_fmt):
    implementation, target, device = accuracy_backend
    # Every row writes, so each boundary row is checked and the cells reshape to [num_tokens, HEAD_SIZE].
    case = _case(num_tokens, 1, scale_fmt=scale_fmt, seed=23, kind="solid")
    rows, columns, exponents = _boundary_rows(num_tokens, case["weight"], seed=29)
    case["k_pre"][:num_tokens] = rows
    base_weight = case["weight"].double()
    exponents = torch.tensor(exponents, device=device)
    columns = columns.to(device)
    # Scale exponent of row r after the weight is scaled by 2**s: exponents[r] + s - 1.
    # s keeps every row inside [-22, 12].
    for s in range(-21 - int(exponents.min()), 14 - int(exponents.max())):
        case["weight"] = (base_weight * 2.0**s).to(torch.bfloat16)
        actual = _run(implementation, target, case, device)
        index = _active(case, device)
        value, scale = _cells(case, index, device)
        scale_exponent = exponents + s - 1
        if scale_fmt == "fp32":
            expected_scale = torch.tensor(
                [list(struct.pack("<f", 2.0**e)) for e in scale_exponent.cpu().tolist()], dtype=torch.uint8
            ).to(device)
        else:
            expected_scale = (127 + scale_exponent).to(torch.uint8)[:, None].expand(-1, 4)
        assert torch.equal(actual.view(-1)[scale], expected_scale), f"scale at weight scale 2**{s}"
        # absmax / scale = 448: the fp8 code 0x7E with the sign of the value.
        largest = actual.view(-1)[value].view(num_tokens, HEAD_SIZE)[torch.arange(num_tokens, device=device), columns]
        assert bool((largest & 0x7F == 0x7E).all()), f"largest value at weight scale 2**{s}"


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("scale_fmt", ["fp32", "mxfp8"])
def test_indexer_k_norm_rope_store_check_differing_scale(accuracy_backend, scale_fmt):
    implementation, target, device = accuracy_backend
    case = _case(300, 2, scale_fmt=scale_fmt, seed=31)
    actual = case["backing"].to(device)
    expected = case["backing"].to(device)
    _call(implementation, target, case, actual, device)
    _call("torch", target, case, expected, device)
    _check(actual, expected, case, device)
    # Requantize every third written token at twice the scale: halved codes, same dequantized values.
    written = _active(case, device)
    index = written[1::3]
    value, scale = _cells(case, index, device)
    flat = actual.view(-1)
    flat[value] = (flat[value].view(FP8_DTYPE).float() / 2.0).to(FP8_DTYPE).view(torch.uint8)
    if scale_fmt == "fp32":
        scales = _scale_values(flat[scale].cpu(), scale_fmt) * 2.0
        flat[scale] = scales[:, None].contiguous().view(torch.uint8).to(device)
    else:
        flat[scale] += 1
    _check(actual, expected, case, device)
    # A requantized code of magnitude >= 64 zeroed out must fail the rescaled comparison.
    requant = flat[value].view(FP8_DTYPE).float()
    token, column = (requant.abs() >= 64).nonzero()[0].tolist()
    broken = actual.clone()
    broken.view(-1)[value[token, column]] = 0
    with pytest.raises(AssertionError):
        _check(broken, expected, case, device)
    # A non-power-of-two scale must fail the power-of-two gate.
    broken = actual.clone()
    scale_one = _cells(case, index[:1], device)[1]
    if scale_fmt == "fp32":
        scales = _scale_values(broken.view(-1)[scale_one].cpu(), scale_fmt) * 1.5
        broken.view(-1)[scale_one] = scales[:, None].contiguous().view(torch.uint8).to(device)
    else:
        broken.view(-1)[scale_one[:, :1]] += 1
    with pytest.raises(AssertionError, match="not powers of two"):
        _check(broken, expected, case, device)
    # A code of magnitude >= 64 zeroed out at an unchanged scale must fail the exact comparison.
    broken = actual.clone()
    value_one = _cells(case, written[:1], device)[0]
    codes = broken.view(-1)[value_one].view(FP8_DTYPE).float()
    column = (codes[0].abs() >= 64).nonzero()[0, 0].item()
    broken.view(-1)[value_one[0, column]] = 0
    with pytest.raises(AssertionError):
        _check(broken, expected, case, device)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens", [17, 300, 2048], ids=["T17", "T300", "T2048"])
@pytest.mark.parametrize("scale_fmt", ["fp32", "mxfp8"])
def test_indexer_k_norm_rope_store_special_values(accuracy_backend, num_tokens, scale_fmt):
    implementation, target, device = accuracy_backend
    case = _case(num_tokens, 1, scale_fmt=scale_fmt, seed=31)
    for token, column, special in [
        (0, 0, float("nan")),
        (1, 5, float("nan")),
        (2, 9, float("inf")),
        (3, 70, float("-inf")),
        (4, 127, float("inf")),
        (6, 5, float("nan")),  # NaN and inf in one row
        (6, 90, float("inf")),
        (num_tokens - 2, 100, float("nan")),  # the last tile
    ]:
        case["k_pre"][token, column] = special
    assert {0, 1, 2, 3, 4, 6, num_tokens - 2} <= set(_active(case, device).tolist())
    weight = case["weight"]
    # An inf weight on a rope column gives every row an infinite absmax; on a
    # norm column only that cell is non-finite, as in the reference.
    for column, bad_weight in [(None, None), (71, float("inf")), (3, float("inf")), (80, float("nan"))]:
        case["weight"] = weight.clone()
        if column is not None:
            case["weight"][column] = bad_weight
        actual = case["backing"].to(device)
        expected = case["backing"].to(device)
        _call(implementation, target, case, actual, device)
        _call("torch", target, case, expected, device)
        index = _active(case, device)
        value, scale = _cells(case, index, device)
        actual, expected = actual.view(-1), expected.view(-1)
        nan = torch.isnan(actual[value].view(FP8_DTYPE).float())
        assert torch.equal(nan, torch.isnan(expected[value].view(FP8_DTYPE).float())), column
        assert_close(
            actual[value][~nan].view(FP8_DTYPE).float(),
            expected[value][~nan].view(FP8_DTYPE).float(),
            rtol=FP8_TOL[0],
            atol=FP8_TOL[1],
            name="values",
        )
        if scale_fmt == "mxfp8":
            assert torch.equal(actual[scale], expected[scale]), column
        else:
            actual_scale = actual[scale].view(torch.float32)
            expected_scale = expected[scale].view(torch.float32)
            finite = ~torch.isnan(actual_scale) & ~torch.isnan(expected_scale)
            assert torch.equal(torch.isnan(actual_scale), torch.isnan(expected_scale)), column
            assert torch.equal(actual_scale[finite], expected_scale[finite]), column


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_indexer_k_norm_rope_store_large_cache(accuracy_backend, index_dtype):
    implementation, target, device = accuracy_backend
    block_size, page_elems = 64, 64 * RECORD_BYTES
    pages = 2**31 // page_elems + 3
    last_page = [(pages - 1) * block_size + i for i in (0, 5, 63)]
    slots = torch.tensor([3, 65, block_size - 1] + last_page, dtype=index_dtype)
    case = _case(
        6, 1, index_dtype=index_dtype, block_size=block_size, slots=slots, pages=pages, seed=37, random_backing=False
    )
    assert case["page_elems"] * pages >= 2**31
    actual = torch.randint(0, 256, (pages * page_elems,), dtype=torch.uint8, device=device)
    expected = actual.clone()
    _call(implementation, target, case, actual, device)
    _call("torch", target, case, expected, device)
    _check(actual, expected, case, device)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
def test_indexer_k_norm_rope_store_empty_batch(accuracy_backend):
    implementation, target, device = accuracy_backend
    case = _case(0, 2, seed=41)
    backing = case["backing"].to(device)
    before = backing.clone()
    returned = F.indexer_k_norm_rope_store(
        case["k_pre"].to(device),
        case["positions"].to(device)[:0],
        case["cos_sin"].to(device),
        case["weight"].to(device),
        EPS,
        _cache_view(case, backing),
        case["slots"].to(device),
        2,
        implementation=implementation,
    )
    assert case["slots"].numel() == 0 and case["k_pre"].shape == (PAD_ROWS, HEAD_SIZE)
    assert returned.data_ptr() == backing.data_ptr()
    assert torch.equal(backing, before)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
def test_indexer_k_norm_rope_store_fp4_cache_unsupported(accuracy_backend):
    implementation, _, device = accuracy_backend
    case = _case(17, 2, seed=43)
    with pytest.raises(NotImplementedError, match="MXFP4"):
        F.indexer_k_norm_rope_store(
            case["k_pre"].to(device),
            case["positions"].to(device),
            case["cos_sin"].to(device),
            case["weight"].to(device),
            EPS,
            _cache_view(case, case["backing"].to(device)),
            case["slots"].to(device),
            2,
            use_fp4_cache=True,
            implementation=implementation,
        )


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
def test_indexer_k_norm_rope_store_a2_declaration(accuracy_backend):
    implementation, target, device = accuracy_backend
    if not (target.startswith("npu.a2") and implementation in (None, "triton")):
        pytest.skip("A2 declaration")
    case = _case(17, 2, seed=47)
    with pytest.raises((LookupError, NotImplementedError)):
        F.indexer_k_norm_rope_store(
            case["k_pre"].to(device),
            case["positions"].to(device),
            case["cos_sin"].to(device),
            case["weight"].to(device),
            EPS,
            _cache_view(case, case["backing"].to(device)),
            case["slots"].to(device),
            2,
            implementation=implementation,
        )


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "broken,match",
    [
        ("scale_fmt", "scale_fmt must be one of"),
        ("k_pre_dtype", "k_pre must be a bf16"),
        ("k_pre_width", "k_pre must be a bf16"),
        ("k_pre_stride", "k_pre must have unit column stride"),
        ("positions_dtype", "positions must be a 1D int32/int64"),
        ("positions_ndim", "positions must be a 1D int32/int64"),
        ("positions_device", "must be on the k_pre device"),
        ("slots_dtype", "kv_slot_mapping must be a 1D int32/int64"),
        ("slots_length", "kv_slot_mapping cannot be longer"),
        ("cos_sin_shape", "cos_sin_cache must be an \\[max_pos, 64\\]"),
        ("cos_sin_dtype", "cos_sin_cache must be an fp32/bf16"),
        ("cos_sin_stride", "cos_sin_cache must have unit column stride"),
        ("weight_shape", "rms_norm_weight must be a \\[128\\]"),
        ("weight_dtype", "rms_norm_weight must be a bf16/fp32"),
        ("weight_stride", "rms_norm_weight must be contiguous"),
        ("compress_ratio", "compress_ratio must be 1 or 2"),
        ("cache_ndim", "k_cache must be a uint8 \\[pages, block_size, 132\\]"),
        ("cache_dtype", "k_cache must be a uint8 \\[pages, block_size, 132\\]"),
        ("cache_record_stride", "unit stride within a record and a 132-byte row stride"),
        ("cache_page_small", "page stride must be a multiple of 4 and at least"),
        ("cache_page_unaligned", "page stride must be a multiple of 4 and at least"),
    ],
)
def test_indexer_k_norm_rope_store_rejects_invalid_inputs(accuracy_backend, broken, match):
    implementation, _, device = accuracy_backend
    case = _case(64, 2, seed=53)
    pages, page_elems, block_size = case["pages"], case["page_elems"], case["block_size"]
    # Broken layouts are built on the device: a copy would turn them contiguous.
    k_pre = case["k_pre"].to(device)
    cos_sin = case["cos_sin"].to(device)
    weight = case["weight"].to(device)
    backing = case["backing"].to(device)
    args = dict(
        k_pre=k_pre,
        positions=case["positions"].to(device),
        cos_sin_cache=cos_sin,
        rms_norm_weight=weight,
        rms_norm_eps=EPS,
        k_cache=_cache_view(case, backing),
        kv_slot_mapping=case["slots"].to(device),
        compress_ratio=2,
        scale_fmt="fp32",
    )
    if broken == "scale_fmt":
        args["scale_fmt"] = "ue8m0"
    elif broken == "k_pre_dtype":
        args["k_pre"] = k_pre.float()
    elif broken == "k_pre_width":
        args["k_pre"] = k_pre[:, :64].contiguous()
    elif broken == "k_pre_stride":
        wide = torch.zeros(k_pre.shape[0], 2 * HEAD_SIZE, dtype=torch.bfloat16, device=device)
        wide[:, ::2] = k_pre
        args["k_pre"] = wide[:, ::2]
    elif broken == "positions_dtype":
        args["positions"] = args["positions"].float()
    elif broken == "positions_ndim":
        args["positions"] = args["positions"].unsqueeze(0)
    elif broken == "positions_device":
        args["positions"] = args["positions"].cpu()
    elif broken == "slots_dtype":
        args["kv_slot_mapping"] = args["kv_slot_mapping"].to(torch.int16)
    elif broken == "slots_length":
        args["kv_slot_mapping"] = torch.zeros(k_pre.shape[0] + 1, dtype=torch.int64, device=device)
    elif broken == "cos_sin_shape":
        args["cos_sin_cache"] = cos_sin[:, :32].contiguous()
    elif broken == "cos_sin_dtype":
        args["cos_sin_cache"] = cos_sin.to(torch.float16)
    elif broken == "cos_sin_stride":
        wide = torch.zeros(MAX_POS, 2 * ROPE_DIM, dtype=torch.float32, device=device)
        wide[:, ::2] = cos_sin
        args["cos_sin_cache"] = wide[:, ::2]
    elif broken == "weight_shape":
        args["rms_norm_weight"] = weight[:64]
    elif broken == "weight_dtype":
        args["rms_norm_weight"] = weight.to(torch.float16)
    elif broken == "weight_stride":
        wide = torch.zeros(2 * HEAD_SIZE, dtype=torch.bfloat16, device=device)
        wide[::2] = weight
        args["rms_norm_weight"] = wide[::2]
    elif broken == "compress_ratio":
        args["compress_ratio"] = 3
    elif broken == "cache_ndim":
        args["k_cache"] = args["k_cache"][0]
    elif broken == "cache_dtype":
        args["k_cache"] = args["k_cache"].view(torch.int8)
    elif broken == "cache_record_stride":
        wide = torch.zeros(pages, block_size * (RECORD_BYTES + 4), dtype=torch.uint8, device=device)
        args["k_cache"] = wide.as_strided(
            (pages, block_size, RECORD_BYTES), (block_size * (RECORD_BYTES + 4), RECORD_BYTES + 4, 1)
        )
    elif broken == "cache_page_small":
        args["k_cache"] = backing.view(pages, page_elems).as_strided(
            (pages, block_size, RECORD_BYTES), ((block_size - 1) * RECORD_BYTES, RECORD_BYTES, 1)
        )
    elif broken == "cache_page_unaligned":
        padded = torch.zeros(pages * (page_elems + 2), dtype=torch.uint8, device=device)
        args["k_cache"] = padded.view(pages, page_elems + 2).as_strided(
            (pages, block_size, RECORD_BYTES), (page_elems + 2, RECORD_BYTES, 1)
        )
    with pytest.raises(ValueError, match=match):
        F.indexer_k_norm_rope_store(**args, implementation=implementation)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.bitwise
@pytest.mark.parametrize("num_tokens", [300, 2048], ids=["T300", "T2048"])
def test_indexer_k_norm_rope_store_bitwise(accuracy_backend, num_tokens):
    implementation, target, device = accuracy_backend
    case = _case(num_tokens, 2, seed=59)
    first = case["backing"].to(device)
    second = case["backing"].to(device)
    _call(implementation, target, case, first, device)
    _call(implementation, target, case, second, device)
    assert_bitwise_equal(first, second)
    _call(implementation, target, case, second, device)
    assert_bitwise_equal(first, second)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
def test_indexer_k_norm_rope_store_dispatch_paths(accuracy_backend, monkeypatch):
    """Dispatch by token count and cache page extent; the padded cache checks the extent guard."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu.a5"):
        pytest.skip("A5 Triton dispatch")
    preload("indexer_k_norm_rope_store", implementation="triton", target=target)
    from mojo_opset.kernels.npu_a5_triton import indexer_k_norm_rope_store as provider

    launches = []

    class _Recorder:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append(
                    (self.name, grid[0], kwargs.get("RPP"), kwargs.get("num_warps"), kwargs.get("compile_mode"))
                )

            return launch

    monkeypatch.setattr(provider, "_indexer_k_norm_rope_store_rows", _Recorder("tile"))
    monkeypatch.setattr(provider, "_indexer_k_norm_rope_quant_store_kernel", _Recorder("token"))
    case = _case(8192, 2, seed=61)
    block_size = case["block_size"]
    assert case["page_elems"] % 4 == 0
    k_pre, positions = case["k_pre"].to(device), case["positions"].to(device)
    cos_sin, weight = case["cos_sin"].to(device), case["weight"].to(device)
    slots = case["slots"].to(device)
    small = _cache_view(case, case["backing"].to(device))
    # 2**31 bytes or more: the page offsets need 64 bits.
    big_pages = 2**31 // case["page_elems"] + 1
    big = torch.empty(big_pages * case["page_elems"], dtype=torch.uint8, device=device)
    assert big.numel() >= 2**31
    big = big.view(big_pages, case["page_elems"]).as_strided(
        (big_pages, block_size, RECORD_BYTES), (case["page_elems"], RECORD_BYTES, 1)
    )
    # Padded stride: the page extent crosses 2**31 while the logical count stays below it.
    padded_elems = case["page_elems"] + 512
    padded_pages = 2**31 // padded_elems + 1
    assert padded_pages * padded_elems >= 2**31
    assert padded_pages * case["page_elems"] < 2**31
    padded = torch.empty(padded_pages * padded_elems, dtype=torch.uint8, device=device)
    padded = padded.view(padded_pages, padded_elems).as_strided(
        (padded_pages, block_size, RECORD_BYTES), (padded_elems, RECORD_BYTES, 1)
    )
    caches = {"small": small, "big": big, "padded": padded}
    tiles = {"small": (8, 4), "large": (16, 8)}
    for num_tokens, cache, path, tile in [
        (0, "small", None, None),
        (1, "small", "token", None),
        (47, "small", "token", None),
        (48, "small", "tile", "small"),
        (103, "small", "tile", "small"),
        (511, "small", "tile", "small"),
        (512, "small", "tile", "large"),
        (527, "small", "tile", "large"),
        (8192, "small", "tile", "large"),
        (48, "big", "token", None),
        (8192, "big", "token", None),
        (48, "padded", "token", None),
        (8192, "padded", "token", None),
    ]:
        launches.clear()
        F.indexer_k_norm_rope_store(
            k_pre,
            positions,
            cos_sin,
            weight,
            EPS,
            caches[cache],
            slots[:num_tokens],
            2,
            implementation="triton",
        )
        if path is None:
            expected = []
        elif path == "token":
            expected = [("token", num_tokens, None, 1, None)]
        else:
            rpp, warps = tiles[tile]
            expected = [("tile", -(-num_tokens // rpp), rpp, warps, "simt_only")]
        assert launches == expected, (num_tokens, cache, launches)


@pytest.mark.api("functions.indexer_k_norm_rope_store")
def test_indexer_k_norm_rope_store_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith(("npu.a2", "npu.a5")):
        pytest.skip("NPU Triton fake metadata")
    if target.startswith("npu.a2"):
        pytest.skip("910B (A2) has no FP8 cast: indexer_k_norm_rope_store is not registered there")
    preload("indexer_k_norm_rope_store", implementation="triton", target=target)
    namespace = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    case = _case(8, 2, block_size=8, seed=67)
    torch.library.opcheck(
        namespace.indexer_k_norm_rope_store_fwd.default,
        (
            case["k_pre"].to(device),
            case["positions"].to(device),
            case["cos_sin"].to(device),
            case["weight"].to(device),
            EPS,
            _cache_view(case, case["backing"].to(device)),
            case["slots"].to(device),
            2,
            False,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_indexer_k_norm_rope_store_compiled(accuracy_backend, backend):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU Triton compile contract")
    implementation = implementation or "triton"
    preload("indexer_k_norm_rope_store", implementation=implementation)
    case = _case(300, 2, seed=71)
    k_pre, positions = case["k_pre"].to(device), case["positions"].to(device)
    cos_sin, weight, slots = case["cos_sin"].to(device), case["weight"].to(device), case["slots"].to(device)

    def run(cache, k_pre, positions, cos_sin, weight, slots):
        F.indexer_k_norm_rope_store(
            k_pre, positions, cos_sin, weight, EPS, cache, slots, 2, implementation=implementation
        )
        return (cache,)

    inputs = (k_pre, positions, cos_sin, weight, slots)

    def compiled(backing):
        return compile_fullgraph(run, backend=backend)(_cache_view(case, backing), *inputs)

    try:
        eager_backing = case["backing"].to(device)
        (eager,) = _skip_without_fp8(target, implementation, lambda: run(_cache_view(case, eager_backing), *inputs))
        compiled_backing = case["backing"].to(device)
        (actual,) = _skip_without_fp8(target, implementation, lambda: compiled(compiled_backing))
        assert_bitwise_equal(actual, eager)
    finally:
        torch._dynamo.reset()


def _fp8_code_order(tensor):
    """Monotonic integer per FP8 codeword (sign-magnitude: negatives count down from -0)."""
    code = tensor.cpu().view(torch.uint8).to(torch.int32)
    return torch.where(code >= 0x80, 0x80 - code, code)


def _decode_records(cache, case, device):
    value, scale = _cells(case, _active(case, device), device)
    flat = cache.view(-1)
    codes = flat[value].cpu().view(FP8_DTYPE)
    scale_f32 = _scale_values(flat[scale].cpu(), case["scale_fmt"])
    return codes, codes.float() * scale_f32[:, None], scale_f32


@pytest.mark.api("functions.indexer_k_norm_rope_store")
@pytest.mark.accuracy
@pytest.mark.parametrize("distribution", ["standard", "large_mean"], ids=["standard", "large_mean"])
@pytest.mark.parametrize(
    "num_tokens,scale_fmt",
    [(17, "fp32"), (300, "fp32"), (17, "mxfp8"), (300, "mxfp8")],
    ids=["T17-fp32", "T300-fp32", "T17-mxfp8", "T300-mxfp8"],
)
def test_indexer_k_norm_rope_store_dual_reference(accuracy_backend, num_tokens, scale_fmt, distribution):
    """Three-way check against the torch reference at the input dtype and at fp32; off a
    scale boundary all three agree, on it the scale takes either reference's side."""
    implementation, target, device = accuracy_backend
    case = _case(num_tokens, 2, scale_fmt=scale_fmt, seed=83)
    if distribution == "large_mean":
        g = torch.Generator().manual_seed(89)
        case["k_pre"][:num_tokens] = (torch.randn(num_tokens, HEAD_SIZE, generator=g) * 0.5 + 256.0).to(torch.bfloat16)
        case["weight"] = (torch.rand(HEAD_SIZE, generator=g) * 2.0 - 0.5).to(torch.bfloat16)

    reference_b = _relocate_callable(indexer_k_norm_rope_store_fwd, golden_dtype=None)
    reference_g = _relocate_callable(indexer_k_norm_rope_store_fwd, golden_dtype=torch.float32)
    mx = scale_fmt == "mxfp8"

    actual = case["backing"].to(device)
    _call(implementation, target, case, actual, device)
    base_cache = _cache_view(case, case["backing"].clone())
    reference_b(
        case["k_pre"],
        case["positions"],
        case["cos_sin"],
        case["weight"],
        EPS,
        base_cache,
        case["slots"],
        case["compress_ratio"],
        mx,
    )
    gold_cache = _cache_view(case, case["backing"].clone())
    reference_g(
        case["k_pre"].float(),
        case["positions"],
        case["cos_sin"],
        case["weight"].float(),
        EPS,
        gold_cache,
        case["slots"],
        case["compress_ratio"],
        mx,
    )

    assert _active(case, device).numel() > 0
    y_codes, y_deq, y_scale = _decode_records(actual, case, device)
    b_codes, b_deq, b_scale = _decode_records(base_cache, case, "cpu")
    g_codes, g_deq, g_scale = _decode_records(gold_cache, case, "cpu")

    agree = b_scale == g_scale
    assert torch.equal(y_scale[agree], b_scale[agree]), "scale differs from both references off the boundary"
    on_baseline, on_golden = y_scale == b_scale, y_scale == g_scale
    assert bool((on_baseline | on_golden).all()), "scale takes neither side on a boundary token"
    y_order = _fp8_code_order(y_codes)
    assert_close(y_order[on_baseline], _fp8_code_order(b_codes)[on_baseline], rtol=0, atol=1, name="quantized")
    y_values = y_codes.float()
    b_values = b_codes.float() * (b_scale / y_scale)[:, None]
    g_values = g_codes.float() * (g_scale / y_scale)[:, None]
    assert_dual_close(y_values, b_values, g_values, FP8_DTYPE, name="quantized", allow_fp32_golden=True)
    assert_dual_close(y_deq, b_deq, g_deq, FP8_DTYPE, name="dequantized", allow_fp32_golden=True)

    backing_flat = case["backing"].view(-1)
    for cache, label in ((actual, "candidate"), (base_cache, "baseline"), (gold_cache, "golden")):
        cache_device = cache.device
        value_cells, scale_cells = _cells(case, _active(case, cache_device), cache_device)
        differing = cache.view(-1) != backing_flat.to(cache_device)
        differing[value_cells] = False
        differing[scale_cells] = False
        assert not bool(differing.any()), f"{label} wrote bytes outside the written cells"


def _oracle_backing(case):
    """Per-token transcription of the definition, with the scale exponent from libm."""
    expected = case["backing"].clone()
    compress_ratio, block_size, page_elems = case["compress_ratio"], case["block_size"], case["page_elems"]
    cos_sin = case["cos_sin"].float()
    weight = case["weight"].float()
    for token in range(case["num_tokens"]):
        slot, position = int(case["slots"][token]), int(case["positions"][token])
        if slot < 0 or (position + 1) % compress_ratio:
            continue
        k = case["k_pre"][token].float()
        k = k * torch.rsqrt(k.square().mean() + EPS)
        k = (k * weight).to(torch.bfloat16).float()
        row = cos_sin[position // compress_ratio * compress_ratio]
        even, odd = k[ROPE_DIM::2], k[ROPE_DIM + 1 :: 2]
        rotated = torch.stack(
            (
                even * row[: ROPE_DIM // 2] - odd * row[ROPE_DIM // 2 :],
                odd * row[: ROPE_DIM // 2] + even * row[ROPE_DIM // 2 :],
            ),
            dim=-1,
        ).flatten()
        k = torch.cat((k[:ROPE_DIM], rotated)).to(torch.bfloat16).float()
        absmax = max(float(k.abs().max()), 1e-4)
        scale = 2.0 ** math.ceil(math.log2(absmax / 448.0))
        values = (k / scale).clamp(-448.0, 448.0).to(FP8_DTYPE).view(torch.uint8)
        if case["scale_fmt"] == "mxfp8":
            # frexp gives 2**k as 0.5 * 2**(k + 1); UE8M0 stores the exponent k + 127.
            scale_bytes = bytes([math.frexp(scale)[1] + 126] * 4)
        else:
            scale_bytes = struct.pack("<f", scale)
        page, row_in_page = slot // block_size, slot % block_size
        base = page * page_elems + row_in_page * HEAD_SIZE
        expected[base : base + HEAD_SIZE] = values
        base = page * page_elems + block_size * HEAD_SIZE + row_in_page * 4
        expected[base : base + 4] = torch.tensor(list(scale_bytes), dtype=torch.uint8)
    return expected


@pytest.mark.reference
@pytest.mark.parametrize("scale_fmt", ["fp32", "mxfp8"])
@pytest.mark.parametrize("compress_ratio", [1, 2])
def test_indexer_k_norm_rope_store_reference_matches_oracle(scale_fmt, compress_ratio):
    case = _case(40, compress_ratio, scale_fmt=scale_fmt, block_size=8, page_pad=128, seed=73)
    case["weight"] = case["weight"].float()
    backing = case["backing"].clone()
    F.indexer_k_norm_rope_store(
        case["k_pre"],
        case["positions"],
        case["cos_sin"],
        case["weight"],
        EPS,
        _cache_view(case, backing),
        case["slots"],
        compress_ratio,
        scale_fmt=scale_fmt,
        implementation="torch",
    )
    assert torch.equal(backing, _oracle_backing(case))
