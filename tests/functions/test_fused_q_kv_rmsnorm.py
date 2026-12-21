"""Tests for functions.fused_q_kv_rmsnorm / fused_q_kv_rmsnorm_quant.

Both entries are inference-only and reject float64, so the dual-reference goldens call the torch kernels directly.
"""

import importlib

from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from mojo_opset.kernels.torch.fused_q_kv_rmsnorm import fused_q_kv_rmsnorm_fwd
from mojo_opset.kernels.torch.fused_q_kv_rmsnorm import fused_q_kv_rmsnorm_quant_fwd
from tests._checks import assert_bitwise_equal
from tests._checks import assert_close
from tests._checks import assert_dual_close
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference
from tests._compile import compile_fullgraph

_TOL = {
    torch.float16: (2.0**-10, 2.0**-10),
    torch.bfloat16: (2.0**-7, 2.0**-7),
    torch.float32: (2.0**-13, 2.0**-13),
    torch.float8_e4m3fn: (2.0**-3, 2.0**-3),
}

MXFP8_MAX = 448.0
GROUP = 32

# DSv4.1 production (q_lora_rank=1280 / head_dim=512), a q < kv pair, a non-power-of-two width.
SHAPES = [(1280, 512), (192, 576), (384, 512), (1344, 512)]
TOKENS = [1, 5, 127, 128, 129, 256, 1024, 2048]
EDGE_TOKENS = [130, 131]
DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def _inputs(tokens, q_size, kv_size, dtype, device, seed=0, edge_rows=False):
    torch.manual_seed(seed)
    q = torch.randn(tokens, q_size, dtype=torch.float32, device=device)
    kv = torch.randn(tokens, kv_size, dtype=torch.float32, device=device)
    if edge_rows and tokens >= 3:
        # fp32 variance must not overflow: tiny drives the activation dtype into
        # subnormals, spike makes a single element dominate the group amax.
        tiny, spike = (1e-30, 1e18) if dtype == torch.bfloat16 else (1e-6, 300.0)
        q[0] = 0.0
        q[1] *= tiny
        q[2] = 0.0
        q[2, 0] = spike
    q_weight = torch.randn(q_size, dtype=torch.float32, device=device)
    kv_weight = torch.randn(kv_size, dtype=torch.float32, device=device)
    return (
        q.to(dtype),
        kv.to(dtype),
        q_weight.to(dtype),
        kv_weight.to(dtype),
    )


def _sensitive_inputs(tokens, q_size, kv_size, dtype, device, distribution):
    """Inputs from the accuracy standard's distributions (§4.2), built in fp32 and cast
    once so the candidate and both references see identical values."""
    torch.manual_seed(2026 + tokens)
    q = torch.randn(tokens, q_size, dtype=torch.float32, device=device)
    kv = torch.randn(tokens, kv_size, dtype=torch.float32, device=device)
    if distribution == "large-mean-small-var":
        mean, std = (256.0, 0.5) if dtype == torch.bfloat16 else (128.0, 2.0)
        q = q * std + mean
        kv = kv * std + mean
    elif distribution == "shifted-scales":
        q = q * 1.8 - 2.5
        kv = kv * 1.8 - 2.5
    else:  # magnitude-disparate
        for tensor in (q, kv):
            tensor[:, : tensor.shape[1] // 2] *= 1e-3
            tensor[:, ::97] *= 1e3
    q_weight = torch.rand(q_size, dtype=torch.float32, device=device) * 2.0 - 0.5
    kv_weight = torch.rand(kv_size, dtype=torch.float32, device=device) * 2.0 - 0.5
    return (q.to(dtype), kv.to(dtype), q_weight.to(dtype), kv_weight.to(dtype))


def _check_norm(actual, expected, name):
    dtype = expected.dtype
    rtol, atol = _TOL[dtype]
    assert_close(actual, expected, dtype, rtol=rtol, atol=atol, name=name)


def _check_quant(actual, expected):
    q8, scale, kv = actual
    ref_q8, ref_scale, ref_kv = expected
    assert q8.dtype == torch.float8_e4m3fn and q8.shape == ref_q8.shape
    assert scale.dtype == torch.uint8 and scale.shape == ref_scale.shape
    assert torch.equal(scale, ref_scale), "F8_128x4 scale bytes differ"
    rtol, atol = _TOL[torch.float8_e4m3fn]
    assert_close(q8.float(), ref_q8.float(), torch.float32, rtol=rtol, atol=atol, name="q_fp8")
    _check_norm(kv, ref_kv, "kv")


def _check_float_special(actual, expected, name):
    nan_actual = torch.isnan(actual)
    nan_expected = torch.isnan(expected)
    assert torch.equal(nan_actual, nan_expected), f"{name}: NaN positions differ"
    finite = ~nan_actual
    if finite.any():
        dtype = expected.dtype
        rtol, atol = _TOL[dtype]
        assert_close(actual[finite], expected[finite], dtype, rtol=rtol, atol=atol, name=name)


def _run_norm(implementation, tokens, q_size, kv_size, dtype, device, seed=0, edge_rows=False, inputs=None):
    if inputs is None:
        inputs = _inputs(tokens, q_size, kv_size, dtype, device, seed, edge_rows)
    actual = F.fused_q_kv_rmsnorm(*inputs, 1e-6, implementation=implementation)
    expected = F.fused_q_kv_rmsnorm(*inputs, 1e-6, implementation="torch")
    _check_norm(actual[0], expected[0], "q")
    _check_norm(actual[1], expected[1], "kv")
    check_dual_reference(
        F.fused_q_kv_rmsnorm,
        (*inputs, 1e-6),
        implementation=implementation,
        backward=False,
        golden_fn=fused_q_kv_rmsnorm_fwd,
    )
    return actual


def _run_quant(implementation, tokens, q_size, kv_size, dtype, device, seed=0, edge_rows=False, inputs=None):
    if inputs is None:
        inputs = _inputs(tokens, q_size, kv_size, dtype, device, seed, edge_rows)
    actual = F.fused_q_kv_rmsnorm_quant(*inputs, 1e-20, implementation=implementation)
    expected = F.fused_q_kv_rmsnorm_quant(*inputs, 1e-20, implementation="torch")
    _check_quant(actual, expected)
    return actual


def _fp8_code_order(tensor):
    """Monotonic integer per FP8 codeword (sign-magnitude: negative codes count down from -0)."""
    code = tensor.cpu().view(torch.uint8).to(torch.int32)
    return torch.where(code >= 0x80, 0x80 - code, code)


def _dequantized_values(q8, scale, tokens, width, compute_dtype=torch.float32):
    """Codewords times their group's UE8M0 scale (byte 0 -> 0), unswizzled to [tokens, width]."""
    exponents = _unswizzle(scale.cpu(), tokens, width)
    bits = torch.where(exponents == 0, torch.zeros_like(exponents), exponents << 23)
    group_scale = bits.to(torch.int32).view(torch.float32).to(compute_dtype)
    values = q8.cpu().to(compute_dtype).view(tokens, width // GROUP, GROUP)
    return (values * group_scale.unsqueeze(-1)).reshape(tokens, width)


def _check_quant_dual_reference(implementation, inputs):
    """Tier 1 dual reference (operator_accuracy_standard.md §1, §2, §5): the candidate, the torch kernel
    at the activation dtype, and the torch kernel with inputs upcast one tier (the entry rejects
    float64, so both CPU paths call it directly). Codewords compare by code steps; scale exponents
    may differ by one at power-of-two amax boundaries without changing dequantised values."""
    dtype = inputs[0].dtype
    tokens, q_size = inputs[0].shape
    golden_dtype = torch.float64 if dtype == torch.float32 else torch.float32
    y_q8, y_scale, y_kv = F.fused_q_kv_rmsnorm_quant(*inputs, 1e-20, implementation=implementation)
    b_q8, b_scale, b_kv = fused_q_kv_rmsnorm_quant_fwd(*[t.cpu() for t in inputs], 1e-20)
    golden_inputs = [
        t.cpu().double() if dtype == torch.float32 else t.cpu().float() for t in inputs
    ]
    g_q8, g_scale, g_kv = fused_q_kv_rmsnorm_quant_fwd(*golden_inputs, 1e-20)
    assert_close(_fp8_code_order(y_q8), _fp8_code_order(b_q8), rtol=0, atol=1, name="quantized")
    assert torch.equal(y_scale.cpu(), b_scale), "F8_128x4 scale bytes differ from the CPU baseline"
    assert_close(
        _unswizzle(b_scale, tokens, q_size),
        _unswizzle(g_scale, tokens, q_size),
        rtol=0,
        atol=1,
        name="scale_exponent",
    )
    y_deq = _dequantized_values(y_q8, y_scale, tokens, q_size)
    b_deq = _dequantized_values(b_q8, b_scale, tokens, q_size)
    g_deq = _dequantized_values(g_q8, g_scale, tokens, q_size, golden_dtype)
    assert_dual_close(
        y_deq, b_deq, g_deq, torch.float8_e4m3fn, name="dequantized", allow_fp32_golden=True
    )
    assert_dual_close(y_kv, b_kv, g_kv, dtype, name="kv", allow_fp32_golden=True)


def _skip_without_fp8(target):
    if target.startswith("npu.a2"):
        pytest.skip("910B (A2) has no FP8: fused_q_kv_rmsnorm_quant fails fast there")


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
@pytest.mark.parametrize("q_size,kv_size", SHAPES)
@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_q_kv_rmsnorm_shapes(accuracy_backend, q_size, kv_size, tokens, dtype):
    implementation, _, device = accuracy_backend
    _run_norm(implementation, tokens, q_size, kv_size, dtype, device, seed=tokens + q_size)


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
@pytest.mark.parametrize("q_size,kv_size", SHAPES)
@pytest.mark.parametrize("tokens", EDGE_TOKENS)
def test_fused_q_kv_rmsnorm_edge_rows(accuracy_backend, q_size, kv_size, tokens):
    implementation, _, device = accuracy_backend
    _run_norm(implementation, tokens, q_size, kv_size, torch.bfloat16, device, seed=tokens, edge_rows=True)


# 16 rows take the native kernel; 130 rows take the RPP=8 row path with a tail tile.
SENSITIVE_TOKENS = [16, 130]
SENSITIVE_DISTRIBUTIONS = ["large-mean-small-var", "shifted-scales", "magnitude-disparate"]


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("distribution", SENSITIVE_DISTRIBUTIONS)
@pytest.mark.parametrize("tokens", SENSITIVE_TOKENS)
def test_fused_q_kv_rmsnorm_sensitive_distributions(accuracy_backend, dtype, distribution, tokens):
    implementation, _, device = accuracy_backend
    inputs = _sensitive_inputs(tokens, 1280, 512, dtype, device, distribution)
    _run_norm(implementation, tokens, 1280, 512, dtype, device, inputs=inputs)


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "q_size,kv_size",
    [(32, 32), (32, 64), (32, 512), (64, 32), (64, 64), (64, 512), (1056, 512), (1088, 512)],
)
@pytest.mark.parametrize("tokens", [5, 65, 256])
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_q_kv_rmsnorm_quant_scale_padding(monkeypatch, accuracy_backend, q_size, kv_size, tokens, dtype):
    """Group count not a multiple of 4; uint8 allocations are pre-filled so unwritten scale bytes show.
    tokens=5 takes the per-token kernel, 65 the row kernels with a padding tail, 256 two scale blocks."""
    implementation, target, device = accuracy_backend
    _skip_without_fp8(target)
    real_empty = torch.empty

    def filled_empty(*shape, dtype=None, device=None, **kwargs):
        out = real_empty(*shape, dtype=dtype, device=device, **kwargs)
        if dtype == torch.uint8:
            out.fill_(0xEE)
        return out

    monkeypatch.setattr(torch, "empty", filled_empty)
    _run_quant(implementation, tokens, q_size, kv_size, dtype, device, seed=tokens + q_size)


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
@pytest.mark.parametrize("tokens", [5, 65, 100])
def test_fused_q_kv_rmsnorm_quant_padding_rows_zero_eps(accuracy_backend, tokens):
    """eps=0 sends masked rows through rsqrt(0)=inf; the 128-row padding tail must still read as scale 0."""
    implementation, target, device = accuracy_backend
    _skip_without_fp8(target)
    q, kv, q_weight, kv_weight = _inputs(tokens, 1280, 512, torch.bfloat16, device, seed=tokens)
    actual = F.fused_q_kv_rmsnorm_quant(q, kv, q_weight, kv_weight, 0.0, implementation=implementation)
    expected = F.fused_q_kv_rmsnorm_quant(q, kv, q_weight, kv_weight, 0.0, implementation="torch")
    _check_quant(actual, expected)
    padded = ((tokens + 127) // 128) * 128
    tail = _unswizzle(actual[1].cpu(), padded, 1280)[tokens:]
    assert torch.equal(tail, torch.zeros_like(tail)), "padding-row scales must read as zero at eps=0"


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
@pytest.mark.parametrize("q_size,kv_size", SHAPES)
@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_q_kv_rmsnorm_quant_shapes(accuracy_backend, q_size, kv_size, tokens, dtype):
    implementation, target, device = accuracy_backend
    _skip_without_fp8(target)
    _run_quant(implementation, tokens, q_size, kv_size, dtype, device, seed=tokens + q_size)


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
@pytest.mark.parametrize("q_size,kv_size", SHAPES)
@pytest.mark.parametrize("tokens", EDGE_TOKENS)
def test_fused_q_kv_rmsnorm_quant_edge_rows(accuracy_backend, q_size, kv_size, tokens):
    implementation, target, device = accuracy_backend
    _skip_without_fp8(target)
    _run_quant(implementation, tokens, q_size, kv_size, torch.bfloat16, device, seed=tokens, edge_rows=True)


# 65 rows exercise the >64 token path, 256 rows the multi-block scale layout.
@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("distribution", SENSITIVE_DISTRIBUTIONS)
@pytest.mark.parametrize("tokens", [65, 256])
def test_fused_q_kv_rmsnorm_quant_sensitive_distributions(accuracy_backend, dtype, distribution, tokens):
    implementation, target, device = accuracy_backend
    _skip_without_fp8(target)
    inputs = _sensitive_inputs(tokens, 1280, 512, dtype, device, distribution)
    _run_quant(implementation, tokens, 1280, 512, dtype, device, inputs=inputs)
    _check_quant_dual_reference(implementation, inputs)


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
@pytest.mark.parametrize("q_size,kv_size", [(1280, 512), (192, 576)])
@pytest.mark.parametrize("tokens", [65, 130])
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_q_kv_rmsnorm_quant_dual_reference(accuracy_backend, q_size, kv_size, tokens, dtype):
    implementation, target, device = accuracy_backend
    _skip_without_fp8(target)
    inputs = _inputs(tokens, q_size, kv_size, dtype, device, seed=tokens + q_size)
    _run_quant(implementation, tokens, q_size, kv_size, dtype, device, inputs=inputs)
    _check_quant_dual_reference(implementation, inputs)


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
def test_fused_q_kv_rmsnorm_quant_edge_row_semantics(accuracy_backend):
    implementation, target, device = accuracy_backend
    _skip_without_fp8(target)
    q8, scale, _ = _run_quant(implementation, 3, 1280, 512, torch.bfloat16, device, seed=7, edge_rows=True)
    raw = q8.view(torch.uint8)
    groups = 1280 // GROUP
    groups4 = (groups + 3) // 4
    rows = torch.arange(3, device=device)[:, None]
    group = torch.arange(groups, device=device)[None, :]
    offsets = (
        (rows // 128 * groups4 + group // 4) * 512
        + rows % 32 * 16
        + rows % 128 // 32 * 4
        + group % 4
    )
    scale_rows = scale[offsets]
    assert (scale_rows[0] == 0).all(), "zero row must produce scale 0"
    assert (raw[0] & 0x7F).eq(0).all(), "zero row must quantise to fp8 +-0"
    assert (scale_rows[1] > 0).all(), "subnormal row must keep normal scales"
    assert int((raw[1] & 0x7F).eq(0).sum()) == 0
    assert q8.float()[2].abs().max().item() >= 64.0


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
def test_fused_q_kv_rmsnorm_empty_batch(accuracy_backend):
    implementation, _, device = accuracy_backend
    empty_q = torch.empty(0, 1280, dtype=torch.bfloat16, device=device)
    empty_kv = torch.empty(0, 512, dtype=torch.bfloat16, device=device)
    q_weight = torch.ones(1280, dtype=torch.bfloat16, device=device)
    kv_weight = torch.ones(512, dtype=torch.bfloat16, device=device)
    q_out, kv_out = F.fused_q_kv_rmsnorm(
        empty_q, empty_kv, q_weight, kv_weight, 1e-6, implementation=implementation
    )
    assert q_out.shape == (0, 1280) and kv_out.shape == (0, 512)


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
def test_fused_q_kv_rmsnorm_quant_empty_batch(accuracy_backend):
    implementation, target, device = accuracy_backend
    _skip_without_fp8(target)
    empty_q = torch.empty(0, 1280, dtype=torch.bfloat16, device=device)
    empty_kv = torch.empty(0, 512, dtype=torch.bfloat16, device=device)
    q_weight = torch.ones(1280, dtype=torch.bfloat16, device=device)
    kv_weight = torch.ones(512, dtype=torch.bfloat16, device=device)
    q8, scale, kv_norm = F.fused_q_kv_rmsnorm_quant(
        empty_q, empty_kv, q_weight, kv_weight, 1e-20, implementation=implementation
    )
    assert q8.numel() == 0 and scale.numel() == 0 and kv_norm.numel() == 0


# The quantising half is guarded inline so this case still runs on A2 (no quant provider).
@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
def test_fused_q_kv_rmsnorm_special_values(accuracy_backend):
    implementation, target, device = accuracy_backend
    for dtype in DTYPES:
        q = torch.randn(6, 256, dtype=torch.float32, device=device)
        kv = torch.randn(6, 128, dtype=torch.float32, device=device)
        q[0, 0] = float("nan")
        q[1, 3] = float("inf")
        q[2, 5] = float("-inf")
        kv[3, 1] = float("nan")
        kv[4, 2] = float("inf")
        kv[5, 0] = float("-inf")
        q, kv = q.to(dtype), kv.to(dtype)
        q_weight = torch.randn(256, dtype=torch.float32, device=device).to(dtype)
        kv_weight = torch.randn(128, dtype=torch.float32, device=device).to(dtype)
        actual = F.fused_q_kv_rmsnorm(q, kv, q_weight, kv_weight, 1e-6, implementation=implementation)
        expected = F.fused_q_kv_rmsnorm(q, kv, q_weight, kv_weight, 1e-6, implementation="torch")
        _check_float_special(actual[0], expected[0], "q")
        _check_float_special(actual[1], expected[1], "kv")


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
@pytest.mark.parametrize("tokens", [6, 128], ids=["fallback", "split"])
def test_fused_q_kv_rmsnorm_quant_special_values(accuracy_backend, tokens):
    implementation, target, device = accuracy_backend
    _skip_without_fp8(target)
    for dtype in DTYPES:
        q = torch.randn(tokens, 1280, dtype=torch.float32, device=device)
        kv = torch.randn(tokens, 512, dtype=torch.float32, device=device)
        q[0, 0] = float("nan")
        q[1, 3] = float("inf")
        q[2, 5] = float("-inf")
        kv[3, 1] = float("nan")
        q, kv = q.to(dtype), kv.to(dtype)
        q_weight = torch.randn(1280, dtype=torch.float32, device=device).to(dtype)
        kv_weight = torch.randn(512, dtype=torch.float32, device=device).to(dtype)
        actual = F.fused_q_kv_rmsnorm_quant(q, kv, q_weight, kv_weight, 1e-20, implementation=implementation)
        expected = F.fused_q_kv_rmsnorm_quant(q, kv, q_weight, kv_weight, 1e-20, implementation="torch")
        assert_bitwise_equal(actual[0], expected[0])
        assert torch.equal(actual[1], expected[1])
        _check_float_special(actual[2], expected[2], "kv")


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.bitwise
def test_fused_q_kv_rmsnorm_repeatable(accuracy_backend):
    implementation, _, device = accuracy_backend
    inputs = _inputs(1024, 1280, 512, torch.bfloat16, device, seed=11)
    assert_repeatable(
        partial(F.fused_q_kv_rmsnorm, eps=1e-6, implementation=implementation), inputs, backward=False
    )


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.bitwise
def test_fused_q_kv_rmsnorm_quant_repeatable(accuracy_backend):
    implementation, target, device = accuracy_backend
    _skip_without_fp8(target)
    inputs = _inputs(1024, 1280, 512, torch.bfloat16, device, seed=12)
    assert_repeatable(
        partial(F.fused_q_kv_rmsnorm_quant, eps=1e-20, implementation=implementation), inputs, backward=False
    )


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
def test_fused_q_kv_rmsnorm_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith(("npu.a2", "npu.a5")):
        pytest.skip("NPU Triton fake metadata")
    preload("fused_q_kv_rmsnorm", implementation="triton", target=target)
    namespace = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    q = torch.randn(3, 1280, dtype=torch.bfloat16, device=device)
    kv = torch.randn(3, 512, dtype=torch.bfloat16, device=device)
    q_weight = torch.randn(1280, dtype=torch.bfloat16, device=device)
    kv_weight = torch.randn(512, dtype=torch.bfloat16, device=device)
    torch.library.opcheck(
        namespace.fused_q_kv_rmsnorm_fwd.default,
        (q, kv, q_weight, kv_weight, 1e-6),
        test_utils=("test_schema", "test_faketensor"),
    )


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
def test_fused_q_kv_rmsnorm_quant_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu.a5"):
        pytest.skip("MXFP8 quantisation needs the A5 Triton provider")
    preload("fused_q_kv_rmsnorm_quant", implementation="triton", target=target)
    namespace = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    q = torch.randn(129, 1280, dtype=torch.bfloat16, device=device)
    kv = torch.randn(129, 512, dtype=torch.bfloat16, device=device)
    q_weight = torch.randn(1280, dtype=torch.bfloat16, device=device)
    kv_weight = torch.randn(512, dtype=torch.bfloat16, device=device)
    torch.library.opcheck(
        namespace.fused_q_kv_rmsnorm_quant_fwd.default,
        (q, kv, q_weight, kv_weight, 1e-20),
        test_utils=("test_schema", "test_faketensor"),
    )


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_fused_q_kv_rmsnorm_compiled(accuracy_backend, backend):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU Triton compile contract")
    implementation = implementation or "triton"
    preload("fused_q_kv_rmsnorm", implementation=implementation)
    inputs = _inputs(256, 1280, 512, torch.bfloat16, device, seed=13)

    def run(q, kv, q_weight, kv_weight):
        output = F.fused_q_kv_rmsnorm(
            q, kv, q_weight, kv_weight, 1e-6, implementation=implementation
        )
        return output

    try:
        eager = run(*inputs)
        actual = compile_fullgraph(run, backend=backend)(*inputs)
        assert all(left.is_contiguous() for left in actual)
        for left, right in zip(actual, eager):
            assert torch.equal(left, right)
        expected = F.fused_q_kv_rmsnorm(*inputs, 1e-6, implementation="torch")
        for left, right in zip(actual, expected):
            _check_norm(left, right, "compiled")
    finally:
        torch._dynamo.reset()


def _unswizzle(scales, tokens, width):
    groups = width // GROUP
    groups4 = (groups + 3) // 4
    rows = torch.arange(tokens)[:, None]
    group = torch.arange(groups)[None, :]
    offsets = (
        (rows // 128 * groups4 + group // 4) * 512
        + rows % 32 * 16
        + rows % 128 // 32 * 4
        + group % 4
    )
    return scales[offsets].to(torch.int64)


@pytest.mark.reference
@pytest.mark.parametrize("tokens,width", [(1, 1280), (129, 1280), (256, 192), (3, 1344)])
def test_scale_buffer_swizzle_roundtrip(tokens, width):
    groups = width // GROUP
    torch.manual_seed(3)
    scale = torch.randint(0, 255, (tokens, groups), dtype=torch.int64)
    from mojo_opset.kernels.torch.fused_q_kv_rmsnorm import _scale_bytes

    buffer = _scale_bytes(scale, tokens, width)
    total = ((tokens + 127) // 128) * 128 * ((groups + 3) // 4) * 4
    assert buffer.numel() == total
    assert torch.equal(_unswizzle(buffer, tokens, width), scale)
    padded = ((tokens + 127) // 128) * 128
    if padded > tokens:
        tail = _unswizzle(buffer, padded, width)[tokens:]
        assert torch.equal(tail, torch.zeros(padded - tokens, groups, dtype=torch.int64))


@pytest.mark.reference
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_reference_matches_manual_formula(dtype):
    torch.manual_seed(5)
    tokens, q_size, kv_size = 7, 128, 64
    q = torch.randn(tokens, q_size).to(dtype)
    kv = torch.randn(tokens, kv_size).to(dtype)
    q_weight = torch.randn(q_size).to(dtype)
    kv_weight = torch.randn(kv_size).to(dtype)
    eps = 1e-6

    def norm(x, weight):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(dtype)

    expected_q_norm, expected_kv = norm(q, q_weight), norm(kv, kv_weight)
    q_out, kv_out = F.fused_q_kv_rmsnorm(q, kv, q_weight, kv_weight, eps, implementation="torch")
    assert torch.equal(q_out, expected_q_norm)
    assert torch.equal(kv_out, expected_kv)

    q8, scale, kv_norm = F.fused_q_kv_rmsnorm_quant(
        q, kv, q_weight, kv_weight, eps, implementation="torch"
    )
    y = norm(q, q_weight).float().view(tokens, q_size // GROUP, GROUP)
    amax = y.abs().amax(-1)
    normalized = amax / MXFP8_MAX
    bits = normalized.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    exponent, mantissa = (bits >> 23) & 255, bits & 0x7FFFFF
    bump = (mantissa != 0) & ~((exponent == 0) & (mantissa <= 0x400000))
    capped = torch.minimum(exponent + bump.to(torch.int64), torch.tensor(254))
    sf = torch.where(normalized <= 0, torch.zeros_like(exponent), capped)
    inv = torch.where(sf == 0, torch.zeros_like(amax), ((254 - sf) << 23).to(torch.int32).view(torch.float32))
    expected_q8 = (y * inv.unsqueeze(-1)).reshape(tokens, q_size).to(torch.float8_e4m3fn)
    assert torch.equal(q8.view(torch.uint8), expected_q8.view(torch.uint8))
    assert torch.equal(_unswizzle(scale, tokens, q_size), sf)
    assert torch.equal(kv_norm, expected_kv)


def _padded_rows(tensor, pad):
    """A view whose row stride is wider than the row while the last dim stays dense."""
    base = torch.empty(
        tensor.shape[0], tensor.shape[1] + pad, dtype=tensor.dtype, device=tensor.device
    )
    view = base[:, : tensor.shape[1]]
    view.copy_(tensor)
    assert view.stride() == (tensor.shape[1] + pad, 1)
    return view


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
def test_fused_q_kv_rmsnorm_rejects_float64():
    """CPU tensors: the NPU has no double storage and torch_npu downcasts them."""
    q, kv, q_weight, kv_weight = _inputs(8, 1280, 512, torch.float64, "cpu")
    for call in (F.fused_q_kv_rmsnorm, F.fused_q_kv_rmsnorm_quant):
        with pytest.raises(ValueError, match="bfloat16"):
            call(q, kv, q_weight, kv_weight, 1e-6, implementation="torch")


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
@pytest.mark.parametrize("entry", ["norm", "quant"])
def test_fused_q_kv_rmsnorm_wide_rows_fall_back(accuracy_backend, entry):
    """4096 columns exceed the row tile's 2048 limit and take the per-token kernel."""
    implementation, target, device = accuracy_backend
    if entry == "quant":
        _skip_without_fp8(target)
        _run_quant(implementation, 2048, 4096, 512, torch.bfloat16, device, seed=31)
    else:
        _run_norm(implementation, 2048, 4096, 512, torch.bfloat16, device, seed=31)


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
@pytest.mark.parametrize("entry", ["norm", "quant"])
def test_fused_q_kv_rmsnorm_native_width_limit(accuracy_backend, entry):
    """The native kernel covers widths up to 8192."""
    implementation, target, device = accuracy_backend
    if entry == "quant":
        _skip_without_fp8(target)
        _run_quant(implementation, 8, 8192, 512, torch.bfloat16, device, seed=32)
    else:
        _run_norm(implementation, 8, 8192, 512, torch.bfloat16, device, seed=32)


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
@pytest.mark.parametrize("entry", ["norm", "quant"])
def test_fused_q_kv_rmsnorm_rejects_wide_rows(accuracy_backend, entry):
    """Above 8192 columns even the native kernel fails to compile."""
    implementation, _, device = accuracy_backend
    inputs = _inputs(8, 8224, 512, torch.float32, device)
    call = F.fused_q_kv_rmsnorm_quant if entry == "quant" else F.fused_q_kv_rmsnorm
    with pytest.raises(ValueError, match="8192"):
        call(*inputs, 1e-6, implementation=implementation)


class _KernelLaunchRecorder:
    """Stands in for a module-level Triton kernel: records every tensor argument's
    shape and row stride, then delegates to the real kernel so outputs stay valid."""

    def __init__(self, kernel, launches):
        self._kernel = kernel
        self._launches = launches

    def __getitem__(self, grid):
        runner = self._kernel[grid]

        def launch(*args, **kwargs):
            self._launches.append([(tuple(t.shape), tuple(t.stride())) for t in args if isinstance(t, torch.Tensor)])
            return runner(*args, **kwargs)

        return launch


# Kernels of each NPU provider that take the row strides of q and kv.
_ROW_STRIDE_KERNELS = {
    "npu.a5": [
        "_fused_q_kv_rmsnorm_native",
        "_rmsnorm_rows_qkv",
        "_rmsnorm_rows_qkv_split",
        "_q_kv_norm_quant_native",
        "_rmsnorm_rows_quant_kv",
        "_rmsnorm_rows_quant_kv_split",
    ],
    "npu.a2": ["_fused_q_kv_rmsnorm_native", "_rmsnorm_rows"],
}


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
@pytest.mark.parametrize("entry", ["norm", "quant"])
def test_fused_q_kv_rmsnorm_padded_rows(accuracy_backend, monkeypatch, entry):
    implementation, target, device = accuracy_backend
    if entry == "quant":
        _skip_without_fp8(target)
    if implementation not in (None, "triton"):
        pytest.skip("the row-stride contract is a Triton kernel property")
    q, kv, q_weight, kv_weight = _inputs(130, 1280, 512, torch.bfloat16, device, seed=33)
    q, kv = _padded_rows(q, 512), _padded_rows(kv, 384)
    arch = ".".join(target.split(".")[:2])
    kernel_names = _ROW_STRIDE_KERNELS.get(arch)
    if kernel_names is None:
        pytest.skip("the row-stride check lists the NPU kernels")
    module = importlib.import_module(f"mojo_opset.kernels.{arch.replace('.', '_')}_triton.fused_q_kv_rmsnorm")
    launches = []
    for name in kernel_names:
        monkeypatch.setattr(module, name, _KernelLaunchRecorder(getattr(module, name), launches))
    if entry == "quant":
        actual = F.fused_q_kv_rmsnorm_quant(q, kv, q_weight, kv_weight, 1e-20, implementation=implementation)
        expected = F.fused_q_kv_rmsnorm_quant(q, kv, q_weight, kv_weight, 1e-20, implementation="torch")
        _check_quant(actual, expected)
    else:
        actual = F.fused_q_kv_rmsnorm(q, kv, q_weight, kv_weight, 1e-6, implementation=implementation)
        expected = F.fused_q_kv_rmsnorm(q, kv, q_weight, kv_weight, 1e-6, implementation="torch")
        _check_norm(actual[0], expected[0], "q")
        _check_norm(actual[1], expected[1], "kv")
    layouts = [layout for launch in launches for layout in launch]
    assert launches, "no Triton kernel launch recorded"
    assert ((130, 1280), (1792, 1)) in layouts, "q must reach the kernel with its padded row stride"
    assert ((130, 512), (896, 1)) in layouts, "kv must reach the kernel with its padded row stride"


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
@pytest.mark.parametrize("tokens", [31, 32, 33])
def test_fused_q_kv_rmsnorm_split_threshold(accuracy_backend, tokens):
    """31 rows stay on the native kernel; 32 rows are the first RPP row tile."""
    implementation, _, device = accuracy_backend
    _run_norm(implementation, tokens, 1280, 512, torch.bfloat16, device, seed=tokens)


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
@pytest.mark.parametrize("tokens", [63, 64])
def test_fused_q_kv_rmsnorm_quant_split_threshold(accuracy_backend, tokens):
    """63 rows stay on the native kernel; 64 rows are the first quant row tile."""
    implementation, target, device = accuracy_backend
    _skip_without_fp8(target)
    _run_quant(implementation, tokens, 1280, 512, torch.bfloat16, device, seed=tokens)


@pytest.mark.api("functions.fused_q_kv_rmsnorm")
@pytest.mark.accuracy
@pytest.mark.parametrize("q_size,kv_size", [(0, 512), (1280, 0)], ids=["q0", "kv0"])
def test_fused_q_kv_rmsnorm_rejects_zero_width(accuracy_backend, q_size, kv_size):
    implementation, _, device = accuracy_backend
    inputs = _inputs(4, q_size, kv_size, torch.bfloat16, device)
    for call in (F.fused_q_kv_rmsnorm, F.fused_q_kv_rmsnorm_quant):
        with pytest.raises(ValueError, match="positive"):
            call(*inputs, 1e-6, implementation=implementation)


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
def test_fused_q_kv_rmsnorm_quant_rejects_unaligned_q_size(accuracy_backend):
    implementation, _, device = accuracy_backend
    inputs = _inputs(8, 129, 512, torch.bfloat16, device)
    with pytest.raises(ValueError, match="multiple of 32"):
        F.fused_q_kv_rmsnorm_quant(*inputs, 1e-6, implementation=implementation)


@pytest.mark.api("functions.fused_q_kv_rmsnorm_quant")
@pytest.mark.accuracy
def test_fused_q_kv_rmsnorm_quant_a2_declaration(accuracy_backend):
    implementation, target, device = accuracy_backend
    if not str(target).startswith("npu.a2") or implementation == "torch":
        pytest.skip("A2 quant declaration")
    inputs = _inputs(8, 128, 512, torch.bfloat16, device)
    with pytest.raises((LookupError, NotImplementedError)):
        F.fused_q_kv_rmsnorm_quant(*inputs, 1e-6, implementation=implementation)
