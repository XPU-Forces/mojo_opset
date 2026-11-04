"""Tests for functions.gmm_swiglu_quant (forward only, MXFP8 in/out)."""

from functools import partial

import pytest
import torch
import torch.nn.functional as F

from mojo_opset import functions
from mojo_opset import preload
from mojo_opset.kernels.torch.gmm_swiglu_quant import mxfp8_quantize
from mojo_opset.kernels.torch.gmm_swiglu_quant import mxfp8_quantize_weight
from tests._checks import assert_dual_close
from tests._checks import assert_repeatable
from tests._compile import compile_fullgraph

# Model scenarios (glm-5.3 / glm-5.3-flash lineage): dense MLP and shared
# experts are E=1; routed experts use moe_intermediate 2048 / top-k 8 with E
# scaled down for test memory. The 4th entry is the per-expert row list
# (None = dense). Cases fold the swiglu_limit dimension in: the clamp branch
# is crossed on the tail shape (and the distribution test), and every other
# shape keeps the limit that matches its lineage, per the standard's
# no-redundant-combination rule.
GMM_SWIGLU_QUANT_ACCURACY_CASES = [
    pytest.param(0, 512, 320, None, 0.0, id="empty"),
    pytest.param(7, 512, 320, None, 0.0, id="tail-rows"),
    pytest.param(7, 512, 320, None, 10.0, id="tail-rows-clamped"),
    pytest.param(8, 96, 32, None, 10.0, id="pow2-k"),  # K=96: BLOCK_K=32 exact tiling
    pytest.param(128, 512, 320, None, 10.0, id="decode"),
    pytest.param(37, 1024, 768, None, 0.0, id="odd-rows"),
    pytest.param(1, 6144, 12288, None, 10.0, id="glm53-dense-decode"),
    # glm-5.3 routed prefill: 256 tokens * top-8, ragged dispatch over 16
    # experts; one limit keeps the CPU dual-reference cost bounded.
    pytest.param(2048, 6144, 2048,
                 [34, 85, 132, 135, 169, 30, 61, 157, 163, 146, 111, 150, 144, 191, 211, 129],
                 10.0, id="glm53-routed-prefill"),
    pytest.param(1, 4096, 12288, None, 0.0, id="glm53f-dense-decode"),
    # glm-5.3-flash routed decode: 1 token * top-8, sparse experts plus
    # zero-size expert groups.
    pytest.param(8, 4096, 2048, [1] * 8 + [0] * 8, 0.0, id="sparse-decode-empty-groups"),
    pytest.param(7, 6144, 2048, None, 10.0, id="glm53-shared-decode"),
    pytest.param(64, 4096, 2048, None, 10.0, id="glm53f-shared-prefill"),
]

# 0 disables the clamp (GlmMoeDsaMLP); 10.0 is glm-5.3-flash (Glm5NextTextMLP).
GMM_SWIGLU_QUANT_LIMITS = [0.0, 10.0]

# transformers GlmMoeDsaConfig.initializer_range.
WEIGHT_STD = 0.02


def _require_fp8(target):
    """float8_e4m3fn (MX path) is A5-only on NPU; 910b (A2) has no FP8 support."""
    if target.startswith("npu.") and not target.startswith("npu.a5"):
        pytest.skip(f"gmm_swiglu_quant requires FP8 support (A5 MX path); got {target}")


def _quantize(value):
    data, scales = mxfp8_quantize(value)
    return data, scales


def _gmm_inputs(tokens, hidden, intermediate, device):
    x, x_scale = _quantize(torch.randn(tokens, hidden, device=device))
    weight, weight_scale = mxfp8_quantize_weight(
        torch.randn(hidden, 2 * intermediate, device=device) * WEIGHT_STD
    )
    group_list = torch.tensor([tokens], dtype=torch.int64, device=device)
    return x, weight.view(1, hidden, 2 * intermediate), weight_scale.view(1, 2 * intermediate, -1), \
        x_scale, group_list


def _gmm_grouped_inputs(group_rows, hidden, intermediate, device):
    """E = len(group_rows) experts; group_list is the per-expert row cumsum."""
    rows = sum(group_rows)
    n = 2 * intermediate
    x, x_scale = _quantize(torch.randn(rows, hidden, device=device))
    data, scales = mxfp8_quantize(
        torch.randn(len(group_rows), n, hidden, device=device) * WEIGHT_STD)
    weight = data.transpose(1, 2).contiguous()  # [E, K, N]
    weight_scale = scales.contiguous()  # [E, N, kb] N-major
    group_list = torch.tensor([sum(group_rows[: i + 1]) for i in range(len(group_rows))],
                              dtype=torch.int64, device=device)
    return x, weight.view(len(group_rows), hidden, n), weight_scale, x_scale, group_list


def _decode_e8m0(scale_bytes):
    return torch.pow(2.0, scale_bytes.to(torch.float32) - 127.0)


def _dequantize(y, y_scale):
    """Expand the per-row e8m0 scales and decode the FP8 payload to FP32."""
    rows, inter = y.shape
    # Explicit block count: a -1 reshape is ambiguous for empty row batches.
    blocks = (inter + 31) // 32
    scale = _decode_e8m0(y_scale.reshape(rows, blocks))
    # repeat_interleave, not a gather: single-group gather is wrong on torch_npu.
    scale = scale.repeat_interleave(32, dim=1)[:, :inter]
    return y.to(torch.float32) * scale


def _e4m3fn_code_rank(y):
    """Monotone integer rank of E4M3FN codewords: one grid step is rank 1.

    Positive codes (0x00..0x7E) map to 0..126 in value order and negative
    codes (0x80..0xFE) map to -127..-1 (reversed), so -0/+0 and the
    subnormal neighbourhood are adjacent ranks instead of a 128-code jump.
    """
    codes = y.view(torch.uint8).to(torch.int32)
    return torch.where(codes >= 0x80, 127 - codes, codes)


def _mxfp8_scale_bytes(s):
    """OCP e8m0 scale bytes of a ``[rows, inter]`` FP tensor: one byte per 32 columns."""
    rows, inter = s.reshape(-1, s.shape[-1]).shape
    blocks = -(-inter // 32)
    pad = blocks * 32 - inter
    sp = F.pad(s, (0, pad)) if pad else s
    groups = sp.reshape(-1, blocks, 32)
    amax = groups.abs().amax(dim=-1)
    e = torch.where(amax > 0, torch.floor(torch.log2(amax)) - 8, torch.full_like(amax, -127.0))
    e = e.clamp(min=-127.0)  # e8m0 encoding floor
    return (e + 127.0).to(torch.uint8).reshape(s.shape[:-1] + (blocks,))


def _reference_silu_half(x, weight, x_scale, weight_scale, swiglu_limit):
    """Independent oracle: FP32 dequant-GEMM + SwiGLU, pre-quantization S."""
    rows, k = x.reshape(-1, x.shape[-1]).shape
    n = weight.shape[-1]
    inter = n // 2
    xs = _decode_e8m0(x_scale.reshape(rows, -1))
    ws = _decode_e8m0(weight_scale.reshape(n, -1)).t()
    xd = x.reshape(rows, k).to(torch.float32) * xs.repeat_interleave(32, dim=1)[:, :k]
    wd = weight.reshape(k, n).to(torch.float32) * ws.repeat_interleave(32, dim=0)[:k, :]
    c = xd @ wd
    act, lin = c[:, :inter], c[:, inter:]
    if swiglu_limit > 0:
        act = act.clamp(max=swiglu_limit)
        lin = lin.clamp(min=-swiglu_limit, max=swiglu_limit)
    return F.silu(act) * lin


def _golden_silu_half(inputs, swiglu_limit):
    """CPU FP32 golden ``g``: the unquantized SwiGLU output S and its OCP scales.

    The +1-tier truth for the dual-reference check: the same FP8 payloads
    dequantized and contracted in FP32 on CPU, without the reference's BF16
    round-trip or the output quantization.
    """
    x, weight, weight_scale, x_scale, group_list = (t.cpu() for t in inputs)
    ends = group_list.tolist()
    starts = [0, *ends[:-1]]
    parts = [
        _reference_silu_half(x[s:e], weight[g], x_scale[s:e], weight_scale[g], swiglu_limit)
        for g, (s, e) in enumerate(zip(starts, ends)) if e > s
    ]
    inter = weight.shape[-1] // 2
    s = torch.cat(parts, dim=0) if parts else torch.empty((0, inter), dtype=torch.float32)
    return s, _mxfp8_scale_bytes(s)


def _assert_codewords_lsb(y, y_scale, b_y, b_y_scale):
    """Codewords within one E4M3FN grid step (the standard's 1-LSB allowance
    for deterministic quantization) wherever the group scales agree.

    A device-vs-baseline scale exponent flip rescales the whole group's
    codewords; those groups are governed by the dequantized-value check.
    """
    same = y_scale == b_y_scale
    yr, br = _e4m3fn_code_rank(y), _e4m3fn_code_rank(b_y)
    if not bool(same.all()):
        mask = same.repeat_interleave(32, dim=1)[..., : y.shape[1]]
        yr, br = yr[mask], br[mask]
    diff = (yr - br).abs()
    assert not bool((diff > 1).any()), (
        f"gmm_swiglu_quant codewords exceed 1 LSB on {int((diff > 1).sum())} elements; "
        f"max rank diff {int(diff.max())}"
    )


def _assert_dual_reference(y, y_scale, b_y, b_y_scale, g_s, g_scale):
    """Tier 1 dual-reference contract per the operator accuracy standard.

    ``y`` (accelerator) is bounded against the CPU same-precision baseline
    ``b`` and the CPU FP32 golden ``g`` with the FP8 E4M3 base tolerance:
    dequantized values and decoded scales go through the peak/RMSE/bias
    ratios, while the codewords keep the deterministic 1-LSB allowance.
    """
    y, y_scale, b_y, b_y_scale = (t.cpu() for t in (y, y_scale, b_y, b_y_scale))
    assert_dual_close(
        _dequantize(y, y_scale), _dequantize(b_y, b_y_scale), g_s,
        torch.float8_e4m3fn, name="dequantized", allow_fp32_golden=True,
    )
    assert_dual_close(
        _decode_e8m0(y_scale), _decode_e8m0(b_y_scale), _decode_e8m0(g_scale),
        torch.float8_e4m3fn, name="scale", allow_fp32_golden=True,
    )
    _assert_codewords_lsb(y, y_scale, b_y, b_y_scale)


@pytest.mark.api("functions.gmm_swiglu_quant", ops=["gmm_swiglu_quant"])
@pytest.mark.parametrize("tokens,hidden,intermediate,groups,limit", GMM_SWIGLU_QUANT_ACCURACY_CASES)
@pytest.mark.accuracy
def test_gmm_swiglu_quant_accuracy(accuracy_backend, tokens, hidden, intermediate, groups, limit):
    """Forward output inside the Tier 1 dual-reference budget (b + g).

    Replaces the previous on-device FP32 oracle with the ~82-group-scale-step
    bound: the CPU baseline measures the inherent V3 quantization noise and
    the CPU golden is the unquantized FP32 truth.
    """
    implementation, target, device = accuracy_backend
    _require_fp8(target)
    torch.manual_seed(0)
    if groups is None:
        inputs = _gmm_inputs(tokens, hidden, intermediate, device)
    else:
        inputs = _gmm_grouped_inputs(groups, hidden, intermediate, device)

    y, y_scale = functions.gmm_swiglu_quant(*inputs, swiglu_limit=limit, implementation=implementation)
    assert y.dtype is torch.float8_e4m3fn and y.shape == (tokens, intermediate)
    assert y_scale.dtype is torch.uint8 and y_scale.shape == (
        tokens, (intermediate + 31) // 32,
    )

    cpu_inputs = tuple(t.cpu() for t in inputs)
    b_y, b_y_scale = functions.gmm_swiglu_quant(*cpu_inputs, swiglu_limit=limit, implementation="torch")
    g_s, g_scale = _golden_silu_half(cpu_inputs, limit)
    _assert_dual_reference(y, y_scale, b_y, b_y_scale, g_s, g_scale)


@pytest.mark.api("functions.gmm_swiglu_quant", ops=["gmm_swiglu_quant"])
@pytest.mark.accuracy
def test_gmm_swiglu_quant_strided_inputs(accuracy_backend):
    """Non-contiguous x/weight/weight_scale views under the Tier 1 dual check.

    Dense-permuted views keep their strides, so the kernels really take the
    strided path (the wrapper densifies before launch) and must produce the
    same quantized contract as the contiguous inputs.
    """
    implementation, target, device = accuracy_backend
    _require_fp8(target)
    torch.manual_seed(5)
    tokens, hidden, intermediate = 7, 512, 320
    x, x_scale = _quantize(torch.randn(tokens, hidden, device=device))
    x = x.t().contiguous().t()  # same payload on a [M, K] dense-permuted view
    data, scales = mxfp8_quantize(
        torch.randn(1, 2 * intermediate, hidden, device=device) * WEIGHT_STD)
    weight = data.transpose(1, 2)  # [E, K, N] strided view
    weight_scale = scales.transpose(1, 2).contiguous().transpose(1, 2)  # [E, N, kb] strided view
    group_list = torch.tensor([tokens], dtype=torch.int64, device=device)
    inputs = (x, weight, weight_scale, x_scale, group_list)

    y, y_scale = functions.gmm_swiglu_quant(*inputs, implementation=implementation)
    cpu_inputs = tuple(t.cpu() for t in inputs)
    b_y, b_y_scale = functions.gmm_swiglu_quant(*cpu_inputs, implementation="torch")
    g_s, g_scale = _golden_silu_half(cpu_inputs, 0.0)
    _assert_dual_reference(y, y_scale, b_y, b_y_scale, g_s, g_scale)


@pytest.mark.api("functions.gmm_swiglu_quant", ops=["gmm_swiglu_quant"])
@pytest.mark.accuracy
@pytest.mark.parametrize("limit", GMM_SWIGLU_QUANT_LIMITS)
def test_gmm_swiglu_quant_input_distributions(accuracy_backend, limit):
    """Non-zero-mean and differently scaled x/weight before MX quantization.

    The distributions are shaped before quantization so the FP8 payloads
    carry the intended statistics; the golden dequantizes the same payloads,
    per the standard's upgrade-before-reference rule.
    """
    implementation, target, device = accuracy_backend
    _require_fp8(target)
    torch.manual_seed(13)
    tokens, hidden, intermediate = 37, 512, 320
    x, x_scale = _quantize(torch.randn(tokens, hidden, device=device) * 0.5 + 3.0)
    data, scales = mxfp8_quantize(
        torch.randn(1, 2 * intermediate, hidden, device=device) * 0.2 + 0.05)
    weight = data.transpose(1, 2).contiguous()
    weight_scale = scales.contiguous()
    group_list = torch.tensor([tokens], dtype=torch.int64, device=device)
    inputs = (x, weight, weight_scale, x_scale, group_list)

    y, y_scale = functions.gmm_swiglu_quant(*inputs, swiglu_limit=limit, implementation=implementation)
    cpu_inputs = tuple(t.cpu() for t in inputs)
    b_y, b_y_scale = functions.gmm_swiglu_quant(*cpu_inputs, swiglu_limit=limit, implementation="torch")
    g_s, g_scale = _golden_silu_half(cpu_inputs, limit)
    _assert_dual_reference(y, y_scale, b_y, b_y_scale, g_s, g_scale)


@pytest.mark.api("functions.gmm_swiglu_quant", ops=["gmm_swiglu_quant"])
@pytest.mark.parametrize(
    "shape,limit",
    [((128, 512, 320), 0.0), ((128, 512, 320), 10.0), ((64, 4096, 2048), 10.0)],
)
@pytest.mark.bitwise
def test_gmm_swiglu_quant_bitwise(accuracy_backend, shape, limit):
    implementation, target, device = accuracy_backend
    _require_fp8(target)
    inputs = _gmm_inputs(*shape, device)
    options = {"swiglu_limit": limit}
    # Forward-only op: no differentiable outputs, so skip the backward phase.
    assert_repeatable(partial(functions.gmm_swiglu_quant, implementation=implementation, **options),
                      inputs, backward=False)


@pytest.mark.api("functions.gmm_swiglu_quant", ops=["gmm_swiglu_quant"])
@pytest.mark.parametrize("limit", [0.0, 10.0])
def test_gmm_swiglu_quant_fake_metadata(accuracy_backend, limit):
    implementation, target, device = accuracy_backend
    _require_fp8(target)
    if implementation not in (None, "triton") or not target.startswith("npu.a5"):
        pytest.skip("NPU A5 Triton fake metadata")
    preload("gmm_swiglu_quant", implementation="triton", target=target)
    ops = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    inputs = _gmm_inputs(14, 32, 16, device)  # K/I tails inside one scale block
    torch.library.opcheck(ops.gmm_swiglu_quant_fwd.default, (*inputs, limit), test_utils=("test_faketensor",))


@pytest.mark.api("functions.gmm_swiglu_quant", ops=["gmm_swiglu_quant"])
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_gmm_swiglu_quant_compiled_layout(accuracy_backend, backend):
    implementation, target, device = accuracy_backend
    _require_fp8(target)
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU contiguous-output contract")
    implementation = implementation or "triton"
    preload("gmm_swiglu_quant", implementation=implementation)
    inputs = _gmm_inputs(18, 32, 16, device)

    def run(*args):
        outputs = functions.gmm_swiglu_quant(*args, swiglu_limit=10.0, implementation=implementation)
        return outputs, tuple((y.stride(), y.is_contiguous()) for y in outputs)

    try:
        _, metadata = run(*inputs)
        actual, captured_metadata = compile_fullgraph(run, backend=backend)(*inputs)
        assert captured_metadata == metadata
        assert all(y.is_contiguous() for y in actual)
        cpu_inputs = tuple(t.cpu() for t in inputs)
        b_y, b_y_scale = functions.gmm_swiglu_quant(*cpu_inputs, swiglu_limit=10.0, implementation="torch")
        g_s, g_scale = _golden_silu_half(cpu_inputs, 10.0)
        _assert_dual_reference(actual[0], actual[1], b_y, b_y_scale, g_s, g_scale)
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.gmm_swiglu_quant", ops=["gmm_swiglu_quant"])
def test_gmm_swiglu_quant_contracts(accuracy_backend):
    implementation, target, device = accuracy_backend
    _require_fp8(target)
    x, weight, weight_scale, x_scale, group_list = _gmm_inputs(5, 64, 32, device)
    with pytest.raises(ValueError):  # weight must be [1, K, N]
        functions.gmm_swiglu_quant(x, weight.view(64, 64), weight_scale, x_scale, group_list,
                                   implementation=implementation)
    with pytest.raises(ValueError):  # group_list length must match the expert count
        functions.gmm_swiglu_quant(x, weight, weight_scale, x_scale,
                                   torch.tensor([3, 5], dtype=torch.int64, device=device),
                                   implementation=implementation)
    with pytest.raises(ValueError):  # odd N has no SwiGLU halves
        functions.gmm_swiglu_quant(x, weight[..., :63].contiguous(),
                                   weight_scale[..., :63].contiguous(), x_scale, group_list,
                                   implementation=implementation)
    with pytest.raises(ValueError):  # e8m0 carriers are uint8/int8 only
        functions.gmm_swiglu_quant(x, weight, weight_scale.float(), x_scale, group_list,
                                   implementation=implementation)
    with pytest.raises(ValueError):  # x must be fp8
        functions.gmm_swiglu_quant(x.to(torch.bfloat16), weight, weight_scale, x_scale, group_list,
                                   implementation=implementation)
    with pytest.raises(ValueError):
        functions.gmm_swiglu_quant(x, weight, weight_scale, x_scale, group_list,
                                   swiglu_limit=-1.0, implementation=implementation)
    if implementation in (None, "triton") and target.startswith("npu.a5"):
        with pytest.raises(ValueError):  # K=100: partial trailing MX group -> invalid k-axis
            functions.gmm_swiglu_quant(*_gmm_inputs(5, 100, 32, device),
                                       implementation=implementation)


@pytest.mark.reference
@pytest.mark.parametrize("limit", GMM_SWIGLU_QUANT_LIMITS)
def test_gmm_swiglu_quant_reference_matches_cpu_fp64(limit):
    # A CPU FP64 oracle pins the torch reference semantics; reference tests
    # stay free of accelerator fixtures per the marker contract in pytest.ini.
    torch.manual_seed(0)
    tokens, hidden, intermediate = 9, 64, 48
    x, x_scale = _quantize(torch.randn(tokens, hidden))
    data, scales = mxfp8_quantize(torch.randn(1, 2 * intermediate, hidden) * WEIGHT_STD)
    weight = data.transpose(1, 2).contiguous()
    weight_scale = scales.contiguous()
    group_list = torch.tensor([tokens], dtype=torch.int64)
    inputs = (x, weight, weight_scale, x_scale, group_list)

    actual = functions.gmm_swiglu_quant(*inputs, swiglu_limit=limit, implementation="torch")
    x64 = x.to(torch.float64)
    w64 = weight.to(torch.float64).reshape(hidden, 2 * intermediate)
    xs64 = _decode_e8m0(x_scale.to(torch.float64)).reshape(tokens, -1)
    ws64 = _decode_e8m0(weight_scale.to(torch.float64)).reshape(2 * intermediate, -1).t()
    xd = x64 * xs64.repeat_interleave(32, dim=1)[:, :hidden]
    wd = w64 * ws64.repeat_interleave(32, dim=0)[:hidden, :]
    c = xd @ wd
    act, lin = c[:, :intermediate], c[:, intermediate:]
    if limit > 0:
        act = act.clamp(max=limit)
        lin = lin.clamp(min=-limit, max=limit)
    expected = F.silu(act) * lin

    # The reference's own quantized output must sit within Tier 1 of the FP64
    # truth: baseline b re-quantizes the oracle S, so the dual check bounds
    # the reference's GEMM/SwiGLU drift and keeps the 1-LSB codeword contract.
    b_y, b_y_scale = mxfp8_quantize(expected.to(torch.float32))
    _assert_dual_reference(actual[0], actual[1], b_y, b_y_scale, expected, _mxfp8_scale_bytes(expected))
