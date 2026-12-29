"""Tests for functions.situ_and_mul."""

from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from tests._checks import assert_close
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference
from tests._compile import compile_fullgraph

# Kimi-K3 SituAndMul consumes the concatenated [gate | up] projections, so the
# last dimension is 2 * intermediate. Routed experts use moe_intermediate_size=3072
# with rows = tokens * num_experts_per_token(16) once grouped; shared experts use
# 2 * 3072; dense KimiMLP layers use intermediate_size=33792.
# The matrix is (shape, dtype, beta, linear_beta) instead of a full cross
# product: dtype and the [beta | linear_beta] branch are fully crossed only on
# the representative unaligned tail shape, and every other shape keeps only
# the combos that exercise its kernel tiling path (short-H multi-row, wide
# short-H at the fwd/bwd budget boundary, long-H aligned divisor, empty and
# minimum sizes), per the standard's no-redundant-combination rule.
SITU_AND_MUL_ACCURACY_CASES = [
    # Empty and minimum sizes cover shape plumbing with one serving combo.
    pytest.param((0, 1024), torch.bfloat16, 4.0, 25.0, id="empty"),
    pytest.param((1, 2), torch.bfloat16, 4.0, 25.0, id="minimal"),
    # Unaligned tail shape (513 columns, rounded-up blocks): full dtype x
    # param cross; FP32 doubles as the FP64-golden long-H fallback case.
    pytest.param((7, 1026), torch.float32, 1.0, None, id="tail-f32-plain"),
    pytest.param((7, 1026), torch.float32, 4.0, 25.0, id="tail-f32-kimi"),
    pytest.param((7, 1026), torch.bfloat16, 1.0, None, id="tail-bf16-plain"),
    pytest.param((7, 1026), torch.bfloat16, 4.0, 25.0, id="tail-bf16-kimi"),
    pytest.param((7, 1026), torch.float16, 1.0, None, id="tail-fp16-plain"),
    pytest.param((7, 1026), torch.float16, 4.0, 25.0, id="tail-fp16-kimi"),
    # Typical model sizes; each keeps only the combos that add tiling coverage.
    # kimi moe decode: 1 token * top-16 experts; short-H full-width tiles.
    pytest.param((128, 1280), torch.bfloat16, 4.0, 25.0, id="decode-bf16-kimi"),
    pytest.param((128, 1280), torch.float32, 4.0, 25.0, id="decode-f32-kimi"),
    # Odd row count, aligned short-H, and the plain-params backward branch.
    pytest.param((257, 960), torch.bfloat16, 1.0, None, id="odd-rows-bf16-plain"),
    # kimi moe decode width: short-H tiles at the whole-row budget.
    pytest.param((16, 6144), torch.bfloat16, 1.0, None, id="moe-decode-bf16-plain"),
    # kimi moe prefill: 512 tokens * top-16 experts, many row blocks.
    pytest.param((8192, 6144), torch.bfloat16, 4.0, 25.0, id="prefill-bf16-kimi"),
    # kimi shared experts (2 * 3072): forward short-H but backward long-H.
    pytest.param((1024, 12288), torch.bfloat16, 4.0, 25.0, id="shared-bf16-kimi"),
    # kimi dense mlp (intermediate_size=33792): long-H aligned-divisor tiles.
    pytest.param((64, 67584), torch.bfloat16, 4.0, 25.0, id="dense-bf16-kimi"),
    pytest.param((64, 67584), torch.float16, 4.0, 25.0, id="dense-fp16-kimi"),
]

# Kimi-K3 activation_situ_beta=4.0, activation_situ_linear_beta=25.0.
SITU_AND_MUL_PARAMS = [(1.0, None), (4.0, 25.0)]


@pytest.mark.api("functions.situ_and_mul")
@pytest.mark.parametrize("shape,dtype,beta,linear_beta", SITU_AND_MUL_ACCURACY_CASES)
@pytest.mark.accuracy
def test_situ_and_mul_accuracy(accuracy_backend, shape, dtype, beta, linear_beta):
    """Forward output and input gradient inside the Tier 1 dual-reference budget.

    ``y`` (accelerator) is bounded against the CPU same-precision reference
    ``b`` and the CPU +1-tier golden ``g`` (FP32 for BF16/FP16 inputs, FP64 for
    FP32 inputs) via the peak/RMSE/bias ratios, replacing the previous
    on-device torch-formula reference with fixed tolerances.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    inputs = (torch.randn(shape, device=device, dtype=dtype),)
    check_dual_reference(
        partial(F.situ_and_mul, beta=beta, linear_beta=linear_beta), inputs, implementation=implementation
    )


@pytest.mark.api("functions.situ_and_mul")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "beta,linear_beta",
    [pytest.param(1.0, None, id="plain"), pytest.param(4.0, 25.0, id="kimi")],
)
def test_situ_and_mul_strided_inputs(accuracy_backend, beta, linear_beta):
    """Non-contiguous [gate | up] rows under the same Tier 1 dual check.

    Dense-permuted layouts keep their strides through the input clones in
    check_dual_reference, so the device kernels really see strided rows;
    sliced views would be densified instead. Layout coverage is
    dtype-independent, so only the serving dtype runs here.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(3)
    x = torch.randn(1026, 33, device=device, dtype=torch.bfloat16).T
    check_dual_reference(
        partial(F.situ_and_mul, beta=beta, linear_beta=linear_beta), (x,), implementation=implementation
    )


@pytest.mark.api("functions.situ_and_mul")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "distribution,dtype,beta,linear_beta",
    [
        pytest.param("shifted-scales", torch.bfloat16, 1.0, None, id="shifted-bf16-plain"),
        pytest.param("shifted-scales", torch.bfloat16, 4.0, 25.0, id="shifted-bf16-kimi"),
        pytest.param("shifted-scales", torch.float32, 4.0, 25.0, id="shifted-f32-kimi"),
        pytest.param("gate-up-magnitudes", torch.bfloat16, 1.0, None, id="gate-up-bf16-plain"),
        pytest.param("gate-up-magnitudes", torch.bfloat16, 4.0, 25.0, id="gate-up-bf16-kimi"),
        pytest.param("gate-up-magnitudes", torch.float16, 4.0, 25.0, id="gate-up-fp16-kimi"),
    ],
)
def test_situ_and_mul_input_distributions(accuracy_backend, distribution, dtype, beta, linear_beta):
    """Standard section 4 input distributions: non-zero mean with a distinct
    scale, and gate/up halves two orders of magnitude apart.

    The distributions are built in FP32 and quantized once, so the inputs
    really carry the intended statistics; the golden re-upcasts the same
    quantized values, per the standard's upgrade-before-reference rule.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(11)
    x = torch.randn(257, 960, device=device)
    if distribution == "shifted-scales":
        x = x * 0.5 + 3.0
    else:
        # Gate half two orders of magnitude below the up half: the small gate
        # contribution sits near the low-precision resolution of the product.
        half = x.shape[-1] // 2
        x = torch.cat((x[..., :half] * 1e-2, x[..., half:] * 1e2), dim=-1)
    inputs = (x.to(dtype),)
    check_dual_reference(
        partial(F.situ_and_mul, beta=beta, linear_beta=linear_beta), inputs, implementation=implementation
    )


@pytest.mark.api("functions.situ_and_mul")
@pytest.mark.parametrize("shape", [(128, 1280), (16, 6144)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.bitwise
def test_situ_and_mul_bitwise(accuracy_backend, dtype, shape):
    implementation, _, device = accuracy_backend
    x = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    inputs = (x,)
    assert_repeatable(partial(F.situ_and_mul, beta=4.0, linear_beta=25.0, implementation=implementation), inputs)


@pytest.mark.api("functions.situ_and_mul")
def test_situ_and_mul_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith(("npu.a2", "npu.a5")):
        pytest.skip("NPU Triton fake metadata")
    preload("situ_and_mul", implementation="triton", target=target)
    ops = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    # Even last dimension for the [gate | up] halves, non-contiguous like silu's .T case.
    x = torch.randn(14, 18, device=device, dtype=torch.bfloat16).T
    grad = torch.randn(x.shape[:-1] + (x.shape[-1] // 2,), device=device, dtype=x.dtype)
    torch.library.opcheck(ops.situ_and_mul_fwd.default, (x, 4.0, 25.0), test_utils=("test_faketensor",))
    torch.library.opcheck(ops.situ_and_mul_bwd.default, (grad, x, 4.0, 25.0), test_utils=("test_faketensor",))


@pytest.mark.api("functions.situ_and_mul")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_situ_and_mul_compiled_layout(accuracy_backend, backend):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU contiguous-output contract")
    implementation = implementation or "triton"
    preload("situ_and_mul", implementation=implementation)
    # Keep the non-contiguous .T layout but an even last dimension for [gate | up].
    x = torch.randn(14, 18, device=device, dtype=torch.bfloat16).T.requires_grad_()
    inputs = (x,)

    def run(*args):
        output = F.situ_and_mul(*args, beta=4.0, linear_beta=25.0, implementation=implementation)
        outputs = output if isinstance(output, tuple) else (output,)
        return outputs, tuple((y.stride(), y.is_contiguous()) for y in outputs)

    try:
        eager, metadata = run(*inputs)
        actual, captured_metadata = compile_fullgraph(run, backend=backend)(*inputs)
        assert captured_metadata == metadata
        assert all(y.is_contiguous() for y in actual)
        assert captured_metadata == tuple((y.stride(), y.is_contiguous()) for y in actual)
        reference = F.situ_and_mul(*inputs, beta=4.0, linear_beta=25.0, implementation="torch")
        reference = reference if isinstance(reference, tuple) else (reference,)
        for y, expected in zip(actual, reference):
            torch.testing.assert_close(y, expected, rtol=2e-2, atol=2e-2)
        upstream = tuple(torch.randn_like(y) for y in eager)
        grads = torch.autograd.grad(actual, inputs, upstream)
        expected_grads = torch.autograd.grad(reference, inputs, upstream)
        for grad, expected in zip(grads, expected_grads):
            torch.testing.assert_close(grad, expected, rtol=2e-2, atol=2e-2)
    finally:
        torch._dynamo.reset()


@pytest.mark.reference
@pytest.mark.parametrize("beta,linear_beta", SITU_AND_MUL_PARAMS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_situ_and_mul_reference_matches_cpu_fp64(beta, linear_beta, dtype):
    # A CPU FP64 oracle pins the torch reference semantics; reference tests
    # stay free of accelerator fixtures per the marker contract in pytest.ini.
    gate = torch.linspace(-8, 8, 501, dtype=torch.float32)
    up = torch.linspace(-64, 64, 501, dtype=torch.float32)
    x = torch.cat((gate, up), dim=-1).to(dtype).requires_grad_()
    reference_x = x.detach().double().requires_grad_()

    actual = F.situ_and_mul(x, beta=beta, linear_beta=linear_beta, implementation="torch")
    reference_gate, reference_up = reference_x.chunk(2, dim=-1)
    expected = beta * torch.tanh(reference_gate / beta) * torch.sigmoid(reference_gate)
    if linear_beta is not None:
        reference_up = linear_beta * torch.tanh(reference_up / linear_beta)
    expected = (expected * reference_up).to(x.dtype)
    actual_grad = torch.autograd.grad(actual.sum(), x)[0]
    expected_grad = torch.autograd.grad(expected.sum(), reference_x)[0]
    assert_close(actual, expected.to(x), dtype)
    assert_close(actual_grad, expected_grad.to(x), dtype)
