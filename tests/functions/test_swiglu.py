"""Tests for functions.swiglu."""

from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from tests._checks import assert_close
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference
from tests._checks import check_interleaved_streams
from tests._checks import check_nondefault_stream_lifetime
from tests._checks import check_queued_storage_resize
from tests._checks import check_stream_storage_retirement
from tests._checks import clone_with_grad
from tests._checks import comparison_dtype
from tests._compile import compile_fullgraph

ACTIVATION_SHAPES = [(7, 513), (128, 128), (256, 128), (999, 2049), (1024, 2048)]
SWIGLU_SHAPES = ACTIVATION_SHAPES + [(257, 480), (2048, 1536)]


@pytest.mark.api("functions.swiglu")
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
@pytest.mark.parametrize("limit", [0.0, 0.5])
@pytest.mark.parametrize("shape", SWIGLU_SHAPES)
@pytest.mark.parametrize("scale_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.accuracy
def test_swiglu_accuracy(accuracy_backend, dtype, limit, shape, scale_dtype):
    implementation, target, device = accuracy_backend
    generate = torch.rand if shape in ACTIVATION_SHAPES[1:] else torch.randn
    if shape == (128, 128):
        inputs = tuple((generate(shape, device=device, dtype=torch.float32) * 2.5 - 1.2).to(dtype).requires_grad_(True) for _ in range(2))
    else:
        inputs = tuple(generate(shape, device=device, dtype=dtype, requires_grad=True) for _ in range(2))
    if scale_dtype is not None:
        inputs += (torch.randn(shape[:-1], device=device, dtype=scale_dtype, requires_grad=True),)
    check_dual_reference(partial(F.swiglu, swiglu_limit=limit), inputs, implementation=implementation)


@pytest.mark.api("functions.swiglu")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_swiglu_large_shape_on_device(accuracy_backend, dtype):
    """Guard large-token tiling/indexing boundaries on NPU without CPU overhead."""
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU large-shape device-reference check")
    inputs = tuple(torch.randn((16384, 4096), device=device, dtype=dtype, requires_grad=True) for _ in range(2))
    ref_inputs = clone_with_grad(inputs)
    actual = F.swiglu(*inputs, implementation=implementation)
    expected = F.swiglu(*ref_inputs, implementation="torch")
    assert_close(actual, expected, dtype)
    upstream = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    expected_grads = torch.autograd.grad(expected, ref_inputs, upstream)
    assert_close(actual_grads, expected_grads, dtype, name="grad")


@pytest.mark.api("functions.swiglu")
@pytest.mark.parametrize("limit", [0.0, 0.5])
@pytest.mark.parametrize("shape", SWIGLU_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.bitwise
def test_swiglu_bitwise(accuracy_backend, limit, dtype, shape, scale_dtype):
    implementation, _, device = accuracy_backend
    generate = torch.rand if shape in ACTIVATION_SHAPES[1:] else torch.randn
    x = generate(shape, device=device, dtype=dtype, requires_grad=True)
    inputs = (x, generate(shape, device=device, dtype=dtype, requires_grad=True))
    if scale_dtype is not None:
        inputs += (torch.randn(shape[:-1], device=device, dtype=scale_dtype, requires_grad=True),)
    options = {"swiglu_limit": limit}
    assert_repeatable(partial(F.swiglu, implementation=implementation, **options), inputs)


@pytest.mark.api("functions.swiglu")
@pytest.mark.parametrize("scale_dtype", [None, torch.bfloat16, torch.float32])
def test_swiglu_fake_metadata(accuracy_backend, scale_dtype):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith(("npu.a2", "npu.a5")):
        pytest.skip("NPU Triton fake metadata")
    preload("swiglu", implementation="triton", target=target)
    ops = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    x = torch.randn(17, 7, device=device, dtype=torch.bfloat16).T
    scales = torch.randn(14, device=device, dtype=scale_dtype)[::2] if scale_dtype is not None else None
    inputs = (x, torch.randn_like(x), scales)
    torch.library.opcheck(ops.swiglu_fwd.default, inputs, test_utils=("test_faketensor",))
    torch.library.opcheck(ops.swiglu_bwd.default, (torch.randn_like(x), *inputs), test_utils=("test_faketensor",))


@pytest.mark.api("functions.swiglu")
@pytest.mark.parametrize("scale_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_swiglu_compiled_layout(accuracy_backend, backend, scale_dtype):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU contiguous-output contract")
    implementation = implementation or "triton"
    preload("swiglu", implementation=implementation)
    x = torch.randn(17, 7, device=device, dtype=torch.bfloat16).T.requires_grad_()
    inputs = (x, torch.randn_like(x, requires_grad=True))
    if scale_dtype is not None:
        scales = torch.randn(14, device=device, dtype=scale_dtype)[::2].requires_grad_()
        inputs += (scales,)

    def run(*args):
        output = F.swiglu(*args, implementation=implementation)
        outputs = output if isinstance(output, tuple) else (output,)
        return outputs, tuple((y.stride(), y.is_contiguous()) for y in outputs)

    try:
        eager, metadata = run(*inputs)
        actual, captured_metadata = compile_fullgraph(run, backend=backend)(*inputs)
        assert captured_metadata == metadata
        assert all(y.is_contiguous() for y in actual)
        assert captured_metadata == tuple((y.stride(), y.is_contiguous()) for y in actual)
        reference = F.swiglu(*inputs, implementation="torch")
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


@pytest.mark.api("functions.swiglu")
def test_swiglu_native_queue_and_guard(accuracy_backend, operator_test):
    implementation, target, device = accuracy_backend
    if operator_test["swiglu"] != "native" or not target.startswith("npu.a2"):
        pytest.skip("A2 native swiglu queue/guard regression")
    fn = partial(F.swiglu, implementation="native")
    contiguous_inputs = (
        torch.randn(64, 128, device=device, dtype=torch.bfloat16, requires_grad=True),
        torch.randn(64, 128, device=device, dtype=torch.bfloat16, requires_grad=True),
    )
    alt_inputs = (
        torch.randn(64, 128, device=device, dtype=torch.float16, requires_grad=True),
        torch.randn(64, 128, device=device, dtype=torch.float16, requires_grad=True),
    )
    noncontiguous_inputs = (
        torch.randn(128, 64, device=device, dtype=torch.bfloat16).t().requires_grad_(),
        torch.randn(128, 64, device=device, dtype=torch.bfloat16).t().requires_grad_(),
    )
    check_nondefault_stream_lifetime(fn, noncontiguous_inputs, backward=True)
    check_interleaved_streams(fn, contiguous_inputs, alt_inputs, backward=True)
    check_queued_storage_resize(fn, contiguous_inputs, backward=True)
    check_stream_storage_retirement(fn, contiguous_inputs, backward=True)

