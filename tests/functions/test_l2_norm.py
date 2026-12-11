"""Tests for functions.l2_norm.

Accuracy cases follow the two-tier CPU dual-reference standard: the accelerator
output ``y`` is bounded against the CPU same-precision reference ``b`` and the
CPU +1-tier golden ``g`` (FP32 for FP16/BF16, FP64 for FP32) via peak, RMSE and
bias ratios. The operator is inference-only, so every dual check sets
``backward=False``. Shape, dtype and option combinations stay on the kernel
paths they exercise instead of a full cross product.
"""

from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from tests._checks import assert_close
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference
from tests._compile import compile_fullgraph

# Whole-row tiles stop at the largest power-of-two BD that fits UB on both
# A2 (192 KiB) and A5 (248 KiB): BD * 4 * 3 bytes <= buffer, so BD = 16384.
# D = 16385 rounds up to 32768 and takes the chunked kernel.
WHOLE_ROW_LIMIT = 16384

# Representative rows: empty and minimum sizes, QK-norm head widths, an
# unaligned tail, serving hidden sizes, a rank-3 view, the whole-row limit
# and both chunked widths. Dtype is fully crossed only on the tail shape;
# every other shape keeps the dtype that exercises its path.
L2_NORM_ACCURACY_CASES = [
    pytest.param((0, 128), torch.bfloat16, id="empty"),
    pytest.param((1, 1), torch.bfloat16, id="minimal"),
    pytest.param((1,), torch.float32, id="rank1-fp32"),
    pytest.param((8, 128), torch.bfloat16, id="head-bf16"),
    pytest.param((8, 128), torch.float16, id="head-fp16"),
    pytest.param((7, 513), torch.bfloat16, id="tail-bf16"),
    pytest.param((7, 513), torch.float16, id="tail-fp16"),
    pytest.param((7, 513), torch.float32, id="tail-fp32"),
    pytest.param((4, 5120), torch.bfloat16, id="hidden-5120"),
    pytest.param((4, 7168), torch.float16, id="hidden-7168"),
    pytest.param((2, 3, 256), torch.bfloat16, id="rank3"),
    pytest.param((2, 1, 1, 1, 1, 1, 1, 127), torch.bfloat16, id="rank8"),
    pytest.param((3, WHOLE_ROW_LIMIT), torch.float16, id="whole-row-limit"),
    pytest.param((3, WHOLE_ROW_LIMIT + 1), torch.bfloat16, id="chunked-first"),
    pytest.param((2, 2 * WHOLE_ROW_LIMIT), torch.float16, id="chunked-wide"),
]


def _high_precision_l2(x, eps=1e-6, output_dtype=None):
    """L2 norm in the tensor's dtype, ignoring a store cast.

    ``check_dual_reference`` already upcasts the golden inputs. The public
    operator then casts to ``output_dtype`` on store, which would collapse the
    golden back to the output precision. Dropping that cast keeps ``g`` one
    tier above ``y`` and ``b``.
    """
    del output_dtype
    values = x if x.dtype in (torch.float32, torch.float64) else x.to(torch.float32)
    return values * torch.rsqrt(values.square().sum(dim=-1, keepdim=True) + eps)


@pytest.mark.api("functions.l2_norm")
@pytest.mark.parametrize("shape,dtype", L2_NORM_ACCURACY_CASES)
@pytest.mark.accuracy
def test_l2_norm_accuracy(accuracy_backend, shape, dtype):
    """Forward output stays inside the Tier 1 dual-reference budget."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    x = torch.randn(shape, device=device, dtype=dtype)
    check_dual_reference(F.l2_norm, (x,), implementation=implementation, backward=False)


@pytest.mark.api("functions.l2_norm")
@pytest.mark.parametrize("eps", [1e-12, 1e-6, 1.0, 1e6], ids=lambda value: f"{value:g}")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.accuracy
def test_l2_norm_eps(accuracy_backend, dtype, eps):
    """Negligible, default and eps-dominated scales on the unaligned tail."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(1)
    x = torch.randn(7, 513, device=device, dtype=dtype)
    check_dual_reference(partial(F.l2_norm, eps=eps), (x,), implementation=implementation, backward=False)


@pytest.mark.api("functions.l2_norm")
@pytest.mark.parametrize(
    "dtype,output_dtype",
    [
        pytest.param(torch.bfloat16, torch.float16, id="bf16-to-fp16"),
        pytest.param(torch.bfloat16, torch.float32, id="bf16-to-fp32"),
        pytest.param(torch.float16, torch.bfloat16, id="fp16-to-bf16"),
        pytest.param(torch.float16, torch.float32, id="fp16-to-fp32"),
        pytest.param(torch.float32, torch.bfloat16, id="fp32-to-bf16"),
        pytest.param(torch.float32, torch.float16, id="fp32-to-fp16"),
    ],
)
@pytest.mark.accuracy
def test_l2_norm_output_dtype(accuracy_backend, dtype, output_dtype):
    """Cast on store. The golden stays in the upcast compute dtype."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(2)
    x = torch.randn(8, 512, device=device, dtype=dtype)
    check_dual_reference(
        partial(F.l2_norm, output_dtype=output_dtype),
        (x,),
        implementation=implementation,
        backward=False,
        golden_fn=_high_precision_l2,
    )
    actual = F.l2_norm(x, output_dtype=output_dtype, implementation=implementation)
    assert actual.dtype == output_dtype
    assert actual.shape == x.shape
    assert actual.is_contiguous()


@pytest.mark.api("functions.l2_norm")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "distribution,dtype",
    [
        pytest.param("large-mean-low-variance", torch.bfloat16, id="mean-bf16"),
        pytest.param("large-mean-low-variance", torch.float32, id="mean-fp32"),
        pytest.param("row-magnitudes", torch.bfloat16, id="magnitudes-bf16"),
        pytest.param("row-magnitudes", torch.float16, id="magnitudes-fp16"),
    ],
)
def test_l2_norm_input_distributions(accuracy_backend, distribution, dtype):
    """Standard section 4: large-mean low-variance Norm inputs, and rows whose
    two halves differ by four orders of magnitude.

    Distributions are built in FP32 and quantized once, so the inputs carry
    the intended statistics. The golden re-upcasts those quantized values.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(3)
    x = torch.randn(7, 513, device=device)
    if distribution == "large-mean-low-variance":
        x = x * 0.05 + 4.0
    else:
        half = x.shape[-1] // 2
        x = torch.cat((x[..., :half] * 1e-2, x[..., half:] * 1e2), dim=-1)
    check_dual_reference(F.l2_norm, (x.to(dtype),), implementation=implementation, backward=False)


@pytest.mark.api("functions.l2_norm")
@pytest.mark.accuracy
def test_l2_norm_strided_input(accuracy_backend):
    """A transposed view keeps its strides into the kernel and stores contiguously.

    Dense-permuted layouts survive the input clones in ``check_dual_reference``.
    Layout coverage is dtype-independent, so only the serving dtype runs here.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(4)
    x = torch.randn(256, 64, device=device, dtype=torch.bfloat16).t()
    assert not x.is_contiguous()
    check_dual_reference(F.l2_norm, (x,), implementation=implementation, backward=False)
    actual = F.l2_norm(x, implementation=implementation)
    assert actual.is_contiguous()
    assert actual.shape == x.shape


@pytest.mark.api("functions.l2_norm")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.accuracy
def test_l2_norm_all_zeros(accuracy_backend, dtype):
    """All-zero rows stay finite: eps alone defines the norm."""
    implementation, _, device = accuracy_backend
    x = torch.zeros(4, 7, device=device, dtype=dtype)
    check_dual_reference(F.l2_norm, (x,), implementation=implementation, backward=False)
    actual = F.l2_norm(x, implementation=implementation)
    assert torch.isfinite(actual).all()


@pytest.mark.api("functions.l2_norm")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.accuracy
def test_l2_norm_nonfinite(accuracy_backend, dtype):
    """NaN and signed infinities keep the reference pattern.

    A NaN on either side fails the dual-reference element rule, so this case
    checks placement directly and does not claim a tolerance pass.
    """
    implementation, _, device = accuracy_backend
    values = [float("nan"), float("inf"), float("-inf"), 1.0, -2.0, 0.5]
    x = torch.tensor(values, device=device, dtype=dtype).reshape(2, 3)
    actual = F.l2_norm(x, implementation=implementation)
    expected = F.l2_norm(x, implementation="torch")
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    for check, label in (
        (torch.isnan, "NaN"),
        (torch.isposinf, "+inf"),
        (torch.isneginf, "-inf"),
    ):
        assert torch.equal(check(actual), check(expected)), f"{label} pattern differs from the reference"


@pytest.mark.api("functions.l2_norm")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.bitwise
def test_l2_norm_bitwise(accuracy_backend, dtype):
    implementation, _, device = accuracy_backend
    torch.manual_seed(5)
    x = torch.randn(7, 513, device=device, dtype=dtype)
    assert_repeatable(partial(F.l2_norm, implementation=implementation), (x,), backward=False)


@pytest.mark.api("functions.l2_norm")
@pytest.mark.accuracy
def test_l2_norm_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith(("npu.a2", "npu.a5")):
        pytest.skip("NPU Triton fake metadata")
    preload("l2_norm", implementation="triton", target=target)
    ops = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    x = torch.randn(17, 7, device=device, dtype=torch.bfloat16).T
    torch.library.opcheck(ops.l2_norm_fwd.default, (x, 1e-6, None), test_utils=("test_faketensor",))


@pytest.mark.api("functions.l2_norm")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.accuracy
def test_l2_norm_compiled_layout(accuracy_backend, backend):
    """Compile keeps the contiguous-output contract and matches eager bitwise."""
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU contiguous-output contract")
    implementation = implementation or "triton"
    preload("l2_norm", implementation=implementation)
    x = torch.randn(17, 7, device=device, dtype=torch.bfloat16).T

    def run(values):
        output = F.l2_norm(values, implementation=implementation)
        return output, (output.stride(), output.is_contiguous())

    try:
        eager, metadata = run(x)
        actual, captured_metadata = compile_fullgraph(run, backend=backend)(x)
        assert captured_metadata == metadata
        assert actual.is_contiguous()
        assert captured_metadata == (actual.stride(), actual.is_contiguous())
        assert_close(actual, eager, rtol=0, atol=0)
    finally:
        torch._dynamo.reset()


@pytest.mark.reference
@pytest.mark.api("functions.l2_norm")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_l2_norm_reference_matches_cpu_fp64(dtype):
    """The torch reference matches an FP64 definition of x * rsqrt(sum(x^2) + eps)."""
    x = torch.linspace(-3, 3, 257, dtype=torch.float32).to(dtype)
    actual = F.l2_norm(x, eps=1e-6, implementation="torch")
    ref = x.detach().double()
    expected = (ref * torch.rsqrt(ref.square().sum() + 1e-6)).to(dtype)
    assert_close(actual, expected, dtype)


@pytest.mark.reference
@pytest.mark.api("functions.l2_norm")
@pytest.mark.parametrize("eps", [0.0, -1e-6, float("nan"), float("inf"), float("-inf")])
def test_l2_norm_rejects_nonpositive_eps(eps):
    x = torch.randn(2, 4)
    with pytest.raises(ValueError, match="eps must be positive"):
        F.l2_norm(x, eps=eps, implementation="torch")


@pytest.mark.reference
@pytest.mark.api("functions.l2_norm")
@pytest.mark.parametrize(
    "x",
    [
        pytest.param(torch.randint(0, 9, (2, 4), dtype=torch.int32), id="int"),
        pytest.param(torch.randn(2, 0), id="empty_last_dim"),
        pytest.param(torch.tensor(1.0), id="scalar_0d"),
    ],
)
def test_l2_norm_rejects_invalid_input(x):
    with pytest.raises(ValueError, match="floating input with a nonempty last dimension"):
        F.l2_norm(x, implementation="torch")


@pytest.mark.reference
@pytest.mark.api("functions.l2_norm")
def test_l2_norm_rejects_autograd():
    x = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        F.l2_norm(x, implementation="torch")
