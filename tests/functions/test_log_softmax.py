"""Tests for functions.log_softmax."""

from functools import partial

import pytest
import torch

from mojo_opset import Target
from mojo_opset import functions as F
from mojo_opset import preload
from mojo_opset.functions._dispatch import resolve_implementation
from tests._checks import assert_bitwise_equal
from tests._checks import assert_close
from tests._checks import assert_repeatable

LOG_SOFTMAX_SHAPES = [
    (16, 64),
    (17, 129),
    (64, 1024),
    (3, 7, 513),
    (2, 3, 4, 65),
    (3, 33000),  # above the whole-row limits: streaming path for every dtype
]

DTYPES = [torch.float16, torch.bfloat16, torch.float32]


# The reference runs torch's half-precision log_softmax, while this kernel
# accumulates the row max/sum in f32 and rounds once on write-out. The two
# therefore round at different stages; 1-2 ulp differences are expected, so
# half precision gets an explicit ulp-scale budget instead of the f32 default.
HALF_TOLERANCE = {
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=1.5e-2, atol=1.5e-2),
}


def check_forward_backward(implementation, x):
    """Compare the candidate forward and backward against the torch reference."""
    tolerance = HALF_TOLERANCE.get(x.dtype, {})
    actual_x = x.detach().clone().requires_grad_(True)
    expected_x = x.detach().clone().requires_grad_(True)
    actual = F.log_softmax(actual_x, implementation=implementation)
    expected = F.log_softmax(expected_x, implementation="torch")
    assert_close(actual, expected, x.dtype, **tolerance)
    upstream = torch.randn_like(actual)
    actual_grad = torch.autograd.grad(actual, actual_x, upstream)[0]
    expected_grad = torch.autograd.grad(expected, expected_x, upstream)[0]
    assert_close(actual_grad, expected_grad, x.dtype, **tolerance)


@pytest.mark.reference
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", DTYPES)
def test_log_softmax_reference_matches_torch(dtype):
    x = torch.randn(8, 33, dtype=dtype) * 4
    check_forward_backward("torch", x)


@pytest.mark.reference
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", DTYPES)
def test_log_softmax_reference_preserves_dtype(dtype):
    x = torch.randn(6, 17, dtype=dtype)
    y = F.log_softmax(x, implementation="torch")
    assert y.dtype == x.dtype and y.shape == x.shape


@pytest.mark.reference
@pytest.mark.accuracy
def test_log_softmax_reference_accepts_last_dim():
    x = torch.randn(3, 4, 5)
    actual = F.log_softmax(x, dim=2, implementation="torch")
    assert_close(actual, torch.log_softmax(x, dim=2), torch.float32)
    actual = F.log_softmax(x, dim=-1, implementation="torch")
    assert_close(actual, torch.log_softmax(x, dim=-1), torch.float32)


@pytest.mark.reference
@pytest.mark.accuracy
@pytest.mark.parametrize("dim", [0, 1, -2])
def test_log_softmax_reference_rejects_non_last_dim(dim):
    x = torch.randn(3, 4, 5)
    with pytest.raises(ValueError, match="last dimension"):
        F.log_softmax(x, dim=dim, implementation="torch")


@pytest.mark.reference
@pytest.mark.accuracy
def test_log_softmax_reference_rejects_empty_last_dim():
    with pytest.raises(ValueError, match="non-empty last dimension"):
        F.log_softmax(torch.empty(2, 0), implementation="torch")


@pytest.mark.reference
@pytest.mark.accuracy
def test_log_softmax_reference_rejects_scalar():
    with pytest.raises(ValueError, match="at least one dimension"):
        F.log_softmax(torch.tensor(1.0), implementation="torch")


@pytest.mark.reference
@pytest.mark.accuracy
def test_log_softmax_reference_empty_batch():
    x = torch.empty(0, 8)
    assert F.log_softmax(x, implementation="torch").shape == (0, 8)


@pytest.mark.api("functions.log_softmax")
@pytest.mark.parametrize("shape", LOG_SOFTMAX_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.accuracy
def test_log_softmax_accuracy(accuracy_backend, shape, dtype):
    implementation, _, device = accuracy_backend
    x = torch.randn(shape, device=device, dtype=dtype) * 4
    check_forward_backward(implementation, x)


@pytest.mark.api("functions.log_softmax")
@pytest.mark.accuracy
def test_log_softmax_empty_batch(accuracy_backend):
    implementation, _, device = accuracy_backend
    x = torch.empty(0, 16, device=device, dtype=torch.float32, requires_grad=True)
    actual = F.log_softmax(x, implementation=implementation)
    assert actual.shape == (0, 16) and actual.dtype == torch.float32


@pytest.mark.api("functions.log_softmax")
@pytest.mark.parametrize("shape", LOG_SOFTMAX_SHAPES[:3])
@pytest.mark.bitwise
def test_log_softmax_bitwise(accuracy_backend, shape):
    implementation, _, device = accuracy_backend
    x = torch.randn(shape, device=device, dtype=torch.float32, requires_grad=True)
    assert_repeatable(partial(F.log_softmax, implementation=implementation), (x,), backward=True)


@pytest.mark.api("functions.log_softmax")
@pytest.mark.bitwise
def test_log_softmax_batch_invariant(accuracy_backend):
    """Rows must stay byte-identical when the same values are regrouped into batches."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    head = torch.randn(4, 129, device=device, dtype=torch.float32)
    tail = torch.randn(5, 129, device=device, dtype=torch.float32)
    joined = torch.cat([head, tail], dim=0)

    def forward(x):
        return F.log_softmax(x, implementation=implementation)

    y_head = forward(head)
    y_tail = forward(tail)
    y_joined = forward(joined)
    assert_bitwise_equal(y_joined[:4], y_head, phase="forward")
    assert_bitwise_equal(y_joined[4:], y_tail, phase="forward")
    # Regroup the same rows under a different leading shape.
    assert_bitwise_equal(forward(head.view(2, 2, 129)).view(4, 129), y_head, phase="forward_shape")

    grad_head = torch.randn_like(head)
    grad_tail = torch.randn_like(tail)
    grad_joined = torch.cat([grad_head, grad_tail], dim=0)

    def backward(x, grad):
        x = x.detach().clone().requires_grad_(True)
        y = forward(x)
        return torch.autograd.grad(y, x, grad)[0]

    dx_head = backward(head, grad_head)
    dx_tail = backward(tail, grad_tail)
    dx_joined = backward(joined, grad_joined)
    assert_bitwise_equal(dx_joined[:4], dx_head, phase="backward")
    assert_bitwise_equal(dx_joined[4:], dx_tail, phase="backward")


@pytest.mark.api("functions.log_softmax")
@pytest.mark.accuracy
def test_log_softmax_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    selected = implementation or resolve_implementation("log_softmax", Target.parse(target))
    if selected != "catlass":
        pytest.skip("only the CATLASS provider exposes fake-registered custom ops")
    preload("log_softmax", implementation="catlass", target=target)
    from mojo_opset.kernels.npu_a5_catlass.log_softmax import log_softmax_bwd
    from mojo_opset.kernels.npu_a5_catlass.log_softmax import log_softmax_fwd

    x = torch.empty(32, 48, device=device, dtype=torch.float32)
    grad = torch.empty_like(x)
    torch.library.opcheck(log_softmax_fwd, (x,), test_utils=("test_faketensor",))
    torch.library.opcheck(log_softmax_bwd, (x, grad), test_utils=("test_faketensor",))
