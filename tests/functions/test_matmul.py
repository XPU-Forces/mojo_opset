"""Tests for functions.matmul."""

from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from tests._checks import assert_close
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference

MATMUL_SHAPES = [
    ((64, 64), (64, 64)),
    ((17, 31), (31, 48)),
    ((4, 64, 32), (32, 16)),
    ((512,), (512, 256)),
    ((256, 512), (512,)),
    ((512,), (512,)),
    ((2, 3, 64, 32), (32, 16)),
    ((2, 1, 2, 1, 8, 16), (16, 4)),
]


@pytest.mark.reference
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_matmul_reference_matches_cpu(dtype):
    a = torch.rand(4, 8, 16, dtype=dtype) - 0.5
    b = torch.rand(16, 12, dtype=dtype) - 0.5
    actual = F.matmul(a, b, implementation="torch")
    assert_close(actual, torch.matmul(a, b), dtype)


@pytest.mark.reference
@pytest.mark.accuracy
def test_matmul_reference_rejects_rank():
    with pytest.raises(ValueError, match="rank >= 1"):
        F.matmul(torch.tensor(3.0), torch.tensor(3.0), implementation="torch")


@pytest.mark.reference
@pytest.mark.accuracy
def test_matmul_reference_rejects_requires_grad():
    a = torch.randn(16, 16, requires_grad=True)
    b = torch.randn(16, 16)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        F.matmul(a, b, implementation="torch")


@pytest.mark.api("functions.matmul")
@pytest.mark.parametrize("shapes", MATMUL_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.accuracy
def test_matmul_accuracy(accuracy_backend, shapes, dtype):
    implementation, _, device = accuracy_backend
    a_shape, b_shape = shapes
    a = torch.rand(*a_shape, device=device, dtype=dtype) - 0.5
    b = torch.rand(*b_shape, device=device, dtype=dtype) - 0.5
    check_dual_reference(F.matmul, (a, b), implementation=implementation, backward=False)


@pytest.mark.api("functions.matmul")
@pytest.mark.parametrize("shapes", MATMUL_SHAPES[:3])
@pytest.mark.bitwise
def test_matmul_bitwise(accuracy_backend, shapes):
    implementation, _, device = accuracy_backend
    a_shape, b_shape = shapes
    a = torch.rand(*a_shape, device=device, dtype=torch.float32) - 0.5
    b = torch.rand(*b_shape, device=device, dtype=torch.float32) - 0.5
    assert_repeatable(partial(F.matmul, implementation=implementation), (a, b), backward=False)


@pytest.mark.api("functions.matmul")
@pytest.mark.accuracy
def test_matmul_requires_grad_input_under_no_grad(accuracy_backend):
    implementation, _, device = accuracy_backend
    a = torch.rand(2, 3, 64, 32, device=device, dtype=torch.float32).requires_grad_()
    b = torch.rand(32, 16, device=device, dtype=torch.float32)
    with torch.no_grad():
        actual = F.matmul(a, b, implementation=implementation)
        expected = F.matmul(a, b, implementation="torch")
    assert_close(actual, expected, torch.float32)


@pytest.mark.api("functions.matmul")
@pytest.mark.parametrize("shapes", [((4, 8, 0), (0, 16)), ((0, 8, 16), (16, 4)), ((4, 8, 16), (16, 0))])
@pytest.mark.accuracy
def test_matmul_empty_dimensions(accuracy_backend, shapes):
    implementation, _, device = accuracy_backend
    a_shape, b_shape = shapes
    a = torch.rand(*a_shape, device=device, dtype=torch.float32)
    b = torch.rand(*b_shape, device=device, dtype=torch.float32)
    actual = F.matmul(a, b, implementation=implementation)
    expected = F.matmul(a, b, implementation="torch")
    assert actual.shape == expected.shape
    assert_close(actual, expected, torch.float32)


@pytest.mark.api("functions.matmul")
def test_matmul_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    from mojo_opset import Target
    from mojo_opset.functions._dispatch import resolve_implementation

    selected = implementation or resolve_implementation("matmul", Target.parse(target))
    if selected != "catlass":
        pytest.skip("only the CATLASS provider exposes a fake-registered custom op")
    preload("matmul", implementation="catlass", target=target)
    from mojo_opset.kernels.npu_a5_catlass.matmul import matmul_fwd

    cases = [
        (torch.empty(2, 3, 4, 8, device=device), torch.empty(8, 16, device=device)),
        (torch.empty(8, device=device), torch.empty(8, 16, device=device)),
        (torch.empty(8, device=device), torch.empty(8, device=device)),
    ]
    for a, b in cases:
        torch.library.opcheck(matmul_fwd, (a, b), test_utils=("test_faketensor",))
