"""Tests for functions.reduce_mean."""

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

REDUCE_MEAN_CASES = [
    ((4, 8, 16), 1),
    ((4, 8, 16), 2),
    ((3, 17, 33), 1),
    ((3, 17, 33), 2),
    ((2, 65, 127), 2),
    ((1, 1, 1), 1),
    ((1, 1, 1), 2),
]


@pytest.mark.reference
@pytest.mark.accuracy
@pytest.mark.parametrize("shape,axis", REDUCE_MEAN_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_reduce_mean_reference_matches_cpu(shape, axis, dtype):
    x = torch.rand(*shape, dtype=dtype) - 0.5
    actual = F.reduce_mean(x, axis, implementation="torch")
    expected = torch.mean(x, dim=axis)
    assert_close(actual, expected, dtype)
    assert actual.shape == expected.shape


@pytest.mark.reference
@pytest.mark.accuracy
@pytest.mark.parametrize("shape", [(4, 8), (2, 3, 4, 5)])
def test_reduce_mean_reference_rejects_rank(shape):
    with pytest.raises(ValueError, match="rank-3"):
        F.reduce_mean(torch.zeros(*shape), 1, implementation="torch")


@pytest.mark.reference
@pytest.mark.accuracy
@pytest.mark.parametrize("axis", [-1, 0, 3])
def test_reduce_mean_reference_rejects_axis(axis):
    with pytest.raises(ValueError, match="axis 1 or 2"):
        F.reduce_mean(torch.zeros(2, 3, 4), axis, implementation="torch")


@pytest.mark.reference
@pytest.mark.accuracy
@pytest.mark.parametrize("shape", [(0, 3, 4), (2, 0, 4), (2, 3, 0)])
def test_reduce_mean_reference_rejects_empty(shape):
    with pytest.raises(ValueError, match="non-empty"):
        F.reduce_mean(torch.zeros(*shape), 1, implementation="torch")


@pytest.mark.reference
@pytest.mark.accuracy
def test_reduce_mean_reference_rejects_requires_no_grad():
    x = torch.randn(2, 4, 8, requires_grad=True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        F.reduce_mean(x, 2, implementation="torch")


@pytest.mark.api("functions.reduce_mean")
@pytest.mark.parametrize("shape,axis", REDUCE_MEAN_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.accuracy
def test_reduce_mean_accuracy(accuracy_backend, shape, axis, dtype):
    implementation, _, device = accuracy_backend
    x = torch.rand(*shape, device=device, dtype=dtype) - 0.5
    actual = F.reduce_mean(x, axis, implementation=implementation)
    expected = F.reduce_mean(x, axis, implementation="torch")
    assert_close(actual, expected, dtype)
    assert actual.shape == expected.shape


@pytest.mark.api("functions.reduce_mean")
@pytest.mark.parametrize("shape,axis", REDUCE_MEAN_CASES)
@pytest.mark.bitwise
def test_reduce_mean_bitwise(accuracy_backend, shape, axis):
    implementation, _, device = accuracy_backend
    x = torch.rand(*shape, device=device, dtype=torch.float32) - 0.5
    run = partial(F.reduce_mean, axis=axis, implementation=implementation)
    assert_repeatable(run, (x,), backward=False)


@pytest.mark.api("functions.reduce_mean")
@pytest.mark.parametrize("axis", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reduce_mean_batch_invariant(accuracy_backend, axis, dtype):
    implementation, target, device = accuracy_backend
    selected = implementation or resolve_implementation("reduce_mean", Target.parse(target))
    if selected != "catlass":
        pytest.skip("batch invariance is a property of the CATLASS implementation")

    torch.manual_seed(2026)
    rows = torch.rand(3, 5, 7, device=device, dtype=dtype) - 0.5
    order = (2, 0, 1, 0, 2, 1, 0)

    single_group = F.reduce_mean(rows, axis, implementation=implementation)
    mixed_group = F.reduce_mean(rows[list(order)], axis, implementation=implementation)
    for position, source in enumerate(order):
        assert_bitwise_equal(mixed_group[position], single_group[source])


@pytest.mark.api("functions.reduce_mean")
@pytest.mark.accuracy
def test_reduce_mean_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    selected = implementation or resolve_implementation("reduce_mean", Target.parse(target))
    if selected != "catlass":
        pytest.skip("only the CATLASS provider exposes a fake-registered custom op")
    preload("reduce_mean", implementation="catlass", target=target)
    from mojo_opset.kernels.npu_a5_catlass.reduce_mean import reduce_mean_fwd

    x = torch.empty(4, 8, 16, device=device, dtype=torch.float32)
    torch.library.opcheck(reduce_mean_fwd, (x, 2), test_utils=("test_faketensor",))
