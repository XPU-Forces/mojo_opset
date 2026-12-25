"""Upstream KDA inputs, CPU dual references and public-autograd checks."""

import pytest
import torch

from mojo_opset import functions
from tests._checks import _cpu_copy
from tests._checks import assert_bitwise_equal
from tests._checks import assert_dual_close
from tests._checks import comparison_dtype
from tests._checks import resolve_golden_dtype
from tests._chunk_kda import CASES
from tests._chunk_kda import TRAINING_CASES
from tests._chunk_kda import make_inputs

_CASES = [
    pytest.param(case, backward, id=f"{op}-P{case.id}", marks=pytest.mark.api(f"functions.{op}"))
    for op, backward, cases in (("chunk_kda_infer", False, CASES), ("chunk_kda", True, TRAINING_CASES))
    for case in cases
]


def _run(inputs, implementation, *, autocast=False):
    kwargs, do, dht = inputs
    q = kwargs["q"]
    op = functions.chunk_kda_infer if do is None else functions.chunk_kda
    torch.manual_seed(42)
    with torch.set_grad_enabled(do is not None), torch.autocast(q.device.type, dtype=q.dtype, enabled=autocast):
        out, state = op(**kwargs, implementation=implementation)

    assert (state is not None) == kwargs["output_final_state"]
    result = {"out": out.detach()}
    if state is not None:
        result["final_state"] = state.detach()
    if do is not None:
        # Retain upstream dO and dHt rather than generating new cotangents.
        targets = {k: v for k, v in kwargs.items() if torch.is_tensor(v) and v.requires_grad}
        outputs, grads = ((out,), (do,)) if state is None else ((out, state), (do, dht))
        derivatives = torch.autograd.grad(outputs, tuple(targets.values()), grads)
        result.update({f"d{name}": grad for name, grad in zip(targets, derivatives, strict=True)})
    return result


def _reference(inputs, golden_dtype):
    kwargs, do, dht = inputs
    args = _cpu_copy(kwargs, golden_dtype=golden_dtype, requires_grad=do is not None)
    upstream = _cpu_copy((do, dht), golden_dtype=golden_dtype)
    return _run((args, *upstream), "torch")


@pytest.mark.accuracy
@pytest.mark.parametrize("case,backward", _CASES)
def test_chunk_kda_accuracy(accuracy_backend, case, backward):
    implementation, _, device = accuracy_backend
    inputs = make_inputs(case, device, backward=backward)
    dtype = comparison_dtype(inputs[0].values())
    actual = _run(inputs, implementation)
    # Finish one VJP before constructing the next graph. A packed case can
    # have 513 initial states, each containing 96 matrices of size 128 x 128.
    baseline = _reference(inputs, None)
    golden = _reference(inputs, resolve_golden_dtype(dtype))
    assert actual.keys() == baseline.keys() == golden.keys()
    for name, value in actual.items():
        assert_dual_close(value, baseline[name], golden[name], dtype, name=name)


@pytest.mark.bitwise
@pytest.mark.parametrize("case,backward", _CASES)
@pytest.mark.parametrize("autocast", [False, True], ids=["repeat", "autocast"])
def test_chunk_kda_bitwise(accuracy_backend, case, backward, autocast):
    implementation, _, device = accuracy_backend
    inputs = make_inputs(case, device, backward=backward)
    expected = _cpu_copy(_run(inputs, implementation))
    actual = _run(inputs, implementation, autocast=autocast)
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        assert_bitwise_equal(value, expected[name], phase=name)
