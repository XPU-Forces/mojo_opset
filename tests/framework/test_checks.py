"""Accuracy tolerances, fixture provider selection and bitwise repeatability checks."""

import pytest
import torch

from tests._checks import TOLERANCES
from tests._checks import assert_bitwise_equal
from tests._checks import assert_close
from tests._checks import assert_repeatable
from tests._checks import check_forward_backward
from tests._checks import comparison_dtype
from tests._fixtures import check_implementation
from tests._fixtures import check_swa_case


@pytest.mark.parametrize(
    "op,implementation,target,skipped",
    [
        ("gelu", "native", "npu.a2", True),
        ("varlen_fa_infer", "native", "npu.a2", False),
        ("varlen_fa_infer", None, "npu.a2", False),
        ("varlen_fa_infer", None, "npu.a5.950pr", True),
        ("native_swa_infer", None, "npu.a2", True),
        ("native_swa_infer", None, "npu.a5.950pr", False),
        ("native_swa_infer", "native", "npu.a5.950dt", False),
        ("gelu", "torch", "npu.a2", False),
        ("apply_penalties_temperature", "native", "npu.a2", True),
        ("store_lowrank", "native", "npu.a5.950pr", True),
    ],
)
def test_implementation_selection(monkeypatch, op, implementation, target, skipped):
    from mojo_opset.functions import _dispatch

    def unexpected_load(*args):
        raise AssertionError("Test selection must not import kernel wrappers")

    monkeypatch.setattr(_dispatch, "_load_kernel_binding", unexpected_load)
    if skipped:
        with pytest.raises(pytest.skip.Exception, match="[Nn]o provider"):
            check_implementation({op}, implementation, target)
    else:
        check_implementation({op}, implementation, target)
    assert _dispatch._load_kernel_binding is unexpected_load


def test_selection_config_errors_and_composite_requirements(monkeypatch):
    from mojo_opset.config import _config

    for selection in ({}, {"gelu": "native"}, {"gelu": "unknown"}):
        monkeypatch.setattr(_config, "_CONFIG", {"npu.a2": selection})
        with pytest.raises(LookupError):
            check_implementation({"gelu"}, None, "npu.a2")
    with pytest.raises(AssertionError, match="op IDs"):
        check_implementation({"typo"}, "native", "npu.a2")
    with pytest.raises(pytest.skip.Exception, match="gelu"):
        check_implementation({"varlen_fa_infer", "gelu"}, "native", "npu.a2")


@pytest.mark.parametrize(
    "implementation,target,dtype,dim,skipped",
    [
        ("native", "npu.a5.950pr", torch.bfloat16, 128, False),
        ("native", "npu.a5.950dt", torch.float32, 128, True),
        ("native", "npu.a5.950pr", torch.bfloat16, 96, True),
        ("triton", "npu.a5.950pr", torch.float32, 96, False),
    ],
)
def test_a5_native_swa_case_selection(implementation, target, dtype, dim, skipped):
    backend = (implementation, target, "npu")
    if skipped:
        with pytest.raises(pytest.skip.Exception, match="BF16 head_dim=128"):
            check_swa_case(backend, dtype=dtype, dim=dim)
    else:
        assert check_swa_case(backend, dtype=dtype, dim=dim) == implementation


@pytest.mark.parametrize("container", [tuple, list, dict])
def test_result_tree(container):
    def result(value):
        leaves = (torch.empty(0, 8, dtype=torch.int32), torch.tensor([value]))
        return dict(enumerate(leaves)) if container is dict else container(leaves)

    assert_close(result(0.0), result(0.0), rtol=0, atol=0)
    with pytest.raises(AssertionError, match=r"tensor\[1\]"):
        assert_close(result(0.0), result(1.0), rtol=0, atol=0)


@pytest.mark.parametrize("mismatch", [None, "output", "gradient"])
def test_training_accuracy(mismatch):
    def function(x, *, implementation):
        output = x.square()
        if implementation == "candidate":
            if mismatch == "output":
                output = output + 0.1
            elif mismatch == "gradient":
                output = output + x - x.detach()
        return output, None

    inputs = (torch.ones(2),)
    if mismatch is None:
        check_forward_backward(function, inputs, implementation="candidate")
    else:
        with pytest.raises(AssertionError, match="output" if mismatch == "output" else "grad"):
            check_forward_backward(function, inputs, implementation="candidate")
    assert not inputs[0].requires_grad and inputs[0].grad is None


def test_precision_tolerances_and_overrides():
    assert TOLERANCES[torch.float32] == (1e-4, 1e-4)
    assert TOLERANCES[torch.bfloat16] == (1e-2, 1e-2)
    assert TOLERANCES[torch.float16] == (1e-3, 1e-3)

    for dtype, delta in ((torch.float32, 2e-4), (torch.bfloat16, 3e-2), (torch.float16, 3e-3)):
        with pytest.raises(AssertionError):
            assert_close(torch.tensor([delta]), torch.zeros(1), dtype)

    actual, expected = torch.tensor([0.003]), torch.zeros(1)
    assert_close(actual, expected, torch.float32, rtol=1e-4, atol=5e-3)
    with pytest.raises(AssertionError):
        assert_close(actual, expected, torch.float32)
    assert TOLERANCES[torch.float32] == (1e-4, 1e-4)

    assert_close(torch.tensor([0.03]), torch.zeros(1), torch.bfloat16, atol=4e-2)
    assert_close(torch.tensor([1.015]), torch.ones(1), torch.float32, rtol=2e-2)
    with pytest.raises(AssertionError):
        assert_close(torch.tensor([0.015]), torch.zeros(1), torch.float32, rtol=2e-2)
    with pytest.raises(AssertionError, match="allowed=0.005"):
        assert_close(torch.tensor([0.006]), torch.zeros(1), torch.float32, rtol=1e-4, atol=5e-3)

    assert comparison_dtype((torch.ones(1), torch.ones(1, dtype=torch.bfloat16))) == torch.bfloat16
    assert comparison_dtype((torch.ones(1), torch.ones(1, dtype=torch.int64))) == torch.float32
    with pytest.raises(ValueError, match="floating-point"):
        comparison_dtype((torch.ones(1, dtype=torch.int64),))


def test_nonfinite_dtype_and_failure_diagnostics():
    with pytest.raises(AssertionError):
        assert_close(torch.tensor([float("nan")]), torch.tensor([float("nan")]), torch.float32)
    with pytest.raises(AssertionError):
        assert_close(torch.ones(1), torch.ones(1, dtype=torch.bfloat16), torch.bfloat16)
    assert_close(
        torch.tensor([float("inf"), -float("inf")]),
        torch.tensor([float("inf"), -float("inf")]),
        torch.float32,
    )
    for value in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(AssertionError, match="actual="):
            assert_close(torch.tensor(value), torch.tensor(0.0), torch.float32)

    with pytest.raises(AssertionError) as error:
        assert_close(torch.tensor([[1.0, 2.0, 3.0]]), torch.zeros(1, 3), torch.float32, name="grad_h", max_print=2)
    message = str(error.value)
    assert "grad_h(0, 0): actual=1.0, reference=0.0" in message
    assert "abs_error=1, allowed=0.0001" in message
    assert "grad_h(0, 1):" in message and "grad_h(0, 2):" not in message
    assert "Mismatched elements: 3 / 3" in message

    with pytest.raises(AssertionError, match="shape") as meta_error:
        assert_close(torch.ones(2), torch.ones(3), torch.float32, name="output")
    assert "actual=" not in str(meta_error.value)

    for max_print in (0, 1, 5):
        assert_close(torch.ones(1), torch.ones(1), torch.float32, max_print=max_print)
        with pytest.raises(AssertionError):
            assert_close(torch.ones(1), torch.zeros(1), torch.float32, max_print=max_print)


def test_bitwise_equality_contracts():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        with pytest.raises(AssertionError, match="bytes differ"):
            assert_bitwise_equal(torch.tensor([0.0], dtype=dtype), torch.tensor([-0.0], dtype=dtype))

    value = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
    assert_bitwise_equal(value, value.clone())
    other = torch.tensor([0x7FC00002], dtype=torch.int32).view(torch.float32)
    with pytest.raises(AssertionError, match="bytes differ"):
        assert_bitwise_equal(value, other)

    tree = {"result": (torch.tensor(1.0), torch.empty(0), torch.arange(12).reshape(3, 4).T), "state": None}
    expected = {"result": tuple(t.clone() for t in tree["result"]), "state": None}
    assert_bitwise_equal(tree, expected)

    for bad in (torch.ones(2), torch.ones(1, dtype=torch.float64)):
        with pytest.raises(AssertionError, match="shape/dtype"):
            assert_bitwise_equal(torch.ones(1), bad)
    with pytest.raises(AssertionError, match="structures"):
        assert_bitwise_equal((torch.ones(1),), [torch.ones(1)])


def test_repeatability_forward_backward_and_parameter_contracts():
    buffer = torch.zeros(2)
    with pytest.raises(AssertionError, match="forward.*bytes differ"):
        assert_repeatable(lambda: buffer.add_(1), (), backward=False)

    calls = []

    class ChangingBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            calls.append(grad.clone())
            return grad * len(calls)

    x = torch.ones(4, requires_grad=True)
    with pytest.raises(AssertionError, match="backward.*bytes differ"):
        assert_repeatable(ChangingBackward.apply, (x,))
    assert len(calls) == 2
    assert_bitwise_equal(calls[0], calls[1])
    assert x.grad is None

    module = torch.nn.Linear(4, 3)
    inp = torch.ones(2, 4, requires_grad=True)
    assert_repeatable(module, (inp,), parameters=tuple(module.parameters()))
    assert inp.grad is None and all(p.grad is None for p in module.parameters())

    with pytest.raises(ValueError, match="gradient targets"):
        assert_repeatable(lambda t: t + 1, (torch.ones(2),))
