"""Compilation entry contracts and fullgraph operator capture."""

import pytest
import torch

from mojo_opset import Target
from mojo_opset import config
from mojo_opset import functions
from mojo_opset import preload
from mojo_opset.functions import _dispatch as loader
from mojo_opset.utils import target
from tests._checks import assert_close
from tests._compile import compile_fullgraph


@pytest.fixture(autouse=True)
def isolated_dynamo():
    torch._dynamo.reset()
    try:
        yield
    finally:
        torch._dynamo.reset()


def _operation(x):
    return x.sin() * 2 + 1


def test_public_compile_entry_and_vendor_stub_bypass(monkeypatch):
    public_compile = torch.compile
    vendor_entry = (public_compile.__module__, public_compile.__name__) == ("torch._xpu_adaptor", "torch_compile")
    calls = []

    def compile_spy(function, **kwargs):
        calls.append(kwargs)
        if vendor_entry:
            return torch._dynamo.optimize(kwargs["backend"], nopython=kwargs["fullgraph"])(function)
        return public_compile(function, **kwargs)

    monkeypatch.setattr(torch, "compile", compile_spy)
    compiled = compile_fullgraph(_operation)
    x = torch.randn(7, requires_grad=True)
    result = compiled(x)
    assert_close(result, _operation(x))
    assert_close(torch.autograd.grad(result.sum(), x)[0], 2 * x.cos())
    assert len(calls) == 1 and calls[0]["fullgraph"] is True

    # Known vendor eager stubs must bypass the placeholder and capture a real Dynamo graph.
    def vendor_stub(*args, **kwargs):
        pytest.fail("The known vendor eager stub must not be called")

    vendor_stub.__module__, vendor_stub.__name__ = "torch._xpu_adaptor", "torch_compile"
    monkeypatch.setattr(torch, "compile", vendor_stub)
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    sample = torch.randn(7)
    cached = compile_fullgraph(_operation, backend=backend)
    for _ in range(3):
        assert_close(cached(sample), _operation(sample))
    assert len(graphs) == 1
    assert any(node.op == "call_method" and node.target == "sin" for node in graphs[0].graph.nodes)


@pytest.mark.parametrize(
    "module,name",
    [("unknown_vendor", "torch_compile"), ("torch._xpu_adaptor", "unknown_compile")],
)
def test_unrecognized_eager_entry_is_rejected(monkeypatch, module, name):
    calls = []

    def eager_stub(function, **kwargs):
        calls.append(function)
        return function

    eager_stub.__module__, eager_stub.__name__ = module, name
    monkeypatch.setattr(torch, "compile", eager_stub)
    compiled = compile_fullgraph(_operation)
    with pytest.raises(AssertionError, match="did not capture a graph"):
        compiled(torch.randn(7))
    assert calls == [_operation]


def test_compile_errors_and_graph_breaks_propagate(monkeypatch):
    for failure, error_type in (
        ("backend", torch._dynamo.exc.BackendCompilerFailed),
        ("runtime", RuntimeError),
    ):
        calls = []

        def backend(graph, inputs, mode=failure, seen=calls):
            seen.append(graph)
            if mode == "backend":
                raise RuntimeError("backend failure")
            return lambda *args: (_ for _ in ()).throw(RuntimeError("runtime failure"))

        torch._dynamo.reset()
        compiled = compile_fullgraph(_operation, backend=backend)
        with pytest.raises(error_type, match=f"{failure} failure"):
            compiled(torch.randn(7))
        assert len(calls) == 1

    error = ValueError("public compile entry rejected the request")
    monkeypatch.setattr(torch, "compile", lambda *args, **kwargs: (_ for _ in ()).throw(error))
    with pytest.raises(ValueError) as caught:
        compile_fullgraph(_operation)
    assert caught.value is error

    monkeypatch.undo()

    def graph_breaking_operation(x):
        value = x.sin()
        torch._dynamo.graph_break()
        return value * 2

    compiled = compile_fullgraph(graph_breaking_operation, backend="eager")
    with pytest.raises(torch._dynamo.exc.Unsupported):
        compiled(torch.randn(7))


@pytest.mark.parametrize("explicit", [False, True])
def test_preloaded_function_fullgraph_forward_backward(monkeypatch, explicit):
    selected_target = Target(platform="cpu", arch="generic", sku="test") if explicit else "cpu.generic"
    monkeypatch.setattr(target, "_AUTO_TARGET", Target.parse(selected_target))
    previous = config.get_config()
    try:
        config.configure({"cpu.generic": {"silu": "torch"}})
        preload("silu", target=selected_target)

        def run(x):
            return functions.silu(x, implementation="torch" if explicit else None)

        compiled = compile_fullgraph(run)
        x = torch.randn(7, 13, requires_grad=True)
        y = compiled(x)
        actual = torch.autograd.grad(y.sum(), x)[0]
        reference_x = x.detach().requires_grad_(True)
        expected = torch.nn.functional.silu(reference_x)
        assert_close(y, expected)
        assert_close(actual, torch.autograd.grad(expected.sum(), reference_x)[0])
    finally:
        config.configure(previous)


def test_config_change_recompiles_and_old_backward_keeps_binding(monkeypatch):
    monkeypatch.setattr(target, "_AUTO_TARGET", Target("cpu", "generic"))
    previous = config.get_config()
    monkeypatch.setitem(loader._PROVIDERS, ("cpu.generic", "test"), "test_provider")
    monkeypatch.setitem(
        loader._BINDINGS,
        ("test_provider", "cpu.generic", "silu"),
        (lambda x: x * 2, lambda grad, x: grad * 2),
    )
    preload("silu", implementation="torch")
    compiled = compile_fullgraph(functions.silu)
    try:
        config.configure({"cpu.generic": {"silu": "test"}})
        preload("silu")
        x = torch.randn(5, requires_grad=True)
        old_output = compiled(x)
        config.configure({"cpu.generic": {"silu": "torch"}})
        new_output = compiled(x)
        assert_close(new_output, torch.nn.functional.silu(x))
        assert_close(old_output, 2 * x)
        assert_close(torch.autograd.grad(old_output.sum(), x)[0], torch.full_like(x, 2))
    finally:
        config.configure(previous)


def test_automatic_target_preloaded_and_cold_capture_rejected(monkeypatch):
    key = ("mojo_opset.kernels.torch", None, "silu")
    monkeypatch.delitem(loader._BINDINGS, key, raising=False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match="preload"):
        loader.load_impl("silu", "torch")
    monkeypatch.undo()

    previous = config.get_config()
    calls = []
    monkeypatch.delenv("MOJO_TARGET", raising=False)
    monkeypatch.setattr(target, "_AUTO_TARGET", None)
    monkeypatch.setattr(target, "get_platform", lambda: "npu")
    monkeypatch.setattr(target, "_detect_npu_target", lambda: (calls.append(True), Target("npu", "a2"))[1])
    try:
        config.configure({"npu.a2": {"silu": "torch"}})
        preload("silu")
        compiled = compile_fullgraph(functions.silu)
        x = torch.randn(5, requires_grad=True)
        actual = compiled(x)
        assert_close(actual, torch.nn.functional.silu(x))
        torch.autograd.grad(actual.sum(), x)
        assert len(calls) == 1
    finally:
        config.configure(previous)
