"""Public API signature invariants and declared accuracy test coverage."""

from inspect import isfunction
from inspect import signature

import pytest
import torch

import mojo_opset

from mojo_opset import functions
from mojo_opset import modules
from mojo_opset.kernels.torch import OPS


def test_public_functions_and_modules_do_not_accept_target():
    for name in functions.__all__:
        assert "target" not in signature(getattr(functions, name)).parameters
    for name in modules.__all__:
        assert "target" not in signature(getattr(modules, name)).parameters
    with pytest.raises(TypeError, match="target"):
        functions.gelu(torch.ones(2), target="npu.a2")
    with pytest.raises(TypeError, match="target"):
        modules.GELU(target="npu.a2")


def test_exports_and_module_delegation(monkeypatch):
    assert "functions" in mojo_opset.__all__
    assert len(functions.__all__) == len(set(functions.__all__))
    assert all(isfunction(getattr(functions, name)) for name in functions.__all__)
    assert callable(functions.flex_attention_v2)

    calls = []

    def fake_silu(x, **kwargs):
        calls.append(kwargs)
        return x

    monkeypatch.setattr("mojo_opset.modules.activation.functions.silu", fake_silu)
    module = modules.SiLU(implementation="torch")
    x = torch.randn(2)
    assert module(x) is x
    assert calls == [{"implementation": "torch"}]


def test_declared_accuracy_coverage(collected_suite_metadata):
    covered = set()
    exported = {
        f"{ns}.{name}"
        for ns, module in (("functions", functions), ("modules", modules))
        for name in module.__all__
    }
    for item in collected_suite_metadata:
        if item["suite"] not in ("functions", "modules", "distributed") or item["reference"]:
            continue
        markers = item["api"]
        assert markers, f"{item['nodeid']}: missing api mark"
        for marker in markers:
            names = set(marker["names"])
            ops = set(
                marker["ops"]
                if marker["ops"] is not None
                else (name.removeprefix("functions.") for name in names)
            )
            assert names and names <= exported, (item["nodeid"], names)
            assert ops and ops <= OPS.keys(), (item["nodeid"], ops)
            if item["accuracy"]:
                covered.update(names)
    assert covered == exported, exported - covered
