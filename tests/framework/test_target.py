from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import torch

from mojo_opset import Target
from mojo_opset import config
from mojo_opset import functions
from mojo_opset import modules
from mojo_opset.utils import target
from tests._checks import assert_close


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Ascend910B2", "a2.910b2"),
        ("Ascend910B4", "a2.910b4"),
        ("Ascend910B2C", "a2.910b2c"),
        ("Ascend910B", "a2"),
        ("Ascend950", "a5"),
        ("Ascend950PR", "a5.950pr"),
        ("Ascend950DT", "a5.950dt"),
    ],
)
def test_npu_target_uses_torch_runtime(monkeypatch, name, expected):
    monkeypatch.delenv("MOJO_ASCEND_ARCH", raising=False)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda: name), raising=False)
    assert target._detect_npu_target() == Target.parse(f"npu.{expected}")


def test_npu_target_override_and_unknown_device_diagnostics(monkeypatch):
    monkeypatch.delenv("MOJO_ASCEND_ARCH", raising=False)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda: "Ascend910C"), raising=False)
    with pytest.raises(RuntimeError, match="MOJO_ASCEND_ARCH"):
        target._detect_npu_target()

    monkeypatch.setenv("MOJO_ASCEND_ARCH", "a5")
    monkeypatch.setattr(torch, "npu", None, raising=False)
    assert target._detect_npu_target() == Target(platform="npu", arch="a5")
    monkeypatch.setenv("MOJO_ASCEND_ARCH", "unknown")
    with pytest.raises(ValueError, match="MOJO_ASCEND_ARCH"):
        target._detect_npu_target()


def test_reference_and_removed_env_do_not_query_or_override_target(monkeypatch):
    def fail():
        raise AssertionError("reference must not detect hardware")

    monkeypatch.setattr(target, "_detect_npu_target", fail)
    monkeypatch.setenv("MOJO_TARGET", "npu.unknown")
    x = torch.randn(5)
    for impl in ("torch", " TORCH "):
        assert_close(functions.silu(x, implementation=impl), torch.nn.functional.silu(x))

    monkeypatch.setattr(target, "_AUTO_TARGET", Target("npu", "a2"))
    monkeypatch.setenv("MOJO_TARGET", "npu.a5")
    assert target.detect_target() == Target("npu", "a2")
    assert target.detect_target(" NPU.A2 ") == Target("npu", "a2")


def test_target_fields_roundtrip_immutability_and_validation():
    selected = Target(platform=" NPU ", arch=" A5 ", sku=" 950PR ")
    assert (selected.platform, selected.arch, selected.sku) == ("npu", "a5", "950pr")
    assert selected.arch_key == "npu.a5"
    assert str(selected) == selected.key == "npu.a5.950pr"
    assert Target.parse(str(selected)) == selected
    assert Target.parse(selected) is selected
    assert {selected: True}[Target("npu", "a5", "950pr")]
    with pytest.raises(FrozenInstanceError):
        selected.sku = "950dt"

    no_sku = Target(platform="npu", arch="a2")
    assert no_sku.sku == "" and no_sku.key == no_sku.arch_key == "npu.a2"
    assert Target("npu", "a2", " ") == no_sku

    for invalid in (None, 1, "", "npu", "npu..a2", "npu.a2.", "npu.a2.910b4.extra", "npu.a2/910b4", "npu.a 2"):
        with pytest.raises(ValueError):
            Target.parse(invalid)
    for fields in ((None, "a2", ""), ("npu", "", ""), ("npu", "a2", None), ("npu", "a2", "910b4.bad")):
        with pytest.raises(ValueError):
            Target(*fields)


def test_functions_and_modules_use_the_process_default_target(monkeypatch):
    previous = config.get_config()
    try:
        config.configure({"cpu.generic": {"gelu": "torch"}})
        monkeypatch.setattr(target, "_AUTO_TARGET", Target(platform="cpu", arch="generic", sku="test"))
        x = torch.randn(5, requires_grad=True)
        actual = modules.GELU()(x)
        expected = functions.gelu(x)
        assert_close(actual, expected)
        assert_close(torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0])
    finally:
        config.configure(previous)
