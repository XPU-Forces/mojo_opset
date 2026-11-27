"""Lazy native library binding, SKU selection and FakeTensor isolation for public operators."""

import importlib
import re
import sys

from types import ModuleType
from types import SimpleNamespace

import pytest
import torch

from torch._subclasses.fake_tensor import FakeTensorMode

from mojo_opset.functions._dispatch import load_impl
from mojo_opset.kernels.npu_a5_native import swa
from mojo_opset.kernels.npu_a5_native import topk


@pytest.fixture(
    params=[
        ("npu_a2", "varlen_fa", "launch_varlen_fa"),
        ("npu_a5", "swa", "launch_swa"),
        ("npu_a5", "topk", "topk_forward"),
    ]
)
def native_binding(request, monkeypatch):
    provider, op, symbol = request.param
    arch, *sku = provider.split("/")
    wrapper_path = f"{arch}_native." + (".".join(sku) + "." if sku else "") + op
    wrapper = importlib.import_module(f"mojo_opset.kernels.{wrapper_path}")
    package_name = "mojo_opset_lib." + provider.replace("/", ".")
    components = package_name.split(".")
    for length in range(1, len(components) + 1):
        name = ".".join(components[:length])
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.delitem(sys.modules, package_name + "._native", raising=False)
    if "torch_npu" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
    if wrapper is swa:
        monkeypatch.setitem(sys.modules, "mojo_opset_lib.npu_a5.sku_950pr", None)
        monkeypatch.delitem(sys.modules, "mojo_opset_lib.npu_a5.sku_950pr._native", raising=False)
    ops = SimpleNamespace()
    if arch == "npu_a5":
        monkeypatch.setattr(torch.ops, "mojo_native_a5", ops, raising=False)
    wrapper._launcher.cache_clear()
    yield provider, symbol, wrapper, package, ops
    wrapper._launcher.cache_clear()


def test_launcher_selection_caching_and_rebuild_diagnostics(native_binding, monkeypatch):
    provider, symbol, wrapper, package, ops = native_binding

    def launch(*args):
        pass

    extension = SimpleNamespace(**{symbol: launch})
    monkeypatch.setattr(package, "_native", extension, raising=False)
    if provider == "npu_a5":
        monkeypatch.setitem(sys.modules, "mojo_opset_lib.npu_a5._native", ModuleType("_native"))
        setattr(ops, symbol, SimpleNamespace(default=launch))
        monkeypatch.setattr(extension, symbol, None)
    assert wrapper._launcher() is launch
    monkeypatch.setattr(extension, symbol, None)
    if provider == "npu_a5":
        setattr(ops, symbol, None)
    assert wrapper._launcher() is launch

    for missing_module in (False, True):
        wrapper._launcher.cache_clear()
        if missing_module:
            monkeypatch.delattr(package, "_native", raising=False)
            monkeypatch.setitem(sys.modules, "mojo_opset_lib." + provider.replace("/", ".") + "._native", None)
        else:
            monkeypatch.setattr(package, "_native", SimpleNamespace(), raising=False)
            if provider == "npu_a5":
                monkeypatch.setitem(sys.modules, "mojo_opset_lib.npu_a5._native", ModuleType("_native"))
        with pytest.raises(ImportError, match=f"build.sh {provider}"):
            wrapper._launcher()

    wrapper._launcher.cache_clear()
    package_name = "mojo_opset_lib." + provider.replace("/", ".")
    monkeypatch.setitem(sys.modules, package_name, None)
    with pytest.raises(ImportError, match=re.escape(package_name + "._native")) as exc_info:
        wrapper._launcher()
    assert f"bash build.sh {provider}" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, ImportError)


def test_swa_provider_resolution_and_sku_isolation(monkeypatch):
    if "torch_npu" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
    monkeypatch.setattr(swa, "detect_target", lambda: SimpleNamespace(platform="npu", sku="950pr"))
    monkeypatch.setitem(sys.modules, "mojo_opset_lib.npu_a5._native", None)
    monkeypatch.setitem(sys.modules, "mojo_opset_lib.npu_a5.sku_950pr._native", ModuleType("_native"))
    for training in (False, True):
        symbols = ("launch_swa_training", "launch_swa_backward") if training else ("launch_swa",)
        ops = SimpleNamespace(**{name: SimpleNamespace(default=lambda: None) for name in symbols})
        monkeypatch.setattr(torch.ops, "mojo_native_a5_950pr", ops, raising=False)
        assert swa._ops(symbols) is ops

    monkeypatch.setattr(swa, "detect_target", lambda: SimpleNamespace(platform="npu", sku="950dt"))
    monkeypatch.setitem(sys.modules, "mojo_opset_lib.npu_a5._native", None)
    with pytest.raises(ImportError, match="cannot serve this runtime"):
        swa._ops()

    monkeypatch.setattr(swa, "detect_target", lambda: SimpleNamespace(platform="npu", sku="950pr"))
    for provider in ("npu_a5", "npu_a5.sku_950pr"):
        monkeypatch.setitem(sys.modules, f"mojo_opset_lib.{provider}._native", ModuleType("_native"))
    shared = SimpleNamespace(launch_swa_training=SimpleNamespace(default=lambda: None))
    public = SimpleNamespace(
        launch_swa_training=SimpleNamespace(default=lambda: None),
        launch_swa_backward=SimpleNamespace(default=lambda: None),
    )
    monkeypatch.setattr(torch.ops, "mojo_native_a5", shared, raising=False)
    monkeypatch.setattr(torch.ops, "mojo_native_a5_950pr", public, raising=False)
    swa._training_launchers.cache_clear()
    try:
        assert swa._training_launchers() == (public.launch_swa_training.default, public.launch_swa_backward.default)
    finally:
        swa._training_launchers.cache_clear()


def test_public_native_lazy_bindings():
    before = set(sys.modules)
    fwd, bwd = load_impl("varlen_fa_infer", "native", target="npu.a2")
    assert fwd is not None and bwd is None
    for target in ("npu.a5", "npu.a5.950pr", "npu.a5.950dt"):
        assert load_impl("topk_infer", "native", target=target) == (topk.topk_infer_fwd, None)
    assert not any(name.startswith("mojo_opset_lib") for name in set(sys.modules) - before)
    with pytest.raises(LookupError):
        load_impl("varlen_fa_infer", "native", target="npu.a5")


@pytest.mark.parametrize("dtype,return_value", [(torch.bfloat16, True), (torch.bfloat16, False), (torch.float32, True)])
def test_topk_and_swa_fake_do_not_load_native_library(monkeypatch, dtype, return_value):
    monkeypatch.setattr(topk, "_launcher", lambda: pytest.fail("fake execution attempted to load native library"))
    with FakeTensorMode():
        x = torch.empty(3, 640, dtype=dtype)
        end = torch.empty(3, dtype=torch.int32) if dtype == torch.bfloat16 else None
        offset = torch.empty_like(end) if end is not None else None
        values, indices = topk.topk_infer_fwd(x, 3, end, False, None, offset, -17, -1.0, return_value, True)
        assert indices.shape == (3, 3) and indices.device == x.device
        assert indices.dtype == (torch.int64 if dtype == torch.float32 else torch.int32)
        assert indices.stride(0) * indices.element_size() == 32
        assert (values is not None) == return_value
        if values is not None:
            assert values.shape == indices.shape and values.dtype == x.dtype and values.device == x.device
            assert values.stride(0) * values.element_size() == 32

    monkeypatch.setattr(swa, "_training_launchers", lambda: pytest.fail("fake execution loaded native library"))
    with FakeTensorMode():
        q = torch.empty(16, 8, 128, dtype=torch.bfloat16)
        k = torch.empty(16, 1, 128, dtype=torch.bfloat16)
        v = torch.empty_like(k)
        cu_lens = torch.empty(2, dtype=torch.int32)
        grads = swa._swa_bwd_op(
            torch.empty_like(q), q, k, v, torch.empty_like(q), torch.empty(8, 16), cu_lens, cu_lens, 15, False, 0, 128**-0.5
        )
        assert len(grads) == 3 and [g.shape for g in grads] == [q.shape, k.shape, v.shape]
        assert all(g.dtype == torch.bfloat16 for g in grads)
