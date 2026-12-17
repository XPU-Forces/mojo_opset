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
        ("npu_a2", "varlen_fa", "mojo_npu_native_a2", "varlen_fa_infer"),
        ("npu_a5", "swa", "mojo_npu_native_a5", "native_swa_infer"),
        ("npu_a5", "topk", "mojo_npu_native_a5", "topk_infer"),
    ]
)
def native_binding(request, monkeypatch):
    provider, op, namespace, symbol = request.param
    arch, *sku = provider.split("/")
    wrapper_path = f"{arch}_native." + (".".join(sku) + "." if sku else "") + op
    wrapper = importlib.import_module(f"mojo_opset.kernels.{wrapper_path}")
    ext = importlib.import_module(f"mojo_opset.kernels.{arch}_native._extension")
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
        swa._ops.cache_clear()
    ops = SimpleNamespace()
    monkeypatch.setattr(torch.ops, namespace, ops, raising=False)
    yield provider, namespace, symbol, wrapper, ext, package, ops
    if wrapper is swa:
        swa._ops.cache_clear()


def test_launcher_selection_caching_and_rebuild_diagnostics(native_binding, monkeypatch):
    provider, namespace, symbol, wrapper, ext, package, ops = native_binding
    qualname = f"{namespace}::{symbol}"

    def launch(*args):
        pass

    def load_for_op():
        if provider == "npu_a2":
            return ext.load_ops((symbol,))
        if wrapper is swa:
            return swa._ops((symbol,))
        return ext.load_ops(provider, namespace, (symbol,))

    module_name = "mojo_opset_lib." + provider.replace("/", ".") + "._native"
    monkeypatch.setitem(sys.modules, module_name, ModuleType("_native"))
    setattr(ops, symbol, SimpleNamespace(default=launch))
    monkeypatch.setattr(
        torch._C,
        "_dispatch_has_kernel_for_dispatch_key",
        lambda qn, key: qn == qualname and key == "PrivateUse1",
    )
    assert getattr(load_for_op(), symbol).default is launch

    for missing_module in (False, True):
        if wrapper is swa:
            swa._ops.cache_clear()
        if missing_module:
            monkeypatch.delattr(package, "_native", raising=False)
            monkeypatch.setitem(sys.modules, module_name, None)
        else:
            monkeypatch.setitem(sys.modules, module_name, ModuleType("_native"))
            monkeypatch.setattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", lambda qn, key: False)
        with pytest.raises(ImportError, match=f"build.sh --native {provider}"):
            load_for_op()

    if wrapper is swa:
        swa._ops.cache_clear()
    package_name = "mojo_opset_lib." + provider.replace("/", ".")
    monkeypatch.setitem(sys.modules, package_name, None)
    with pytest.raises(ImportError, match=re.escape(package_name + "._native")) as exc_info:
        load_for_op()
    assert f"bash build.sh --native {provider}" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, ImportError)


def test_swa_provider_resolution_and_sku_isolation(monkeypatch):
    real_a5_ops = torch.ops.mojo_npu_native_a5
    real_950pr_ops = torch.ops.mojo_npu_native_a5_950pr
    if "torch_npu" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
    monkeypatch.setattr(swa, "detect_target", lambda: SimpleNamespace(platform="npu", sku="950pr"))
    monkeypatch.setitem(sys.modules, "mojo_opset_lib.npu_a5._native", None)
    monkeypatch.setitem(sys.modules, "mojo_opset_lib.npu_a5.sku_950pr._native", ModuleType("_native"))
    for training in (False, True):
        swa._ops.cache_clear()
        symbols = ("swa_fwd", "swa_bwd") if training else ("native_swa_infer",)
        ops = SimpleNamespace(**{name: SimpleNamespace(default=lambda: None) for name in symbols})
        monkeypatch.setattr(torch.ops, "mojo_npu_native_a5_950pr", ops, raising=False)
        monkeypatch.setattr(
            torch._C,
            "_dispatch_has_kernel_for_dispatch_key",
            lambda qn, key, symbols=symbols: key == "PrivateUse1"
            and qn in {f"mojo_npu_native_a5_950pr::{s}" for s in symbols},
        )
        assert swa._ops(symbols) is ops

    swa._ops.cache_clear()
    monkeypatch.setattr(swa, "detect_target", lambda: SimpleNamespace(platform="npu", sku="950dt"))
    monkeypatch.setitem(sys.modules, "mojo_opset_lib.npu_a5._native", None)
    with pytest.raises(ImportError, match="cannot serve this runtime"):
        swa._ops()

    swa._ops.cache_clear()
    monkeypatch.setattr(swa, "detect_target", lambda: SimpleNamespace(platform="npu", sku="950pr"))
    for provider in ("npu_a5", "npu_a5.sku_950pr"):
        monkeypatch.setitem(sys.modules, f"mojo_opset_lib.{provider}._native", ModuleType("_native"))
    shared = SimpleNamespace(swa_fwd=SimpleNamespace(default=lambda: None))
    public = SimpleNamespace(
        swa_fwd=SimpleNamespace(default=lambda: None),
        swa_bwd=SimpleNamespace(default=lambda: None),
    )
    monkeypatch.setattr(torch.ops, "mojo_npu_native_a5", shared, raising=False)
    monkeypatch.setattr(torch.ops, "mojo_npu_native_a5_950pr", public, raising=False)
    monkeypatch.setattr(
        torch._C,
        "_dispatch_has_kernel_for_dispatch_key",
        lambda qn, key: key == "PrivateUse1"
        and qn in {
            "mojo_npu_native_a5::swa_fwd",
            "mojo_npu_native_a5_950pr::swa_fwd",
            "mojo_npu_native_a5_950pr::swa_bwd",
        },
    )
    try:
        assert swa._ops(("swa_fwd", "swa_bwd")) is public
    finally:
        swa._ops.cache_clear()

    # When only the public 950PR provider is available, the first call resolves
    # the provider via the Python fallback and rebinds the active op handles to
    # mojo_npu_native_a5_950pr so subsequent calls dispatch directly without
    # re-entering the Python fallback.
    monkeypatch.setattr(torch.ops, "mojo_npu_native_a5", real_a5_ops, raising=False)
    monkeypatch.setattr(torch.ops, "mojo_npu_native_a5_950pr", real_950pr_ops, raising=False)
    monkeypatch.setitem(sys.modules, "mojo_opset_lib.npu_a5._native", None)
    monkeypatch.setitem(sys.modules, "mojo_opset_lib.npu_a5.sku_950pr._native", ModuleType("_native"))
    monkeypatch.setattr(
        torch._C,
        "_dispatch_has_kernel_for_dispatch_key",
        lambda qn, key: key == "PrivateUse1"
        and qn in {
            "mojo_npu_native_a5_950pr::native_swa_infer",
            "mojo_npu_native_a5_950pr::swa_fwd",
            "mojo_npu_native_a5_950pr::swa_bwd",
        },
    )
    orig_ops = swa._ops
    counts = {"ops": 0, "fallback": 0, "infer": 0, "fwd": 0, "bwd": 0}

    def counting_ops(symbols=("native_swa_infer",)):
        counts["ops"] += 1
        return orig_ops(symbols)

    counting_ops.cache_clear = orig_ops.cache_clear
    monkeypatch.setattr(swa, "_ops", counting_ops)
    monkeypatch.setattr(
        swa,
        "_check_dispatch_device",
        lambda qualname, key, args, kwargs: counts.__setitem__("fallback", counts["fallback"] + 1),
    )
    cpu_lib = torch.library.Library("mojo_npu_native_a5_950pr", "IMPL", "CPU")
    cpu_lib.impl(
        "native_swa_infer",
        lambda q, k, v, cu_q, cu_k, is_causal, lw, gw, scale, interleave: (
            counts.__setitem__("infer", counts["infer"] + 1) or torch.zeros_like(q)
        ),
    )
    cpu_lib.impl(
        "swa_fwd",
        lambda q, k, v, cu_q, cu_k, is_causal, lw, gw, scale, interleave, out_f32: (
            counts.__setitem__("fwd", counts["fwd"] + 1)
            or (
                torch.zeros_like(q),
                q.new_zeros((q.shape[1], q.shape[0]), dtype=torch.float32),
                q.new_zeros(q.shape if out_f32 else (0,), dtype=torch.float32),
            )
        ),
    )
    cpu_lib.impl(
        "swa_bwd",
        lambda dout, q, k, v, out, lse, cu_q, cu_k, lw, interleave, gw, scale: (
            counts.__setitem__("bwd", counts["bwd"] + 1)
            or (torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v))
        ),
    )
    try:
        q = torch.zeros(16, 8, 128, dtype=torch.bfloat16)
        k = torch.zeros(16, 1, 128, dtype=torch.bfloat16)
        v = torch.zeros_like(k)
        cu_lens = torch.tensor([0, 16], dtype=torch.int32)

        swa.native_swa_infer_fwd(q, k, v, cu_lens, cu_lens, True, 15, 0, 128**-0.5, False)
        swa.native_swa_infer_fwd(q, k, v, cu_lens, cu_lens, True, 15, 0, 128**-0.5, False)
        assert counts["infer"] == 2
        assert counts["ops"] == 1
        assert counts["fallback"] == 1

        out, lse, _ = swa.swa_fwd(q, k, v, cu_lens, cu_lens, True, 15, 0, 128**-0.5, False)
        swa.swa_bwd(out, q, k, v, out, lse, cu_lens, cu_lens, True, 15, 0, 128**-0.5, False)
        out, lse, _ = swa.swa_fwd(q, k, v, cu_lens, cu_lens, True, 15, 0, 128**-0.5, False)
        swa.swa_bwd(out, q, k, v, out, lse, cu_lens, cu_lens, True, 15, 0, 128**-0.5, False)
        assert counts["fwd"] == 2 and counts["bwd"] == 2
        assert counts["ops"] == 2
        assert counts["fallback"] == 2
    finally:
        cpu_lib._destroy()
        swa._ops.cache_clear()


def test_public_native_lazy_bindings():
    before = set(sys.modules)
    fwd, bwd = load_impl("varlen_fa_infer", "native", target="npu.a2")
    assert fwd is not None and bwd is None
    for target in ("npu.a5", "npu.a5.950pr", "npu.a5.950dt"):
        assert load_impl("topk_infer", "native", target=target) == (topk.topk_infer_fwd, None)
    assert not any(name.startswith("mojo_opset_lib") for name in set(sys.modules) - before)
    with pytest.raises(LookupError):
        load_impl("varlen_fa_infer", "native", target="npu.a5")


@pytest.mark.parametrize(
    "dtype,sorted_val,indices_type,return_value",
    [
        (torch.bfloat16, False, torch.int32, True),
        (torch.bfloat16, False, torch.int32, False),
        (torch.float32, True, torch.int64, True),
        (torch.float32, False, torch.int32, False),
    ],
)
def test_topk_and_swa_fake_do_not_load_native_library(monkeypatch, dtype, sorted_val, indices_type, return_value):
    from mojo_opset.kernels.npu_a5_native import _extension as a5_ext

    monkeypatch.setattr(a5_ext, "load_ops", lambda *a, **kw: pytest.fail("fake execution attempted to load native library"))
    with FakeTensorMode():
        x = torch.empty(3, 640, dtype=dtype)
        end = torch.empty(3, dtype=torch.int32) if not sorted_val else None
        offset = torch.empty_like(end) if end is not None else None
        values, indices = topk.topk_infer_fwd(
            x, 3, sorted_val, end, indices_type, False, None, offset, -17, -1.0, return_value, True
        )
        assert indices.shape == (3, 3) and indices.device == x.device
        assert indices.dtype == indices_type
        assert indices.stride(0) * indices.element_size() == 32
        assert (values is not None) == return_value
        if values is not None:
            assert values.shape == indices.shape and values.dtype == x.dtype and values.device == x.device
            assert values.stride(0) * values.element_size() == 32

    monkeypatch.setattr(swa, "_ops", lambda *a, **kw: pytest.fail("fake execution loaded native library"))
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


def test_a2_legacy_abi_preserved_and_a5_extensions_rejected(monkeypatch):
    from mojo_opset import Target
    from mojo_opset import functions as F
    from mojo_opset.kernels.npu_a2_native import _extension as a2_ext
    from mojo_opset.utils import target as target_utils

    monkeypatch.setattr(target_utils, "_AUTO_TARGET", Target.parse("npu.a2"))
    monkeypatch.setattr(a2_ext, "load_ops", lambda *a, **kw: pytest.fail("fake execution loaded A2 native library"))
    with FakeTensorMode():
        q = torch.empty(17, 4, 128, dtype=torch.bfloat16, requires_grad=True)
        k = torch.empty(17, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        cos = torch.empty(17, 64, dtype=torch.float32)
        sin = torch.empty_like(cos)
        # 5-arg paired RoPE ABI on untouched A2 native still works end-to-end
        yq, yk = F.rope(q, k, cos, sin, unsqueeze_dim=1, implementation="native")
        dq, dk = torch.autograd.grad((yq, yk), (q, k), (torch.empty_like(yq), torch.empty_like(yk)))
        assert dq.shape == q.shape and dk.shape == k.shape
        # A5/Torch-only extensions cleanly raise NotImplementedError on untouched A2 providers
        with pytest.raises(NotImplementedError, match="A5 Triton and Torch"):
            F.rope(q, None, cos, sin, unsqueeze_dim=1, implementation="native")
        with pytest.raises(NotImplementedError, match="A5 Triton and Torch"):
            F.rope(q, k, cos, sin, unsqueeze_dim=1, inverse=True, implementation="native")

        # Verify supports_* guards across rope_infer / rms_norm / normalization without importing NPU Triton on pure-CPU runners
        legacy_stub = lambda *a, **kw: (lambda *xs: xs, lambda *xs: xs)
        for mod_name in ("position_embedding", "rms_norm", "normalization"):
            monkeypatch.setattr(importlib.import_module(f"mojo_opset.functions.{mod_name}"), "load_impl", legacy_stub)
        with pytest.raises(NotImplementedError, match="A5 Triton and Torch"):
            F.rope_infer(q.detach(), None, cos, sin, head_first=False)
        x = torch.empty(17, 128, dtype=torch.bfloat16, requires_grad=True)
        w = torch.empty(128, dtype=torch.float32, requires_grad=True)
        with pytest.raises(NotImplementedError, match="A5 Triton and Torch"):
            F.rms_norm(x, w, 1e-6, weight_bf16=True)
        with pytest.raises(NotImplementedError, match="A5 Triton and Torch"):
            F.rms_norm_infer(x.detach(), w.detach(), 1e-6, weight_bf16=True)
        with pytest.raises(NotImplementedError, match="A5 Triton and Torch"):
            F.residual_add_rms_norm_infer(x.detach(), x.detach(), w.detach(), 1e-6, weight_bf16=True)
