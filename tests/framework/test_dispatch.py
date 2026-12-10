import subprocess
import sys

from types import SimpleNamespace

import pytest

from mojo_opset import Target
from mojo_opset import config
from mojo_opset import preload
from mojo_opset.config import _config
from mojo_opset.functions import _dispatch as loader
from mojo_opset.functions._dispatch import load_impl
from mojo_opset.functions._dispatch import resolve_implementation


def test_package_import_provider_declarations_and_preload_are_lazy():
    packages = sorted(set(loader._PROVIDERS.values()) | {"mojo_opset.kernels.torch"})
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import importlib
import os
import sys
import torch

os.environ["MOJO_OPS_CONFIG_PATH"] = "/nonexistent/mojo-config.yaml"

def unexpected_probe(*args, **kwargs):
    raise AssertionError("Mojo import or reference preparation queried a device")

torch.cuda.get_device_name = unexpected_probe
for name in ("npu", "mlu"):
    backend = getattr(torch, name, None)
    if backend is not None:
        backend.is_available = unexpected_probe
        backend.get_device_name = unexpected_probe

import mojo_opset
from mojo_opset.functions import _dispatch as loader
from mojo_opset.utils import target
from mojo_opset.config import _config

assert target._AUTO_TARGET is None
assert target.get_platform.cache_info().misses == 0
assert not loader._BINDINGS
assert _config._CONFIG is None
assert not hasattr(mojo_opset.config, "preload")
assert not hasattr(mojo_opset, "prepare")
assert not hasattr(mojo_opset.config, "prepare")
assert not hasattr(loader, "resolve")
assert not any(name.startswith("mojo_opset.kernels.") for name in sys.modules)

packages = {packages!r}
providers = [importlib.import_module(name) for name in packages]
assert all(isinstance(provider.OPS, dict) for provider in providers)
assert not any(
    name.startswith(package + ".") and name != package + "._private"
    for package in packages
    for name in sys.modules
)

mojo_opset.preload("silu", implementation="torch")
assert loader._BINDINGS
assert "mojo_opset.kernels.torch.silu" in sys.modules
assert "mojo_opset.kernels.torch.gelu" not in sys.modules
assert target._AUTO_TARGET is None
assert target.get_platform.cache_info().misses == 0
assert _config._CONFIG is None
""",
        ],
        check=True,
    )


def test_unknown_or_unregistered_target_errors_and_explicit_override():
    with pytest.raises(LookupError, match="implementation='unknown'"):
        load_impl("silu", "unknown", target="npu.a2")
    with pytest.raises(LookupError, match="no exact binding"):
        load_impl("silu", "triton", target="npu.unknown")

    forward, backward = load_impl("silu", "torch", target="npu.a2")
    assert forward.__module__ == "mojo_opset.kernels.torch.silu"
    assert backward.__module__ == "mojo_opset.kernels.torch.silu"


@pytest.fixture
def bindings(monkeypatch):
    monkeypatch.setattr(_config, "_CONFIG", {"npu.a2": {"silu": "triton"}})
    monkeypatch.setattr(loader, "_BINDINGS", {})
    loaded = {}

    def load(*key):
        binding = (lambda x: x, None)
        loaded[key] = binding
        return binding

    monkeypatch.setattr(loader, "_load_kernel_binding", load)
    return loaded


def test_hot_dispatch_skips_resolution_and_provider_lookup(monkeypatch, bindings):
    binding = loader.load_impl("silu", target="npu.a2")

    def unexpected(*args):
        raise AssertionError("Hot dispatch must not resolve configuration or providers")

    monkeypatch.setattr(loader, "resolve_implementation", unexpected)
    monkeypatch.setattr(loader, "_provider_package", unexpected)
    for _ in range(3):
        assert loader.load_impl(" SILU ", target="npu.a2") is binding
    with pytest.raises(RuntimeError, match="no backward wrapper"):
        loader.load_impl("silu", target="npu.a2", require_backward=True)
    assert len(bindings) == 1


@pytest.mark.parametrize("update", ["configure", "reload"])
def test_config_update_invalidates_selections_but_reuses_wrappers(bindings, tmp_path, update):
    original = loader.load_impl("silu", target="npu.a2")
    old_cache = loader._DISPATCH_STATE[1]
    if update == "configure":
        config.configure({"npu.a2": {"silu": "torch"}})
    else:
        path = tmp_path / "config.yaml"
        path.write_text("npu.a2:\n  silu: torch\n")
        config.reload_config(str(path))
    replacement = loader.load_impl("silu", target="npu.a2")
    assert replacement is not original
    assert loader._DISPATCH_STATE[1] is not old_cache
    config.configure({"npu.a2": {"silu": "triton"}})
    assert loader.load_impl("silu", target="npu.a2") is original
    assert len(bindings) == 2


def test_failed_updates_and_removed_entries_preserve_cache_integrity(bindings, tmp_path):
    original = loader.load_impl("silu", target="npu.a2")
    state = loader._DISPATCH_STATE
    with pytest.raises(ValueError):
        config.configure({})
    with pytest.raises(FileNotFoundError):
        config.reload_config(str(tmp_path / "missing.yaml"))
    assert loader.load_impl("silu", target="npu.a2") is original
    assert loader._DISPATCH_STATE is state

    config.configure({"npu.a2": {}})
    with pytest.raises(LookupError, match="No implementation configured"):
        loader.load_impl("silu", target="npu.a2")
    assert len(bindings) == 1


def test_selection_key_separates_target_op_and_explicit_implementation(bindings):
    config.configure({"npu.a2": {"silu": "triton", "gelu": "triton"}, "npu.a2.910b4": {"silu": "torch_npu"}})
    common = loader.load_impl("silu", target="npu.a2")
    sku = loader.load_impl("silu", target="npu.a2.910b4")
    explicit = loader.load_impl("silu", "triton", target="npu.a2.910b4")
    other_op = loader.load_impl("gelu", target="npu.a2")
    assert len({id(binding) for binding in (common, sku, explicit, other_op)}) == 4
    assert loader.load_impl("silu", target="npu.a2.910b4") is sku
    assert loader.load_impl("silu", "triton", target="npu.a2.910b4") is explicit


def test_inflight_old_selection_cannot_poison_new_cache(monkeypatch, bindings):
    resolve = loader.resolve_implementation
    new_bindings = []

    def change_config(op, target, snapshot):
        monkeypatch.setattr(loader, "resolve_implementation", resolve)
        config.configure({"npu.a2": {"silu": "torch"}})
        new_bindings.append(loader.load_impl(op, target=target))
        return resolve(op, target, snapshot)

    monkeypatch.setattr(loader, "resolve_implementation", change_config)
    old_binding = loader.load_impl("silu", target="npu.a2")
    assert old_binding is not new_bindings[0]
    assert loader.load_impl("silu", target="npu.a2") is new_bindings[0]


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("has_backward", [False, True])
def test_backward_requirement_is_checked_on_every_load(monkeypatch, cached, has_backward):
    calls = []
    binding = (lambda x: x, (lambda grad, x: grad) if has_backward else None)

    def load(*key):
        calls.append(key)
        return binding

    monkeypatch.setattr(loader, "_load_kernel_binding", load)
    monkeypatch.setattr(loader, "_BINDINGS", {})
    if cached:
        preload("rms_norm", implementation="torch")
    if has_backward:
        assert loader.load_impl("rms_norm", "torch", require_backward=True) is binding
    else:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="rms_norm.*no backward wrapper"):
                loader.load_impl("rms_norm", "torch", require_backward=True)
    assert loader.load_impl("rms_norm", "torch") is binding
    assert calls == [("mojo_opset.kernels.torch", None, "rms_norm")]


def test_reference_bindings_share_one_target_independent_entry(monkeypatch):
    calls = []
    binding = (lambda x: x, None)

    def fail(*args, **kwargs):
        raise AssertionError("Explicit reference must not detect a target or read configuration")

    monkeypatch.setattr(loader, "detect_target", fail)
    monkeypatch.setattr(loader, "resolve_implementation", fail)
    monkeypatch.setattr(loader, "_load_kernel_binding", lambda *key: (calls.append(key), binding)[1])
    monkeypatch.setattr(loader, "_BINDINGS", {})
    for target in (None, "npu.a2", "npu.a5.950pr"):
        assert loader.load_impl("silu", " TORCH ", target=target) is binding
    assert calls == [("mojo_opset.kernels.torch", None, "silu")]

    monkeypatch.undo()
    previous = config.get_config()
    calls = []
    monkeypatch.setattr(loader, "_load_kernel_binding", lambda *key: (calls.append(key), binding)[1])
    monkeypatch.setattr(loader, "_BINDINGS", {})
    try:
        config.configure({"npu.a2": {"silu": "torch"}, "npu.a5": {"silu": "torch"}})
        assert loader.load_impl("silu", target="npu.a2.910b4") is binding
        assert loader.load_impl("silu", target="npu.a5.950pr") is binding
        with pytest.raises(LookupError, match="No implementation configured"):
            loader.load_impl("silu", target="ilu.generic")
        assert calls == [("mojo_opset.kernels.torch", None, "silu")]
    finally:
        config.configure(previous)


@pytest.mark.parametrize(
    "target,package",
    [
        ("npu.a2", "npu_a2_triton"),
        ("npu.a2.910b4", "npu_a2_triton"),
        ("npu.a5", "npu_a5_triton"),
        ("npu.a5.950pr", "npu_a5_triton"),
        ("npu.a5.950dt", "npu_a5_triton"),
    ],
)
def test_exact_provider_routing(monkeypatch, target, package):
    calls = []
    binding = (lambda x: x, None)
    monkeypatch.setattr(loader, "_BINDINGS", {})
    monkeypatch.setattr(loader, "_load_kernel_binding", lambda *key: (calls.append(key), binding)[1])
    assert resolve_implementation("silu", Target.parse(target)) == "triton"
    assert loader.load_impl("silu", target=target) is binding
    assert loader.load_impl("silu", target=target) is binding
    assert calls == [(f"mojo_opset.kernels.{package}", target, "silu")]


def test_provider_module_paths_and_sku_override_isolation(monkeypatch):
    declarations = SimpleNamespace(
        OPS={"silu": "silu"},
        OVERRIDES={
            None: {"silu": "wrong"},
            "npu.a5.950pr": {"silu": "sku_950pr.silu"},
            "npu.a5.950dt": {"silu": "sku_950dt.silu"},
        },
    )
    forward, backward = lambda x: x, lambda dy, x: dy
    module = SimpleNamespace(silu_fwd=forward, silu_bwd=backward)
    for selected_target, expected_path in (
        (None, "silu"),
        ("npu.a5", "silu"),
        ("npu.a5.950pr", "sku_950pr.silu"),
        ("npu.a5.950dt", "sku_950dt.silu"),
        ("npu.a5.shared", "silu"),
    ):
        imports = []
        monkeypatch.setattr(
            loader,
            "import_module",
            lambda name: (imports.append(name), declarations if name == "provider" else module)[1],
        )
        assert loader._load_kernel_binding("provider", selected_target, "silu") == (forward, backward)
        assert imports == ["provider", f"provider.{expected_path}"]

    missing_decl = SimpleNamespace(OPS={"silu": "silu"}, OVERRIDES={"npu.a5.950pr": {"silu": "sku_950pr.missing"}})
    imports = []

    def fail_sku(name):
        imports.append(name)
        if name == "provider":
            return missing_decl
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(loader, "import_module", fail_sku)
    with pytest.raises(ModuleNotFoundError, match="sku_950pr.missing"):
        loader._load_kernel_binding("provider", "npu.a5.950pr", "silu")
    assert imports == ["provider", "provider.sku_950pr.missing"]
