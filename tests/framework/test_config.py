"""Configuration loading, reload atomicity, SKU inheritance and packaged YAML consistency."""

import ast
import zipfile

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from threading import Barrier

import pytest
import torch

from mojo_opset import Target
from mojo_opset import config
from mojo_opset import functions
from mojo_opset import preload
from mojo_opset.config import _config
from mojo_opset.functions import _dispatch
from mojo_opset.functions._dispatch import resolve_implementation


@pytest.fixture
def saved_config():
    previous = config.get_config()
    yield previous
    config.configure(previous)


def test_packaged_config_supports_zip_resources(monkeypatch, tmp_path):
    archive_path = tmp_path / "configs.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("npu_a2.yaml", "npu.a2:\n  silu: triton\n")
        archive.writestr("npu_a5.yml", "npu.a5:\n  gelu: triton\n")
        archive.writestr("ignored.txt", "not a config")
        archive.writestr("directory.yaml/", "")
    monkeypatch.delenv("MOJO_OPS_CONFIG_PATH", raising=False)
    with zipfile.ZipFile(archive_path) as archive:
        monkeypatch.setattr(_config, "files", lambda package: zipfile.Path(archive))
        assert _config._load_config() == {
            "npu.a2": {"silu": "triton"},
            "npu.a5": {"gelu": "triton"},
        }


def test_lazy_environment_directory_merge_and_reload(saved_config, monkeypatch, tmp_path):
    monkeypatch.setattr(_config, "_CONFIG", None)
    first = tmp_path / "first.yaml"
    second_dir = tmp_path / "conf_dir"
    second_dir.mkdir()
    first.write_text("npu.a2:\n  silu: triton\n")
    (second_dir / "cpu.yaml").write_text("cpu.generic:\n  silu: torch\n")
    (second_dir / "npu.yaml").write_text("npu.a2:\n  silu: torch_npu\n")

    monkeypatch.setenv("MOJO_OPS_CONFIG_PATH", str(first))
    snapshot = _config._get_config_snapshot()
    monkeypatch.setenv("MOJO_OPS_CONFIG_PATH", str(second_dir))
    assert _config._get_config_snapshot() is snapshot
    assert resolve_implementation("silu", Target("npu", "a2")) == "triton"

    config.reload_config()
    assert resolve_implementation("silu", Target("npu", "a2")) == "torch_npu"
    assert config.get_config()["cpu.generic"] == {"silu": "torch"}
    assert snapshot["npu.a2"]["silu"] == "triton"


def test_failed_initialization_can_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(_config, "_CONFIG", None)
    path = tmp_path / "config.yaml"
    monkeypatch.setenv("MOJO_OPS_CONFIG_PATH", str(path))
    with pytest.raises(FileNotFoundError):
        config.get_config()
    assert _config._CONFIG is None
    path.write_text("npu.a2:\n  silu: triton\n")
    assert config.get_config()["npu.a2"]["silu"] == "triton"
    assert "npu.a5" in config.get_config()


def test_explicit_selection_and_cold_capture_contracts(monkeypatch):
    monkeypatch.setattr(_config, "_CONFIG", None)

    def unexpected_load(*args, **kwargs):
        raise AssertionError("Configuration files should not be loaded")

    monkeypatch.setattr(_config, "_load_config", unexpected_load)
    monkeypatch.setattr(_dispatch, "resolve_implementation", unexpected_load)
    binding = (lambda x: x, None)
    monkeypatch.setattr(_dispatch, "_BINDINGS", {})
    monkeypatch.setattr(_dispatch, "_load_kernel_binding", lambda *args: binding)
    assert _dispatch.load_impl(" SILU ", " TRITON ", target="npu.a2") is binding
    assert _config._CONFIG is None

    monkeypatch.undo()
    monkeypatch.setattr(_config, "_CONFIG", None)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match="preload"):
        resolve_implementation("silu", Target("npu", "a2"))
    assert _config._CONFIG is None
    config.configure({"npu.a2": {"silu": "torch_npu"}})
    assert resolve_implementation("silu", Target("npu", "a2")) == "torch_npu"


def test_concurrent_initialization_loads_once(monkeypatch):
    monkeypatch.setattr(_config, "_CONFIG", None)
    calls = []
    barrier = Barrier(4)

    def load():
        calls.append(True)
        return {"npu.a2": {"silu": "triton"}}

    def read(_):
        barrier.wait(timeout=10)
        return _config._get_config_snapshot()

    monkeypatch.setattr(_config, "_load_config", load)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(read, range(4)))
    assert len(calls) == 1
    assert all(result is results[0] for result in results)


def test_snapshot_isolation_and_atomic_rejection_of_invalid_inputs(saved_config, tmp_path):
    incoming = {"cpu.generic": {"silu": "torch"}}
    config.configure(incoming)
    incoming["cpu.generic"]["silu"] = "changed"
    snapshot = config.get_config()
    snapshot["cpu.generic"].clear()
    assert config.get_config() == {"cpu.generic": {"silu": "torch"}}

    config.configure(saved_config)
    for invalid in (
        {},
        {"npu.a2": []},
        {"npu": {"silu": "triton"}},
        {"npu.a2": {"silu": ""}},
        {"npu.a2..b4": {}},
        {"npu.a2": {}, " NPU.A2 ": {}},
        {"npu.a2": {"silu": "triton", " SILU ": "torch_npu"}},
    ):
        with pytest.raises(ValueError):
            config.configure(invalid)
        assert config.get_config() == saved_config

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="contains no YAML files"):
        config.reload_config(str(empty_dir))
    assert config.get_config() == saved_config

    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    for name in ("first.yaml", "second.yml"):
        (dup_dir / name).write_text("npu.a2:\n  silu: triton\n")
    with pytest.raises(ValueError, match="Duplicate configuration"):
        config.reload_config(str(dup_dir))
    assert config.get_config() == saved_config

    for idx, text in enumerate(
        (
            "npu.a5:\n  native_swa_infer: native\n  native_swa_infer: triton\n",
            "npu.a5:\n  silu: triton\nnpu.a5:\n  gelu: triton\n",
            "npu.a5:\n  silu: triton\n  SILU: torch_npu\n",
        )
    ):
        path = tmp_path / f"duplicate_{idx}.yaml"
        path.write_text(text)
        with pytest.raises(ValueError, match="Duplicate"):
            config.reload_config(str(path))
        assert config.get_config() == saved_config

    with pytest.raises(ValueError, match="at least one"):
        preload()


def test_sku_inheritance_and_external_override_reset(saved_config, monkeypatch, tmp_path):
    declarations = {"npu.a2": {"silu": "triton", "gelu": "triton"}, "npu.a2.910b4": {"gelu": "torch_npu"}}
    config.configure(declarations)
    assert resolve_implementation("gelu", Target("npu", "a2", "910b4")) == "torch_npu"
    assert resolve_implementation("silu", Target("npu", "a2", "910b4")) == "triton"
    assert resolve_implementation("gelu", Target("npu", "a2", "910b2")) == "triton"
    with pytest.raises(LookupError):
        resolve_implementation("gelu", Target("npu", "a5", "950pr"))
    assert config.get_config() == declarations

    monkeypatch.delenv("MOJO_OPS_CONFIG_PATH", raising=False)
    defaults = _config._load_config()
    first, second = tmp_path / "first.yaml", tmp_path / "second.yaml"
    first.write_text("npu.a5:\n  silu: torch_npu\nnpu.a5.950pr:\n  native_swa_infer: native\n")
    second.write_text("npu.a2:\n  gelu: torch_npu\n")
    config.reload_config(str(first))
    selected = config.get_config()
    assert selected["npu.a2"] == defaults["npu.a2"]
    assert selected["npu.a5"] == {**defaults["npu.a5"], "silu": "torch_npu"}
    assert resolve_implementation("native_swa_infer", Target.parse("npu.a5.950pr")) == "native"
    assert resolve_implementation("silu", Target.parse("npu.a5.950pr")) == "torch_npu"
    config.reload_config(str(second))
    assert config.get_config() == {**defaults, "npu.a2": {**defaults["npu.a2"], "gelu": "torch_npu"}}
    config.reload_config()
    assert config.get_config() == defaults


def test_group_gemm_override_pairs_group_gemm_wgrad(saved_config, tmp_path):
    config.configure({"npu.a5": {"group_gemm": "native"}})
    assert resolve_implementation("group_gemm", Target("npu", "a5")) == "native"
    assert resolve_implementation("group_gemm_wgrad", Target("npu", "a5")) == "native"

    config.configure({"npu.a5": {"group_gemm": "native", "group_gemm_wgrad": "triton"}})
    assert resolve_implementation("group_gemm", Target("npu", "a5")) == "native"
    assert resolve_implementation("group_gemm_wgrad", Target("npu", "a5")) == "triton"

    override_yaml = tmp_path / "group_gemm_override.yaml"
    override_yaml.write_text("npu.a5:\n  group_gemm: native\n")
    config.reload_config(str(override_yaml))
    assert resolve_implementation("group_gemm", Target("npu", "a5")) == "native"
    assert resolve_implementation("group_gemm_wgrad", Target("npu", "a5")) == "native"


@lru_cache(maxsize=None)
def _wrapper_names(package, module):
    path = Path(import_module(package).__file__).parent.joinpath(*module.split(".")).with_suffix(".py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Assign):
            if (isinstance(node.value, ast.Name) and node.value.id in names) or isinstance(node.value, ast.Call):
                names.update(target.id for target in node.targets if isinstance(target, ast.Name))
    return names


def test_packaged_defaults_and_provider_declarations_are_consistent():
    reference = import_module("mojo_opset.kernels.torch")
    packages = set(_dispatch._PROVIDERS.values()) | {"mojo_opset.kernels.torch"}
    for package in sorted(packages):
        provider = import_module(package)
        for declarations in (provider.OPS, *getattr(provider, "OVERRIDES", {}).values()):
            assert declarations.keys() <= reference.OPS.keys(), (package, declarations.keys() - reference.OPS.keys())
            assert declarations.keys() <= set(functions.__all__), package
            for op_id, module in declarations.items():
                assert f"{op_id}_fwd" in _wrapper_names(package, module), (package, op_id)

    defaults = _config._load_directory(Path(_config.__file__).parent)
    for target_key, operations in defaults.items():
        target = Target.parse(target_key)
        for op_id, implementation in operations.items():
            assert op_id in functions.__all__, (target_key, op_id)
            package = (
                "mojo_opset.kernels.torch"
                if implementation == "torch"
                else _dispatch._provider_package(target, implementation)
            )
            provider = import_module(package)
            declarations = {**provider.OPS, **getattr(provider, "OVERRIDES", {}).get(target_key, {})}
            assert op_id in declarations, (target_key, op_id, implementation)

    for (target_key, implementation), package in _dispatch._PROVIDERS.items():
        if implementation == "triton":
            assert import_module(package).OPS.keys() <= defaults.get(target_key, {}).keys(), target_key
