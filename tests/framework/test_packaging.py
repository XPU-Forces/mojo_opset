"""Packaging metadata, native build layout and wheel/editable distribution contracts."""

import email
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import zipfile

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from runpy import run_path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROVIDERS = tuple(json.loads((ROOT / "native/packaging.json").read_text()))
load_metadata = run_path(str(ROOT / "_packaging.py"))["load_metadata"]


@pytest.fixture
def metadata_root(tmp_path):
    (tmp_path / "packaging.json").write_text(
        json.dumps(
            {
                "name": "sample-operators",
                "version": "2.0",
                "description": "Test package",
                "requires_python": ">=3.10",
                "readme": "README.md",
                "urls": {},
                "dependencies": ["base-dependency>=1"],
                "optional_dependencies": {"npu": ["public-compiler>=3"], "dev": ["test-runner>=1"], "cpu": []},
            }
        )
    )
    return tmp_path


def test_metadata_overlay_precedence_and_group_replacement(metadata_root):
    base = load_metadata(metadata_root)
    overlay = metadata_root / "packaging_site.json"
    overlay.write_text(
        json.dumps({"name": "site-operators", "optional_dependencies": {"npu": ["site-compiler>=4"]}})
    )
    merged = load_metadata(metadata_root)
    assert base["name"] == "sample-operators" and merged["name"] == "site-operators"
    assert merged["version"] == base["version"]
    assert merged["optional_dependencies"]["npu"] == ["site-compiler>=4"]
    assert merged["optional_dependencies"]["dev"] == base["optional_dependencies"]["dev"]
    assert merged["dependencies"] == base["dependencies"]

    overlay.write_text(json.dumps({"dependencies": ["another-dependency>=1"], "optional_dependencies": {"npu": []}}))
    replaced = load_metadata(metadata_root)
    assert replaced["dependencies"] == ["another-dependency>=1"]
    assert replaced["optional_dependencies"]["npu"] == []
    overlay.unlink()
    assert load_metadata(metadata_root) == base

    (metadata_root / "packaging_z_site.json").write_text(
        json.dumps({"name": "site-operators", "optional_dependencies": {"dev": ["pytest>=8"]}})
    )
    (metadata_root / "packaging_a_base.json").write_text(
        json.dumps({"name": "base-operators", "optional_dependencies": {"npu": ["compiler>=3"]}})
    )
    (metadata_root / "native").mkdir()
    (metadata_root / "native/packaging_ignored.json").write_text('{"version": "9.0"}')
    (metadata_root / "other.json").write_text("not a packaging configuration")
    ordered = load_metadata(metadata_root)
    assert ordered["name"] == "site-operators"
    assert ordered["optional_dependencies"] == {
        **base["optional_dependencies"],
        "dev": ["pytest>=8"],
        "npu": ["compiler>=3"],
    }


def test_invalid_metadata_and_lib_pins_are_rejected(metadata_root):
    filename = "packaging_site.json"
    for contents in (
        "{",
        "[]",
        '{"version": "99.0"}',
        '{"unexpected": true}',
        '{"name": ""}',
        '{"dependencies": "one-package"}',
        '{"dependencies": [1]}',
        '{"optional_dependencies": []}',
        '{"optional_dependencies": {"npu": "one-package"}}',
        '{"urls": []}',
    ):
        (metadata_root / filename).write_text(contents)
        with pytest.raises(ValueError, match=filename):
            load_metadata(metadata_root)
    (metadata_root / filename).unlink()

    (metadata_root / "native").mkdir()
    helper = run_path(str(ROOT / "_packaging.py"))
    for contents in (
        "{",
        "[]",
        "{}",
        '{"npu_a2": 1}',
        '{"npu_a2": ""}',
        '{"../npu_a2": "1.0.0"}',
        '{"npu_a2": {"name": "npu-a2", "version": "1.0.0"}}',
        '{"npu_a5_950pr": "1.0.0", "npu_a5/sku_950pr": "2.0.0"}',
    ):
        (metadata_root / "native/packaging.json").write_text(contents)
        for build in (
            lambda: helper["setup_metadata"](metadata_root),
            lambda: helper["lib_setup_metadata"](metadata_root, "npu_a2"),
        ):
            with pytest.raises(ValueError, match="native/packaging.json"):
                build()


def test_lib_versions_drive_main_pins_without_changing_main_version(metadata_root):
    original = load_metadata(metadata_root)
    shutil.copy2(ROOT / "README.md", metadata_root / "README.md")
    (metadata_root / "native").mkdir()
    shutil.copy2(ROOT / "native/README.md", metadata_root / "native/README.md")
    versions = {"npu_first": "1.0.0rc2", "npu_second/sku_sample": "1.0.1"}
    (metadata_root / "native/packaging.json").write_text(json.dumps(versions))
    helper = run_path(str(ROOT / "_packaging.py"))
    main = helper["setup_metadata"](metadata_root)
    suffixes = {"npu_first": "npu-first", "npu_second/sku_sample": "npu-second-sample"}
    for provider, version in versions.items():
        lib = helper["lib_setup_metadata"](metadata_root, provider)
        assert lib["name"] == main["name"] + "-lib-" + suffixes[provider]
        assert lib["version"] == version and lib["install_requires"] == []
        assert f"{lib['name']}=={lib['version']}" in main["extras_require"]["npu"]
    assert main["version"] == original["version"]

    overlay = metadata_root / "native/packaging_site.json"
    overlay.write_text(json.dumps({"npu_site": "1.2.0", "npu_first": "1.0.0rc4"}))
    extended = helper["setup_metadata"](metadata_root)
    assert "sample-operators-lib-npu-site==1.2.0" in extended["extras_require"]["npu"]
    assert "sample-operators-lib-npu-first==1.0.0rc4" in extended["extras_require"]["npu"]
    assert "sample-operators-lib-npu-first==1.0.0rc2" not in extended["extras_require"]["npu"]
    overlay.write_text('{"npu_site": 0}')
    with pytest.raises(ValueError, match="native/packaging_site.json"):
        helper["setup_metadata"](metadata_root)
    overlay.unlink()
    assert helper["setup_metadata"](metadata_root) == main


# --- Native build layout and CMake contracts ---


def test_native_build_help_and_invalid_selection():
    script = ROOT / "native" / "build.sh"
    help_result = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert help_result.returncode == 0 and "npu_a5/sku_950pr swa" in help_result.stdout
    assert "npu_a2 varlen_fa" in help_result.stdout
    for args in (
        [],
        ["unknown"],
        ["npu_a2", "swa"],
        ["../npu_a5", "swa"],
        ["npu_a2", "../swa"],
        ["npu_a2", "rope_fwd,../rope_bwd"],
        ["npu_a2", "rope_fwd,,rope_bwd"],
        ["npu_a2", "all,rope_bwd"],
        ["npu_a2", "rope_fwd,missing"],
        ["npu_a2", "varlen_fa", "extra"],
        ["npu_a5/950pr", "swa"],
        ["npu_a5/sku_950dt", "swa"],
        ["npu_a5/sku_950pr/../sku_950dt", "swa"],
    ):
        result = subprocess.run(["bash", str(script), *args], capture_output=True, text=True)
        assert result.returncode == 2 and "Expected:" in result.stderr


@pytest.fixture
def mocked_native_build(tmp_path, monkeypatch):
    native = tmp_path / "native"
    (native / "cmake").mkdir(parents=True)
    (native / "cmake" / "npu.cmake").write_text("# NPU platform\n")
    script = native / "build.sh"
    shutil.copy2(ROOT / "native" / "build.sh", script)
    for provider, operator in (("npu_a2", "varlen_fa"), ("npu_a5/sku_950pr", "swa")):
        recipe = native / "src" / provider / operator / "CMakeLists.txt"
        recipe.parent.mkdir(parents=True)
        recipe.write_text("# operator recipe\n")
    commands = tmp_path / "bin"
    commands.mkdir()
    cmake = commands / "cmake"
    cmake.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$@"\n'
        'if [ "${MOJO_TEST_CMAKE_FAIL:-}" = configure ] && [ "$1" = -S ]; then exit 7; fi\n'
        'if [ "${MOJO_TEST_CMAKE_FAIL:-}" = build ] && [ "$1" = --build ]; then exit 8; fi\n'
        "exit 0\n"
    )
    cmake.chmod(0o755)
    (commands / "python").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", f"{commands}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path / "cann"))
    monkeypatch.delenv("MOJO_NATIVE_KEEP_BUILD", raising=False)
    monkeypatch.delenv("MOJO_TEST_CMAKE_FAIL", raising=False)
    previous = tmp_path / "build" / "native" / "npu_a5/sku_950pr" / "swa"
    previous.mkdir(parents=True)
    marker = previous / "existing-build"
    marker.write_text("preserve")
    return script, previous, marker


def test_native_build_selection_retention_and_non_npu_isolation(mocked_native_build, monkeypatch, tmp_path):
    script, previous, marker = mocked_native_build
    for selection in ([], ["all"], ["varlen_fa"]):
        result = subprocess.run(["bash", str(script), "npu_a2", *selection], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        operator = selection[0] if selection else "all"
        assert f"-DMOJO_NATIVE_OP={operator}" in result.stdout
        assert "-DMOJO_NATIVE_PROVIDER=npu_a2" in result.stdout

    (script.parent / "src/npu_a2/second").mkdir()
    (script.parent / "src/npu_a2/second/CMakeLists.txt").touch()
    subset = subprocess.run(["bash", str(script), "npu_a2", "varlen_fa,second"], capture_output=True, text=True)
    assert subset.returncode == 0 and "-DMOJO_NATIVE_OP=varlen_fa,second" in subset.stdout
    partial_wheel = subprocess.run(
        ["bash", str(ROOT / "build.sh"), "--native", "npu_a2", "--ops", "rope_fwd,rope_bwd", "--wheel"],
        capture_output=True, text=True,
    )
    assert partial_wheel.returncode == 2 and "complete provider" in partial_wheel.stderr

    # Successful builds clean up temporary directories unless MOJO_NATIVE_KEEP_BUILD=1.
    run_swa = lambda: subprocess.run(["bash", str(script), "npu_a5/sku_950pr", "swa"], capture_output=True, text=True)
    res = run_swa()
    assert res.returncode == 0 and list(previous.glob("build.*")) == [] and marker.read_text() == "preserve"

    monkeypatch.setenv("MOJO_NATIVE_KEEP_BUILD", "yes")
    bad_keep = run_swa()
    assert bad_keep.returncode == 2 and "MOJO_NATIVE_KEEP_BUILD must be 0 or 1" in bad_keep.stderr

    monkeypatch.setenv("MOJO_NATIVE_KEEP_BUILD", "1")
    kept = run_swa()
    assert kept.returncode == 0 and "Retained native build directory:" in kept.stderr
    assert len(list(previous.glob("build.*"))) == 1

    monkeypatch.setenv("MOJO_NATIVE_KEEP_BUILD", "0")
    for stage, exitcode in (("configure", 7), ("build", 8)):
        monkeypatch.setenv("MOJO_TEST_CMAKE_FAIL", stage)
        failed = run_swa()
        assert failed.returncode == exitcode and "Retained native build directory:" in failed.stderr
    monkeypatch.delenv("MOJO_TEST_CMAKE_FAIL")

    catlass = tmp_path / "catlass with spaces"
    monkeypatch.setenv("CATLASS_ROOT", str(catlass))
    monkeypatch.setenv("SOC_VERSION", "Ascend910B2")
    explicit = subprocess.run(["bash", str(script), "npu_a2"], capture_output=True, text=True)
    assert explicit.returncode == 0 and f"-DCATLASS_ROOT={catlass}\n" in explicit.stdout

    # Non-NPU provider builds must not source CANN or pass Ascend flags.
    native = script.parent
    recipe = native / "src" / "cpu_test" / "example" / "CMakeLists.txt"
    recipe.parent.mkdir(parents=True)
    recipe.write_text("# mock operator\n")
    (native / "cmake" / "cpu.cmake").write_text("# mock platform\n")
    guard = tmp_path / "guard.sh"
    guard.write_text('source() { echo "Unexpected vendor environment" >&2; return 99; }\n')
    monkeypatch.setenv("BASH_ENV", str(guard))
    non_npu = subprocess.run(["bash", str(script), "cpu_test"], capture_output=True, text=True)
    assert non_npu.returncode == 0, non_npu.stderr
    for option in ("ASCEND_CANN_PACKAGE_PATH", "SOC_VERSION", "CATLASS_ROOT"):
        assert f"-D{option}=" not in non_npu.stdout


@pytest.mark.skipif(
    shutil.which("cmake") is None or (shutil.which("c++") is None and shutil.which("g++") is None),
    reason="CMake and C++ compiler are required",
)
def test_cmake_configures_non_npu_provider(tmp_path, monkeypatch):
    provider = "cpu_test/sku_sample"
    native = tmp_path / "native"
    operator = native / "src" / provider / "example"
    operator.mkdir(parents=True)
    (native / "cmake").mkdir()
    shutil.copy2(ROOT / "native" / "CMakeLists.txt", native / "CMakeLists.txt")
    (native / "src" / provider / "bindings.cpp").write_text("// mock binding\n")
    (operator / "host.cpp").write_text("// mock host\n")
    (operator / "CMakeLists.txt").write_text("mojo_native_operator(example)\n")
    for name in ("other", "unrelated"):
        directory = operator.parent / name
        directory.mkdir()
        (directory / "host.cpp").write_text("// mock host\n")
        (directory / "CMakeLists.txt").write_text(f"mojo_native_operator({name})\n")
    (native / "cmake" / "cpu.cmake").write_text(
        'file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/includes.txt" '
        'CONTENT "$<TARGET_PROPERTY:_native,INCLUDE_DIRECTORIES>")\n'
    )
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    build = tmp_path / "build"
    # Reuse the CMake build directory across configurations to avoid repeating compiler and Torch probes.
    for ops, expected_recipes in (
        ("all", ["example", "other", "unrelated"]),
        ("other,example,other", ["example", "other"]),
    ):
        result = subprocess.run(
            [
                "cmake",
                "-S",
                str(native),
                "-B",
                str(build),
                f"-DMOJO_NATIVE_PROVIDER={provider}",
                f"-DMOJO_NATIVE_OP={ops}",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                f"-DPython3_EXECUTABLE={sys.executable}",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        sources = [Path(item["file"]) for item in json.loads((build / "compile_commands.json").read_text())]
        recipes = sorted(path.parent.name for path in sources if path.name == "host.cpp")
        assert recipes == expected_recipes
        assert json.loads((build / "_build_info.json").read_text())["operator"] == ops
        includes = (build / "includes.txt").read_text()
        assert str(native / "src" / provider) in includes
        assert "torch_npu" not in includes and "Ascend" not in includes
        assert (native / "mojo_opset_lib" / provider).is_dir()


# --- Public wheel, editable and release script contracts ---


def make_packaging_tree(dest: Path, *, overlays=()):
    pytest.importorskip("setuptools", minversion="64")
    pytest.importorskip("wheel")
    for name in ("setup.py", "pyproject.toml", "README.md", "_packaging.py", "packaging.json", "build.sh"):
        shutil.copy2(ROOT / name, dest / name)
    for src, rel in overlays:
        target_path = dest / rel
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target_path)
    for name in ("mojo_opset", "mojo_opset/config", "tests"):
        directory = dest / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "__init__.py").write_text("")
    (dest / "mojo_opset/config/npu_a5.yaml").write_text("npu.a5: {swa: triton}\n")
    (dest / "tests/ci").mkdir(exist_ok=True)
    (dest / "tests/ci/test_selection_public.yaml").write_text("common: []\noperators: {}\n")
    native_dir = dest / "native"
    native_dir.mkdir(exist_ok=True)
    for name in ("setup.py", "pyproject.toml", "README.md", "packaging.json"):
        shutil.copy2(ROOT / "native" / name, native_dir / name)
    for provider in _providers(dest):
        pkg_dir = native_dir / "mojo_opset_lib" / provider
        pkg_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "native/mojo_opset_lib" / provider / "__init__.py", pkg_dir / "__init__.py")
        src_dir = native_dir / "src" / provider
        src_dir.mkdir(parents=True, exist_ok=True)
        (src_dir / "bindings.cpp").write_text("// bindings fixture\n")
    if (ROOT / "native/src/npu_a5/dense_gemm/kernel").is_dir():
        (native_dir / "src/npu_a5/dense_gemm/kernel").mkdir(parents=True, exist_ok=True)
        include_dir = native_dir / "src/npu_a5/dense_gemm/include"
        include_dir.mkdir(parents=True, exist_ok=True)
        (include_dir / "fixture.h").write_text("// header fixture\n")
    return dest


def _providers(tree):
    versions = {}
    for path in sorted((tree / "native").glob("packaging*.json")):
        versions.update(json.loads(path.read_text()))
    return tuple(versions)


def _metadata(tree, provider=None):
    config = run_path(str(tree / "_packaging.py"))
    return config["lib_setup_metadata"](tree, provider) if provider else config["load_metadata"](tree)


def _env(provider=None):
    env = os.environ.copy()
    env.pop("MOJO_NATIVE_PROVIDER", None)
    if provider is not None:
        env["MOJO_NATIVE_PROVIDER"] = provider
    env.update(PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    return env


def _package(tree, command="bdist_wheel", provider=None, *, success=True):
    if success:
        # setuptools' bdist_wheel uses a non-atomic exists() + makedirs() check
        # for dist_dir; pre-create it before concurrent ThreadPoolExecutor calls.
        (tree / "dist").mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [sys.executable, "setup.py", command, "--dist-dir", str(tree / "dist")],
        cwd=tree / "native" if provider is not None else tree,
        env=_env(provider),
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result


def prebuilt_libraries(tree, provider):
    directory = tree / "native/mojo_opset_lib" / provider
    extension = "_native" + sysconfig.get_config_var("EXT_SUFFIX")
    libraries = ["libdevice_kernel.so"]
    notices = ["CATLASS_LICENSE.txt"] if provider == "npu_a2" else []
    if (tree / "native/src" / provider / "dense_gemm/kernel").is_dir():
        libraries.append("libmojo_dense_gemm.so")
        notices += ["DEEPGEMM_LICENSE.txt", "FMT_LICENSE.txt"]
    for name in [extension, *libraries]:
        (directory / name).write_bytes(b"prebuilt library fixture")
    for name in notices:
        (directory / name).write_text("Dependency license fixture\n")
    receipt = {
        "provider": provider,
        "operator": "all",
        "libraries": [extension, *libraries],
        "python_soabi": sysconfig.get_config_var("SOABI"),
        "platform": sysconfig.get_platform(),
        "notices": notices,
    }
    (directory / "_build_info.json").write_text(json.dumps(receipt))
    return {f"mojo_opset_lib/{provider}/{name}" for name in [extension, *libraries]}


def _wheel(tree, provider=None):
    name = _metadata(tree, provider)["name"].replace("-", "_")
    wheels = list((tree / "dist").glob(name + "-*.whl"))
    assert len(wheels) == 1, wheels
    return wheels[0]


def _read_metadata(wheel):
    with zipfile.ZipFile(wheel) as archive:
        return email.message_from_bytes(
            archive.read(next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA")))
        )


def assert_main_metadata(wheel, tree):
    from packaging.markers import Marker
    from packaging.requirements import Requirement

    metadata = _read_metadata(wheel)
    expected = _metadata(tree)
    assert metadata["Name"] == expected["name"]
    assert metadata["Version"] == expected["version"]
    assert metadata["Requires-Python"] == expected["requires_python"]
    extras = {group: {Requirement(value) for value in values} for group, values in expected["optional_dependencies"].items()}
    for provider in _providers(tree):
        version = _metadata(tree, provider)["version"]
        group = provider.split("_", 1)[0]
        extras.setdefault(group, set()).add(Requirement(f"{_metadata(tree, provider)['name']}=={version}"))
    assert set(metadata.get_all("Provides-Extra")) == set(extras)
    requirements = {Requirement(value) for value in metadata.get_all("Requires-Dist")}
    expected_requirements = {Requirement(value) for value in expected["dependencies"]}
    for group, dependencies in extras.items():
        for requirement in dependencies:
            dependency = Requirement(str(requirement))
            extra_marker = f'extra == "{group}"'
            dependency.marker = Marker(f"({dependency.marker}) and {extra_marker}" if dependency.marker else extra_marker)
            expected_requirements.add(dependency)
    assert requirements == expected_requirements


@pytest.fixture
def packaging_tree(tmp_path):
    return make_packaging_tree(tmp_path)


def test_main_wheel_pure_python_and_native_source_independence(packaging_tree):
    for provider in _providers(packaging_tree):
        prebuilt_libraries(packaging_tree, provider)
    for legacy in ("mojo_opset/_C/npu_a2", "mojo_opset/_native/npu_a2"):
        directory = packaging_tree / legacy
        directory.mkdir(parents=True)
        (directory / "__init__.py").write_text("")
        (directory / "_native.so").write_bytes(b"old binary")
    (packaging_tree / "mojo_opset/stray.so").write_bytes(b"incidental binary")

    versions = {p.name: p.read_bytes() for p in (packaging_tree / "native").glob("packaging*.json")}
    shutil.rmtree(packaging_tree / "native")
    (packaging_tree / "native").mkdir()
    for name, contents in versions.items():
        (packaging_tree / "native" / name).write_bytes(contents)

    _package(packaging_tree, "bdist_wheel")
    shutil.copy2(ROOT / "native/README.md", packaging_tree / "native/README.md")
    wheel = _wheel(packaging_tree)
    assert wheel.name.endswith("-py3-none-any.whl")
    assert_main_metadata(wheel, packaging_tree)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert "mojo_opset/config/npu_a5.yaml" in names
        assert not any(
            n.endswith(".so")
            or n.startswith(("native/", "tests/", "mojo_opset_lib/", "mojo_opset/_C/", "mojo_opset/_native/"))
            for n in names
        )
        assert not any(n == "_packaging.py" or (n.startswith("packaging") and n.endswith(".json")) for n in names)


def test_provider_wheels_validation_and_offline_resolution(packaging_tree, tmp_path):
    # Invalid provider & sdist rejections.
    bad_providers = ("", "all", ",".join(PROVIDERS), "npu_a9", "../npu_a2")
    with ThreadPoolExecutor(max_workers=len(bad_providers) + 1) as pool:
        bad_futs = [pool.submit(_package, packaging_tree, provider=p, success=False) for p in bad_providers]
        sdist_fut = pool.submit(_package, packaging_tree, "sdist", None, success=False)
        for fut in bad_futs:
            res = fut.result()
            assert "MOJO_NATIVE_PROVIDER" in res.stdout + res.stderr
        sdist_res = sdist_fut.result()
    assert "sdist is unsupported" in (sdist_res.stdout + sdist_res.stderr)

    # Incomplete/incompatible receipt & library checks.
    a2_dir = packaging_tree / "native/mojo_opset_lib/npu_a2"
    missing_receipt = _package(packaging_tree, provider="npu_a2", success=False)
    assert "native/build.sh" in (missing_receipt.stdout + missing_receipt.stderr)
    prebuilt_libraries(packaging_tree, "npu_a2")
    (a2_dir / "libdevice_kernel.so").unlink()
    assert "native/build.sh" in _package(packaging_tree, provider="npu_a2", success=False).stderr
    prebuilt_libraries(packaging_tree, "npu_a2")
    receipt = json.loads((a2_dir / "_build_info.json").read_text())
    receipt["operator"] = "rope_fwd,rope_bwd"
    (a2_dir / "_build_info.json").write_text(json.dumps(receipt))
    assert "native/build.sh" in _package(packaging_tree, provider="npu_a2", success=False).stderr
    receipt["operator"] = "all"
    receipt["python_soabi"] = "incorrect"
    (a2_dir / "_build_info.json").write_text(json.dumps(receipt))
    assert "native/build.sh" in _package(packaging_tree, provider="npu_a2", success=False).stderr

    prebuilt_libraries(packaging_tree, "npu_a5")
    (packaging_tree / "native/mojo_opset_lib/npu_a5/libmojo_dense_gemm.so").unlink()
    res_a5 = _package(packaging_tree, provider="npu_a5", success=False)
    assert "Missing or stale native libraries" in res_a5.stdout + res_a5.stderr

    # Build valid main + provider wheels with offline dependency fixtures and resolve in a venv.
    config_path = packaging_tree / "packaging.json"
    cfg = json.loads(config_path.read_text())
    cfg.update(version="2.0", dependencies=["base-fixture>=1"], optional_dependencies={"npu": ["compiler-fixture>=3"]})
    config_path.write_text(json.dumps(cfg))
    providers = _providers(packaging_tree)
    for path in (packaging_tree / "native").glob("packaging*.json"):
        declared = json.loads(path.read_text())
        path.write_text(
            json.dumps({provider: f"1.{idx}.0" for idx, provider in enumerate(providers) if provider in declared})
        )

    expected_so = {p: prebuilt_libraries(packaging_tree, p) for p in providers}
    with ThreadPoolExecutor(max_workers=len(providers) + 1) as pool:
        futs = [pool.submit(_package, packaging_tree)] + [
            pool.submit(_package, packaging_tree, provider=p) for p in providers
        ]
        for fut in futs:
            fut.result()
    installed_files = set()
    for provider in providers:
        wheel = _wheel(packaging_tree, provider)
        metadata = _read_metadata(wheel)
        assert metadata["Name"] == _metadata(packaging_tree, provider)["name"]
        assert not metadata.get_all("Requires-Dist") and "-none-any.whl" not in wheel.name
        with zipfile.ZipFile(wheel) as archive:
            names = set(archive.namelist())
            assert not (installed_files & names)
            installed_files.update(names)
            assert {n for n in names if n.endswith(".so")} == expected_so[provider]
            assert f"mojo_opset_lib/{provider}/_build_info.json" in names

    for dep_name, dep_ver in (("base-fixture", "1.0"), ("compiler-fixture", "3.0")):
        norm = dep_name.replace("-", "_")
        info = f"{norm}-{dep_ver}.dist-info"
        files = {
            f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {dep_name}\nVersion: {dep_ver}\n",
            f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        }
        files[f"{info}/RECORD"] = "".join(f"{n},,\n" for n in [*files, f"{info}/RECORD"])
        with zipfile.ZipFile(packaging_tree / "dist" / f"{norm}-{dep_ver}-py3-none-any.whl", "w") as archive:
            for n, content in files.items():
                archive.writestr(n, content)

    venv = tmp_path / "resolved-venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True, capture_output=True)
    python = str(venv / "bin/python")
    pip = [sys.executable, "-m", "pip", "--python", python]
    main_meta = _metadata(packaging_tree)
    install = subprocess.run(
        [*pip, "install", "--no-index", "--find-links", str(packaging_tree / "dist"), f"{main_meta['name']}[npu]=={main_meta['version']}"],
        env=_env(),
        capture_output=True,
        text=True,
    )
    assert install.returncode == 0, install.stdout + install.stderr
    expected_versions = {m["name"]: m["version"] for m in [main_meta, *[_metadata(packaging_tree, p) for p in providers]]}
    check_script = (
        "import importlib.metadata as m, importlib.util as u, sys; import mojo_opset; "
        "assert not any(n.startswith('mojo_opset_lib') for n in sys.modules); "
        f"assert all(m.version(n) == v for n, v in {expected_versions!r}.items()); "
        + "; ".join(f"assert u.find_spec('mojo_opset_lib.{p.replace('/', '.')}._native')" for p in providers)
    )
    verified = subprocess.run([python, "-I", "-c", check_script], cwd=tmp_path.parent, capture_output=True, text=True)
    assert verified.returncode == 0, verified.stdout + verified.stderr

    removed = "npu_a5" if "npu_a5" in providers else providers[0]
    uninstall = subprocess.run([*pip, "uninstall", "-y", _metadata(packaging_tree, removed)["name"]], env=_env(), capture_output=True, text=True)
    assert uninstall.returncode == 0, uninstall.stdout + uninstall.stderr
    remaining_script = "import importlib.util as u; import mojo_opset; " + "; ".join(
        f"assert u.find_spec('mojo_opset_lib.{p.replace('/', '.')}._native')" for p in providers if p != removed
    )
    assert subprocess.run([python, "-I", "-c", remaining_script], cwd=tmp_path.parent, capture_output=True, text=True).returncode == 0


def test_editable_installs_and_release_script(packaging_tree, tmp_path):
    # Editable installs find binaries built later.
    installed = tmp_path / "editable-site"
    installed.mkdir()
    script = ["import importlib.util, pathlib, site", f"site.addsitedir({str(installed)!r})", "import mojo_opset"]
    targets = (None, *_providers(packaging_tree))
    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        for fut in [pool.submit(_package, packaging_tree, "editable_wheel", p) for p in targets]:
            fut.result()
    for provider in targets:
        with zipfile.ZipFile(_wheel(packaging_tree, provider)) as archive:
            archive.extractall(installed)
        if provider:
            prebuilt_libraries(packaging_tree, provider)
            pkg = "mojo_opset_lib." + provider.replace("/", ".")
            expected = packaging_tree / "native/mojo_opset_lib" / provider
            script += [
                f"p = importlib.util.find_spec({pkg + '._native'!r})",
                f"assert pathlib.Path(p.origin).parent.resolve() == pathlib.Path({str(expected)!r}).resolve()",
            ]
    shutil.rmtree(packaging_tree / "dist")
    editable_res = subprocess.run([sys.executable, "-I", "-S", "-c", "\n".join(script)], cwd=tmp_path.parent, capture_output=True, text=True)
    assert editable_res.returncode == 0, editable_res.stdout + editable_res.stderr

    # Prepare release_tree with mocked native/build.sh.
    for provider in _providers(packaging_tree):
        artifacts = packaging_tree / "native/mojo_opset_lib" / provider
        shutil.copytree(artifacts, packaging_tree / "prebuilt-fixtures" / provider, dirs_exist_ok=True)
        for path in artifacts.iterdir():
            if path.is_file() and path.name != "__init__.py":
                path.unlink()
    (packaging_tree / "native/build.sh").write_text(
        "#!/usr/bin/env bash\nset -eu\n"
        'printf "%s\\n" "$@" >> native-build-calls\n'
        'test "${MOJO_TEST_BUILD_FAILURE:-}" != "$1"\n'
        'cp -R "prebuilt-fixtures/$1/." "native/mojo_opset_lib/$1/"\n'
    )

    def run_release(*args, failure="", extra_env=None):
        return subprocess.run(
            ["bash", str(packaging_tree / "build.sh"), *args],
            cwd=packaging_tree.parent,
            env={**_env(), "MOJO_TEST_BUILD_FAILURE": failure, **(extra_env or {})},
            capture_output=True,
            text=True,
        )

    # Release entry builds only the requested distribution.
    for provider in (None, "npu_a2"):
        shutil.rmtree(packaging_tree / "dist", ignore_errors=True)
        (packaging_tree / "native-build-calls").unlink(missing_ok=True)
        args = ["--native", provider, "--wheel"] if provider else ["--wheel"]
        rel = run_release(*args)
        assert rel.returncode == 0, rel.stdout + rel.stderr
        assert list((packaging_tree / "dist").glob("*.whl")) == [_wheel(packaging_tree, provider)]

    # Existing dist/ artifacts are preserved and compile/provider/CLI errors propagate.
    previous = packaging_tree / "dist/previous.whl"
    previous.write_bytes(b"preserve release")
    preserved = run_release("--native", "npu_a2", "--wheel")
    assert preserved.returncode != 0 and "dist/ already contains release artifacts" in preserved.stderr
    assert previous.read_bytes() == b"preserve release"

    shutil.rmtree(packaging_tree / "dist")
    assert run_release("npu_a2", "--wheel").returncode != 0
    assert run_release("--native", "all", "--wheel").returncode != 0
    assert run_release("--native", "npu_a2", "--dist", "npu_a2", "--wheel").returncode != 0
    assert run_release("--native", "npu_a2", "--dist", "npu_a2", "--ops", "rope_fwd").returncode != 0
    assert run_release("--native", "npu_a2", "--wheel", failure="npu_a2").returncode != 0

    # Development builds (no --wheel): default installs editable main package; --native installs editable lib without touching dist/.
    # Build a disposable --without-pip venv and expose a `python` wrapper delegating `-m pip` to host pip --python.
    dev_venv = tmp_path / "dev-venv"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(dev_venv)], check=True, capture_output=True)
    shim_dir = tmp_path / "dev-shim"
    shim_dir.mkdir()
    shim_py = shim_dir / "python"
    shim_py.write_text(
        "#!/usr/bin/env bash\n"
        f'if [ "${{1:-}}" = "-m" ] && [ "${{2:-}}" = "pip" ]; then shift 2; exec "{sys.executable}" -m pip --python "{dev_venv / "bin/python"}" "$@"; fi\n'
        f'exec "{dev_venv / "bin/python"}" "$@"\n'
    )
    shim_py.chmod(0o755)
    dist = packaging_tree / "dist"
    dist.mkdir()
    marker = dist / "previous.whl"
    marker.write_bytes(b"preserve wheel")
    dev_env = {"PATH": str(shim_dir) + os.pathsep + os.environ["PATH"]}
    py_dev_res = run_release(extra_env=dev_env)
    assert py_dev_res.returncode == 0, py_dev_res.stdout + py_dev_res.stderr
    assert marker.read_bytes() == b"preserve wheel" and list(dist.iterdir()) == [marker]
    dev_res = run_release("--native", "npu_a2", extra_env=dev_env)
    assert dev_res.returncode == 0, dev_res.stdout + dev_res.stderr
    assert marker.read_bytes() == b"preserve wheel" and list(dist.iterdir()) == [marker]
    spec_check = subprocess.run(
        [str(dev_venv / "bin/python"), "-I", "-c", "import importlib.util as u; assert u.find_spec('mojo_opset_lib.npu_a2._native')"],
        cwd=tmp_path.parent,
        capture_output=True,
        text=True,
    )
    assert spec_check.returncode == 0, spec_check.stdout + spec_check.stderr
