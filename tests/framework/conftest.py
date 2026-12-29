import json
import os
import subprocess
import sys

from pathlib import Path

import pytest

from mojo_opset.functions import _dispatch as loader

ROOT = Path(__file__).resolve().parents[2]
_SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", "build", "dist", "test-results"}


def tracked_entries(root: Path) -> dict[str, str]:
    """Read tracked files from Git, CI manifest, or an exported source tree."""
    manifest = root / ".codebase/tracked-files.manifest"
    if (root / ".git").exists() or manifest.is_file():
        data = (
            subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root)
            if (root / ".git").exists()
            else manifest.read_bytes()
        )
        entries = {}
        for entry in data.split(b"\0"):
            if not entry:
                continue
            metadata, raw_path = entry.split(b"\t", 1)
            mode, _, stage = metadata.decode().split()
            path = os.fsdecode(raw_path)
            assert stage == "0", f"Unmerged source: {path}"
            assert not Path(path).is_absolute() and ".." not in Path(path).parts, path
            entries[path] = mode
        assert entries, "Missing tracked source inventory"
        return entries

    entries = {}
    for current, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames if d not in _SKIP_DIRS and not d.endswith(".egg-info")
        ]
        rel_dir = Path(current).relative_to(root)
        for name in filenames:
            if name.endswith((".pyc", ".pyo")):
                continue
            full = Path(current) / name
            rel = (rel_dir / name).as_posix() if rel_dir != Path(".") else name
            entries[rel] = "120000" if full.is_symlink() else "100644"
    assert entries, "Missing source inventory"
    return entries


@pytest.fixture(autouse=True)
def isolated_dispatch_cache(monkeypatch):
    # Component tests substitute providers and wrappers; do not reuse selections
    # from other tests, or leave mocked bindings in the process-wide cache.
    monkeypatch.setattr(loader, "_DISPATCH_STATE", (None, {}))


@pytest.fixture(scope="session")
def repo_visibility(tmp_path_factory):
    entries = tracked_entries(ROOT)
    blacklist = ROOT / ".codebase/github_sync/blacklist"
    if not blacklist.is_file():
        return entries, frozenset()
    tmp_dir = tmp_path_factory.mktemp("git-ignore")
    subprocess.run(["git", "init", "-q", str(tmp_dir)], check=True)
    (tmp_dir / ".git/info/exclude").write_bytes(blacklist.read_bytes())
    for path, mode in entries.items():
        if mode == "160000":
            (tmp_dir / path).mkdir(parents=True, exist_ok=True)
    paths = sorted(entries)
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-z", "--stdin"],
        cwd=tmp_dir,
        input="\0".join(paths) + "\0",
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr
    blocked = frozenset(result.stdout.split("\0")) - {""}
    return entries, blocked


@pytest.fixture(scope="session")
def collected_suite_metadata(tmp_path_factory):
    precollected = os.environ.get("MOJO_TEST_PRECOLLECTED_SUITE")
    if precollected:
        return tuple(json.loads(Path(precollected).read_text(encoding="utf-8")))
    output = tmp_path_factory.mktemp("collected") / "suite.json"
    script = """
import json
import sys
from pathlib import Path
import pytest
from mojo_opset.utils import target

def unexpected(*args, **kwargs):
    raise AssertionError("Test collection must not probe accelerator hardware")

target.detect_target = unexpected
root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2])

class Collector:
    def pytest_collection_finish(self, session):
        records = []
        for item in session.items:
            rel_path = Path(item.path).resolve().relative_to(root).as_posix()
            records.append(
                {
                    "nodeid": item.nodeid,
                    "path": rel_path,
                    "suite": rel_path.split("/", 2)[1],
                    "reference": bool(item.get_closest_marker("reference")),
                    "accuracy": bool(item.get_closest_marker("accuracy")),
                    "api": [
                        {
                            "names": list(mark.args),
                            "ops": list(mark.kwargs["ops"]) if "ops" in mark.kwargs else None,
                            "targets": list(mark.kwargs["targets"]) if "targets" in mark.kwargs else None,
                            "required_implementation": mark.kwargs.get("required_implementation"),
                        }
                        for mark in item.iter_markers("api")
                    ],
                }
            )
        output.write_text(json.dumps(records), encoding="utf-8")

roots = [p for p in ("tests/functions", "tests/modules", "tests/distributed", "tests/performance") if (Path(sys.argv[1]) / p).exists()]
args = ["--collect-only", "-q", "-o", "log_cli=false", *roots]
status = pytest.main(args, plugins=[Collector()])
assert not any(name.endswith(("_adapters.npu", "_adapters.ilu", "_adapters.mlu")) for name in sys.modules)
raise SystemExit(status)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(ROOT), str(output)],
        cwd=ROOT,
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return tuple(json.loads(output.read_text(encoding="utf-8")))
