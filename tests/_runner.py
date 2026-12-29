"""Shared multi-NPU pytest runner for local 910B/950 runs and CI.

Provides:
- Grouped parameter-chunk sharding (MAX_GROUP_CASES=8) for balanced multi-card load
- Optional git-diff incremental test selection (--base-ref)
- Dynamic per-worker CPU thread capping (OMP/MKL/OPENBLAS/TORCH_NUM_THREADS)
- Cross-backend CPU dual-reference cache (MOJO_DUAL_REF_CACHE_DIR)
- Optional local-only reference device override (--ref-device cpu|device)
"""

import argparse
import fnmatch
import os
import re
import signal
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import pytest
import yaml

MAX_GROUP_CASES = 8
_FULL_SUITE_PATHS = ["tests/functions", "tests/modules"]
_SELECTION_YAMLS = ("tests/ci/test_selection_public.yaml", "tests/ci/test_selection_private.yaml")


def _glob_match(path: str, pattern: str) -> bool:
    if "**" not in pattern:
        return fnmatch.fnmatchcase(path, pattern) and path.count("/") == pattern.count("/")
    parts = [re.escape(part).replace(r"\*", "[^/]*") for part in pattern.split("**")]
    return re.fullmatch(".*".join(parts), path) is not None


_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_SELECTION_RULES_CACHE: dict[tuple[tuple[str, int, int], ...], list[dict]] = {}


def _load_selection_rules() -> list[dict]:
    key = []
    paths = []
    for rel in _SELECTION_YAMLS:
        path = Path(rel)
        if not path.is_file():
            continue
        st = path.stat()
        key.append((str(path.resolve()), st.st_mtime_ns, st.st_size))
        paths.append(path)
    cache_key = tuple(key)
    cached = _SELECTION_RULES_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    rules: list[dict] = []
    for path in paths:
        data = yaml.load(path.read_text(), Loader=_YAML_LOADER) or {}
        rules.extend(data.get("common") or [])
        for entry in (data.get("operators") or {}).values():
            rules.extend(entry.get("rules") or [])
    _SELECTION_RULES_CACHE[cache_key] = rules
    return list(rules)


def _job_matches(job_key: str, target: str | None, implementation: str | None) -> bool:
    if "/" not in job_key:
        return False
    hw, impl = job_key.split("/", 1)
    if impl == "performance":
        return False
    if target and target != "auto":
        expected_hw = "910b" if target.startswith("npu.a2") else ("950" if target.startswith("npu.a5") else None)
        if expected_hw and not fnmatch.fnmatchcase(expected_hw, hw):
            return False
    if implementation and not fnmatch.fnmatchcase(implementation, impl):
        return False
    return True


def _log(message: str) -> None:
    print(f"[selection] {message}", flush=True)


def select_test_paths_for_changes(
    changed: list[str],
    *,
    target: str | None = None,
    implementation: str | None = None,
    rules: list[dict] | None = None,
) -> list[str] | None:
    """Table-driven test selection from changed repo paths using CI selection YAML.

    Unmapped paths are ignored; rules mapped onto this job select their test files,
    'full' entries run the whole suite, rules selecting missing files fail closed,
    and an empty selection skips the job.
    """
    if not changed:
        _log("no changed paths; running the full suite")
        return list(_FULL_SUITE_PATHS)
    loaded_rules = _load_selection_rules() if rules is None else rules
    selected: set[str] = set()
    for path in changed:
        mapped = False
        for rule in loaded_rules:
            if not any(_glob_match(path, pat) for pat in (rule.get("paths") or ())):
                continue
            mapped = True
            for job_key, tests in (rule.get("jobs") or {}).items():
                if not _job_matches(job_key, target, implementation):
                    continue
                if tests == "full":
                    _log(f"full suite: {path} marks {job_key} full")
                    return list(_FULL_SUITE_PATHS)
                for test_file in tests or ():
                    if not test_file.startswith(("tests/functions/", "tests/modules/", "tests/distributed/")):
                        continue
                    if not Path(test_file).is_file():
                        _log(f"full suite: {job_key} selects missing file {test_file}")
                        return list(_FULL_SUITE_PATHS)
                    selected.add(test_file)
        if not mapped:
            _log(f"ignored: {path}")
    if selected:
        paths = sorted(selected)
        _log(f"{len(paths)} test file(s): {', '.join(paths)}")
        return paths
    _log("no rule maps this change onto the job; skipping")
    return None


def select_test_paths(
    base_ref: str | None,
    *,
    target: str | None = None,
    implementation: str | None = None,
) -> list[str] | None:
    """Select operator test files impacted by git diff against base_ref; None skips the job."""
    if not base_ref:
        _log("no base ref; running the full suite")
        return list(_FULL_SUITE_PATHS)
    proc = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", f"{base_ref}...HEAD"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        _log(f"git diff {base_ref}...HEAD failed ({proc.stderr.strip()}); running the full suite")
        return list(_FULL_SUITE_PATHS)
    changed = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    _log(f"{len(changed)} path(s) changed against {base_ref}")
    for path in changed:
        _log(f"  changed: {path}")
    return select_test_paths_for_changes(changed, target=target, implementation=implementation)


class GroupedShard:
    """Split large parametrized test functions into chunks and greedily balance across shards."""

    def __init__(self, rank: int, cards: int, max_group_cases: int = MAX_GROUP_CASES):
        self.rank = rank
        self.cards = cards
        self.max_group_cases = max_group_cases
        self.total = 0
        self.selected = 0

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        groups = defaultdict(list)
        for item in items:
            function = getattr(item, "originalname", None) or item.name.split("[", 1)[0]
            groups[(item.parent.nodeid, function)].append(item)
        chunks = []
        for key, cases in groups.items():
            for idx in range(0, len(cases), self.max_group_cases):
                chunks.append(((*key, idx), cases[idx : idx + self.max_group_cases]))
        loads = [0] * self.cards
        retained = set()
        for _, cases in sorted(chunks, key=lambda entry: (-len(entry[1]), entry[0])):
            owner = min(range(self.cards), key=lambda rank: (loads[rank], rank))
            loads[owner] += len(cases)
            if owner == self.rank:
                retained.update(cases)
        self.total, self.selected = len(items), len(retained)
        config.hook.pytest_deselected(items=[item for item in items if item not in retained])
        items[:] = [item for item in items if item in retained]
        print(f"NPU shard {self.rank + 1}/{self.cards}: {self.selected}/{self.total} cases", flush=True)


def _resolve_devices(args) -> list[str]:
    import torch
    import torch_npu  # noqa: F401

    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    else:
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
        if visible:
            devices = [d.strip() for d in visible.split(",") if d.strip()]
        else:
            count = args.cards if args.cards is not None else torch.npu.device_count()
            devices = [str(rank) for rank in range(count)]
    if args.cards is not None:
        assert len(devices) == args.cards, f"Expected {args.cards} NPU devices, got {devices}"
    assert devices and len(set(devices)) == len(devices), f"Invalid NPU device list: {devices}"
    return devices


def _run_worker(args) -> int:
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.device_count() == 1, "Each worker must see exactly one allocated NPU"
    torch.npu.set_device(0)
    threads = os.environ.get("TORCH_NUM_THREADS")
    if threads:
        torch.set_num_threads(int(threads))
    print(
        f"Worker {args.worker}: visible={os.environ.get('ASCEND_RT_VISIBLE_DEVICES')} "
        f"device={torch.npu.get_device_name(0)}",
        flush=True,
    )
    test_paths = args.test_paths or list(_FULL_SUITE_PATHS)
    shard = GroupedShard(args.shard_offset + args.worker, args.shard_count)
    pytest_args = [
        "-q",
        *test_paths,
        "--check",
        args.check,
        "--mojo-ref-device",
        args.ref_device,
        "-ra",
        f"--junitxml={args.report_dir}/worker-{args.worker}.xml",
    ]
    if args.target and args.target != "auto":
        pytest_args.extend(["--mojo-target", args.target])
    if args.implementation:
        pytest_args.extend(["--mojo-implementation", args.implementation])
    if args.pytest_k:
        pytest_args.extend(["-k", args.pytest_k])
    status = pytest.main(pytest_args, plugins=[shard])
    if status == pytest.ExitCode.NO_TESTS_COLLECTED and shard.total and not shard.selected:
        return 0
    return int(status)


def _run_all(args) -> int:
    if args.test_paths:
        test_paths = args.test_paths
    else:
        test_paths = select_test_paths(args.base_ref, target=args.target, implementation=args.implementation)
        if test_paths is None:
            _log("no tests selected; skipping this job")
            return 0
    devices = _resolve_devices(args)
    cards = len(devices)
    shard_count = args.shard_count if args.shard_count is not None else cards
    if args.shard_offset < 0 or args.shard_offset + cards > shard_count:
        raise ValueError("job's card range must fit within the global shard count")

    cpu_threads = str(max(1, min(8, (os.cpu_count() or 1) // cards)))
    dual_cache_dir = (
        args.dual_cache_dir
        or os.environ.get("MOJO_DUAL_REF_CACHE_DIR")
        or str(Path("/tmp/mojo_dual_ref_cache"))
    )
    if args.ref_device == "cpu":
        Path(dual_cache_dir).mkdir(parents=True, exist_ok=True)
    else:
        print(
            "[WARNING] --ref-device=device runs legacy same-device single-reference mode (local debugging only, not for CI).",
            flush=True,
        )

    reports = Path(args.report_dir)
    reports.mkdir(parents=True, exist_ok=True)
    work_root = Path(os.environ.get("MOJO_CI_WORK_DIR", str(reports / "work")))
    print(
        f"Running {len(test_paths)} test path(s) on {cards} NPU(s) {devices} "
        f"| target={args.target} impl={args.implementation or 'default'} ref={args.ref_device} "
        f"| cpu_threads={cpu_threads} | dual_cache={dual_cache_dir}",
        flush=True,
    )

    processes = {}
    started = last_update = time.monotonic()
    failed = False

    def cancel(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    with ExitStack() as files:
        try:
            for rank, device in enumerate(devices):
                (reports / f"worker-{rank}.xml").unlink(missing_ok=True)
                env = dict(
                    os.environ,
                    ASCEND_RT_VISIBLE_DEVICES=device,
                    PYTHONUNBUFFERED="1",
                    OMP_NUM_THREADS=cpu_threads,
                    MKL_NUM_THREADS=cpu_threads,
                    OPENBLAS_NUM_THREADS=cpu_threads,
                    TORCH_NUM_THREADS=cpu_threads,
                    MOJO_REF_DEVICE=args.ref_device,
                )
                if args.ref_device == "cpu":
                    env["MOJO_DUAL_REF_CACHE_DIR"] = dual_cache_dir
                cache = work_root / "cache" / str(rank)
                env.update(
                    XDG_CACHE_HOME=str(cache),
                    TRITON_CACHE_DIR=str(cache / "triton"),
                    TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
                )
                log = files.enter_context((reports / f"worker-{rank}.log").open("w"))
                command = [
                    sys.executable,
                    "-m",
                    "tests._runner",
                    "--target",
                    args.target,
                    "--check",
                    args.check,
                    "--ref-device",
                    args.ref_device,
                    "--report-dir",
                    str(reports),
                    "--cards",
                    str(cards),
                    "--worker",
                    str(rank),
                    "--shard-offset",
                    str(args.shard_offset),
                    "--shard-count",
                    str(shard_count),
                    "--test-paths",
                    *test_paths,
                ]
                if args.implementation:
                    command.extend(["--implementation", args.implementation])
                if args.pytest_k:
                    command.extend(["-k", args.pytest_k])
                processes[rank] = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                print(f"Started worker {rank} on device {device}", flush=True)

            pending = dict(processes)
            while pending:
                for rank, process in list(pending.items()):
                    status = process.poll()
                    if status is not None:
                        print(
                            f"Worker {rank} finished: exit={status}, elapsed={time.monotonic() - started:.0f}s",
                            flush=True,
                        )
                        failed |= status != 0 or not (reports / f"worker-{rank}.xml").is_file()
                        if status != 0:
                            for line in (reports / f"worker-{rank}.log").read_text(errors="replace").splitlines()[-30:]:
                                print(f"[worker {rank}] {line}", flush=True)
                        del pending[rank]
                if pending:
                    if time.monotonic() - last_update >= 60:
                        print(
                            f"Still running: workers {sorted(pending)}, elapsed={time.monotonic() - started:.0f}s",
                            flush=True,
                        )
                        last_update = time.monotonic()
                    time.sleep(1)
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.terminate()
            for process in processes.values():
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    return int(failed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-NPU sharded pytest runner for mojo_opset.")
    parser.add_argument("--implementation", default=None, help="Backend implementation (e.g. triton, torch_npu, native, unic).")
    parser.add_argument("--target", default="auto", help="Hardware target (e.g. auto, npu.a2, npu.a5.950pr).")
    parser.add_argument("--check", choices=("accuracy", "bitwise", "all"), default="all")
    parser.add_argument("--ref-device", choices=("cpu", "device"), default=os.environ.get("MOJO_REF_DEVICE", "cpu"))
    parser.add_argument("--cards", type=int, default=None, help="Number of NPU cards to use (defaults to visible devices).")
    parser.add_argument("--devices", default=None, help="Explicit comma-separated NPU device IDs (e.g. 0,1,2,3).")
    parser.add_argument("--shard-offset", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=None)
    parser.add_argument("--base-ref", default=None, help="Git ref for incremental test selection (e.g. origin/master).")
    parser.add_argument("--dual-cache-dir", default=None, help="Directory for CPU dual-reference cache.")
    parser.add_argument("--report-dir", default="test-results", help="Directory for JUnit XML and worker logs.")
    parser.add_argument("-k", dest="pytest_k", default=None, help="Pytest -k filter expression.")
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--test-paths", nargs="*", default=None)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cards is not None and args.cards < 1:
        parser.error("--cards must be >= 1")
    if args.shard_offset < 0:
        parser.error("invalid card range: --shard-offset must be >= 0")
    if args.cards is not None:
        shard_count = args.cards if args.shard_count is None else args.shard_count
        if shard_count < args.cards or args.shard_offset + args.cards > shard_count:
            parser.error(
                f"invalid card range: offset={args.shard_offset}, cards={args.cards}, shard_count={shard_count}"
            )
    if args.worker is not None:
        if args.cards is None or not 0 <= args.worker < args.cards:
            parser.error("invalid --worker index")
        if args.shard_count is None:
            args.shard_count = args.cards
    try:
        return _run_worker(args) if args.worker is not None else _run_all(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
