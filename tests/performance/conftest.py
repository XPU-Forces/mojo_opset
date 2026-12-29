import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import socket
import subprocess
import traceback

from datetime import datetime
from datetime import timezone
from pathlib import Path

import pytest
import torch

from mojo_opset import Target
from mojo_opset import config
from mojo_opset.config import _config as config_state
from mojo_opset.utils import benchmark as benchmark_utils
from mojo_opset.utils import target as target_utils
from mojo_opset.utils._exports import additions
from tests._fixtures import check_implementation

from ._adapters import load_platform
from .memory import measure_memory
from .timing import measure


def _git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _module_distributions(module):
    """Record provider builds without hardcoding vendor distribution names."""
    names = importlib.metadata.packages_distributions().get(module, [module])
    return {name: version for name in sorted(set(names)) if (version := _version(name)) is not None}


def pytest_configure(config):
    if config.option.collectonly:
        return
    if getattr(config.option, "numprocesses", 0) or hasattr(config, "workerinput"):
        raise pytest.UsageError("Performance tests require serial execution; disable pytest-xdist")
    if config.getoption("--perf-warmup") < 1 or config.getoption("--perf-repeats") < 3:
        raise pytest.UsageError("--perf-warmup must be >= 1 and --perf-repeats >= 3")
    timers = config.getoption("--perf-timers").split(",")
    if not timers or len(set(timers)) != len(timers) or set(timers) - {"profiler", "event", "e2e"}:
        raise pytest.UsageError("--perf-timers must contain distinct profiler,event,e2e values")
    if "e2e" in timers and config.getoption("--perf-instances") < 2:
        raise pytest.UsageError("E2E requires --perf-instances >= 2")
    regime = config.getoption("--perf-regime")
    if regime not in ("peak", "sustained"):
        raise pytest.UsageError("--perf-regime must be 'peak' or 'sustained'")
    warmup_ms = config.getoption("--perf-warmup-ms")
    rep_ms = config.getoption("--perf-rep-ms")
    if not math.isfinite(warmup_ms) or warmup_ms < 0:
        raise pytest.UsageError("--perf-warmup-ms must be finite and non-negative")
    if not math.isfinite(rep_ms) or rep_ms <= 0:
        raise pytest.UsageError("--perf-rep-ms must be finite and positive")
    output = Path(config.getoption("--perf-output")).resolve()
    if output.suffix != ".json":
        raise pytest.UsageError("--perf-output must be a .json path")
    config._mojo_perf_report = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "revision": {"commit": _git("rev-parse", "HEAD"), "dirty": _git("status", "--porcelain")},
        "cases": [],
        "skipped": [],
    }


@pytest.fixture(scope="session")
def perf_environment(pytestconfig, request):
    implementation, target, device_type = request.getfixturevalue("accuracy_backend")
    adapter = load_platform(Target.parse(target).platform)
    index = pytestconfig.getoption("--perf-device")
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        index = int(os.environ["LOCAL_RANK"])
    adapter.runtime.set_device(index)
    properties = adapter.runtime.get_device_properties(index)
    l2 = adapter.l2_bytes(properties)
    timers = sorted(pytestconfig.getoption("--perf-timers").split(","))
    instances = pytestconfig.getoption("--perf-instances")
    flush_l2 = bool(pytestconfig.getoption("--perf-flush-l2"))
    regime = pytestconfig.getoption("--perf-regime")
    warmup_ms = float(pytestconfig.getoption("--perf-warmup-ms"))
    rep_ms = float(pytestconfig.getoption("--perf-rep-ms"))
    profile = benchmark_utils.resolve_timing_profile(target)
    device_str = f"{device_type}:{index}"
    prof_flush_bytes = (4 * int(l2) if l2 is not None and l2 > 0 else 768 * 1024**2) if flush_l2 else 0
    event_flush_bytes = (
        benchmark_utils.resolve_flush_bytes(profile, runtime=adapter.runtime, device=torch.device(device_str))
        if flush_l2
        else 0
    )
    report = pytestconfig._mojo_perf_report
    report["host"] = socket.gethostname()
    report["environment"] = {
        "target": target,
        "device_name": str(properties.name),
        "device_index": index,
        "total_memory": int(properties.total_memory),
        "l2_bytes": int(l2) if l2 is not None else None,
        "runner_id": os.getenv("MOJO_PERF_RUNNER_ID", socket.gethostname()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_npu": _version("torch-npu"),
        "torch_mlu": _version("torch-mlu"),
        "triton": _version("triton"),
        "triton_distributions": _module_distributions("triton"),
    }
    cache_policy = {
        timer: {
            "instances": 1 if timer in ("profiler", "event") else instances,
            "flush_bytes": (
                prof_flush_bytes if timer == "profiler" else event_flush_bytes if timer == "event" else 0
            ),
        }
        for timer in timers
    }
    measurement = {
        "timers": timers,
        "profiler_timer": "per_call_kernel_v5",
        "event_timer": "adaptive_event_v2",
        "e2e_timer": "synchronized_wall_v2",
        "memory": "allocator_peak_after_timing_v1",
        "batch": 1,
        "reduction": "span",
        "cache": cache_policy,
        "warmup": pytestconfig.getoption("--perf-warmup"),
        "repeats": pytestconfig.getoption("--perf-repeats"),
        "harness_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
            + Path(__file__).with_name("timing.py").read_bytes()
            + Path(__file__).with_name("memory.py").read_bytes()
            + Path(__file__).with_name("_workload.py").read_bytes()
            + Path(benchmark_utils.__file__).read_bytes()
            + Path(adapter.__file__).read_bytes()
        ).hexdigest(),
    }
    if "event" in timers:
        measurement["event"] = {
            "regime": regime,
            "flush_l2": flush_l2,
            "warmup_ms": warmup_ms,
            "rep_ms": rep_ms,
            "profile": profile.name,
            "calibrated": profile.calibrated,
        }
    report["measurement"] = measurement
    report["config"] = config.get_config() if implementation is None else None
    return adapter, device_str, target, implementation


@pytest.fixture
def benchmark(request, perf_environment, monkeypatch):
    adapter, device, target, implementation = perf_environment
    parsed_target = Target.parse(target)
    markers = list(request.node.iter_markers("api"))
    target_sets = [
        {Target.parse(t).key for t in marker.kwargs["targets"]}
        for marker in markers
        if marker.kwargs.get("targets") is not None
    ]
    if target_sets and implementation != "torch":
        allowed = set.intersection(*target_sets)
        if not any(parsed_target.key == p or parsed_target.key.startswith(p + ".") for p in allowed):
            pytest.skip(f"{request.node.nodeid} requires target in {sorted(allowed)} (current: {parsed_target.key})")
    req_impls = {
        marker.kwargs["required_implementation"]
        for marker in markers
        if marker.kwargs.get("required_implementation") is not None
    }
    if len(req_impls) > 1:
        raise ValueError(f"{request.node.nodeid}: conflicting required_implementation markers: {sorted(req_impls)}")
    required_impl = next(iter(req_impls), None)
    if required_impl is not None and implementation is not None and implementation not in ("torch", required_impl):
        pytest.skip(
            f"{request.node.nodeid} requires implementation={required_impl!r} (current: {implementation!r})"
        )
    effective_impl = implementation or required_impl
    if implementation is None and required_impl is not None:
        declared_ops = {
            name
            for marker in markers
            for name in marker.kwargs.get("ops", (api.removeprefix("functions.") for api in marker.args))
        }
        overridden = config.get_config()
        overridden.setdefault(parsed_target.arch_key, {}).update(dict.fromkeys(declared_ops, required_impl))
        if parsed_target.key in overridden:
            overridden[parsed_target.key].update(dict.fromkeys(declared_ops, required_impl))
        monkeypatch.setattr(config_state, "_CONFIG", overridden)
    for marker in markers:
        op_ids = set(marker.kwargs.get("ops", (api.removeprefix("functions.") for api in marker.args)))
        check_implementation(op_ids, effective_impl, target)
    private = additions("tests")
    monkeypatch.setattr(target_utils, "_AUTO_TARGET", parsed_target)
    torch.manual_seed(42)
    report = request.config._mojo_perf_report

    def run(*, factory, op, ops=None, **parameters):
        declared = {
            name
            for marker in request.node.iter_markers("api")
            for name in marker.kwargs.get("ops", (api.removeprefix("functions.") for api in marker.args))
        }
        dependencies = (op,) if ops is None else tuple(ops)
        apis = {api.removeprefix("functions.") for marker in request.node.iter_markers("api") for api in marker.args}
        if not dependencies or not set(dependencies) <= declared or (ops is not None and op not in apis):
            raise ValueError(f"{request.node.nodeid}: benchmark op {op!r} is missing from its api mark")
        if any(row["id"] == request.node.nodeid for row in report["cases"]):
            raise ValueError("Call benchmark once per test; parametrize separate workloads")
        selections = check_implementation(dependencies, effective_impl, target)
        if private is not None:
            private.check_case(request, selections)
        # Composites have independently dispatched dependencies, not a provider
        # of their own. Preserve the existing scalar field for single-op cases.
        selected = selections[op] if ops is None else selections
        cache = report["measurement"]["cache"]
        count = max(policy["instances"] for policy in cache.values())
        timers = report["measurement"]["timers"]
        prof_flush = cache["profiler"]["flush_bytes"] if "profiler" in cache else 0
        event_cfg = report["measurement"].get("event")
        event_options = (
            benchmark_utils.BenchmarkOptions(
                regime=event_cfg["regime"],
                flush_l2=event_cfg["flush_l2"],
                warmup_ms=event_cfg["warmup_ms"],
                rep_ms=event_cfg["rep_ms"],
                profile=event_cfg["profile"],
            )
            if event_cfg is not None
            else None
        )
        measure_kwargs = {
            "make_flush_buffer": (
                lambda: torch.empty(prof_flush // 4, dtype=torch.float32, device=device)
            )
            if prof_flush > 0
            else None,
            "barrier": torch.distributed.barrier if parameters.get("num_ranks", 1) > 1 else None,
            "warmup": request.config.getoption("--perf-warmup"),
            "repeats": request.config.getoption("--perf-repeats"),
            "timers": timers,
            "event_options": event_options,
            "event_device": device,
            "event_flush_bytes": cache["event"]["flush_bytes"] if "event" in cache else None,
        }
        if "event" in timers:
            metrics = measure(None, adapter, factory=factory, instances=count, **measure_kwargs)
            workload = [factory() for _ in range(count)]
            for fn in workload:
                fn()
            adapter.runtime.synchronize()
        else:
            workload = [factory() for _ in range(count)]
            metrics = measure(workload, adapter, **measure_kwargs)
        row = {
            "id": request.node.nodeid,
            "parameters": {
                **parameters,
                "op": op,
                "implementation": selected,
                "workload_sha256": hashlib.sha256(Path(request.node.path).read_bytes()).hexdigest(),
            },
            "metrics": metrics,
            "memory": measure_memory(workload, adapter, device),
        }
        report["cases"].append(row)
        return row

    return run


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    result = outcome.get_result()
    report = getattr(item.config, "_mojo_perf_report", None)
    if report is not None and "performance" in Path(item.path).parts:
        if result.skipped:
            report["skipped"].append(item.nodeid)
        elif result.failed and call.excinfo is not None:
            # The report is already formatted. Drop finished frames' tensor
            # references so a failed benchmark cannot retain its rotate inputs.
            traceback.clear_frames(call.excinfo.value.__traceback__)
            gc.collect()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item):
    yield
    report = getattr(item.config, "_mojo_perf_report", None)
    if report is not None and "performance" in Path(item.path).parts:
        # Reclaim cyclic references left by passing benchmarks before the next
        # case allocates inputs or snapshots allocator memory peaks.
        gc.collect()


def pytest_sessionfinish(session, exitstatus):
    report = getattr(session.config, "_mojo_perf_report", None)
    if report is None:
        return
    report["exitstatus"] = int(exitstatus)
    output = Path(session.config.getoption("--perf-output"))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    terminal = session.config.pluginmanager.getplugin("terminalreporter")
    if terminal:
        terminal.write_line(f"Performance JSON: {output}")
