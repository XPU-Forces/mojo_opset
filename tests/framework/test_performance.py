"""Performance harness, NPU trace flow correlation, memory peaks and report comparison."""

import ast
import copy
import gc
import json
import subprocess
import sys
import weakref

from contextlib import contextmanager
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from scripts.compare_perf import compare_reports
from scripts.compare_perf import main
from scripts.compare_perf import markdown
from scripts.compare_perf import validate
from tests._checks import assert_close
from tests.performance import timing
from tests.performance._adapters import load_platform
from tests.performance._workload import training
from tests.performance.memory import measure_memory


def test_triton_distribution_discovery(monkeypatch):
    from tests.performance import conftest

    versions = {"triton": "3.2.2", "vendor-triton": "3.2.2.post1"}
    for providers in ([], ["triton"], ["triton", "vendor-triton"]):
        monkeypatch.setattr(conftest.importlib.metadata, "packages_distributions", lambda p=providers: {"triton": p})
        monkeypatch.setattr(conftest.importlib.metadata, "version", versions.__getitem__)
        assert conftest._module_distributions("triton") == {name: versions[name] for name in providers}

    monkeypatch.setattr(conftest.importlib.metadata, "packages_distributions", lambda: {})
    monkeypatch.setattr(conftest.importlib.metadata, "version", lambda name: "3.2.2")
    assert conftest._module_distributions("triton") == {"triton": "3.2.2"}

    def missing(name):
        raise conftest.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(conftest.importlib.metadata, "version", missing)
    assert conftest._module_distributions("triton") == {}


@pytest.mark.parametrize("phase", ["forward", "backward", "forward_backward"])
def test_training_workload(phase):
    x = torch.tensor([2.0, 3.0], requires_grad=True)
    workload = training(lambda: (x.square(), None, {"aux": x * 3}), (x, None), phase, grad_factory=torch.ones_like)
    for _ in range(3):
        result = workload()
        assert_close(result[0], x.square() if phase == "forward" else 2 * x + 3)
        assert x.grad is None


@pytest.mark.parametrize("explicit", [False, True])
def test_performance_collection(explicit, collected_suite_metadata):
    directory = Path(__file__).parents[1]
    if not explicit:
        script = """
import sys
import pytest
from mojo_opset.utils import target

def unexpected(*args, **kwargs):
    raise AssertionError("Disabled performance tests must not probe hardware")

target.detect_target = unexpected
class Check:
    def pytest_collection_finish(self, session):
        assert not any("/performance/" in str(item.path) for item in session.items)

ignores = [f"--ignore={p}" for p in sys.argv[2:]]
status = pytest.main(["-q", "--collect-only", "-o", "log_cli=false", *ignores, sys.argv[1]], plugins=[Check()])
if status == pytest.ExitCode.NO_TESTS_COLLECTED:
    status = 0
assert not any(name.endswith(("_adapters.npu", "_adapters.ilu", "_adapters.mlu")) for name in sys.modules)
raise SystemExit(status)
"""
        subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(directory),
                str(directory / "framework"),
                str(directory / "cpu"),
                str(directory / "functions"),
                str(directory / "modules"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return

    from mojo_opset import functions
    from mojo_opset import modules
    from mojo_opset.functions._dispatch import _PROVIDERS
    from mojo_opset.kernels.torch import OPS
    from mojo_opset.utils._exports import additions

    root = directory.parent
    perf_items = [item for item in collected_suite_metadata if item["suite"] == "performance"]
    assert perf_items
    public = {
        f"{ns}.{name}"
        for ns, module in (("functions", functions), ("modules", modules))
        for name in module.__all__
    }
    npu_ops = set()
    for (arch, _), package in _PROVIDERS.items():
        if not arch.startswith("npu."):
            continue
        provider = import_module(package)
        extension = additions(package)
        ext_ops = getattr(extension, "OPS", {}) if extension is not None else {}
        ext_overrides = getattr(extension, "OVERRIDES", {}) if extension is not None else {}
        for target_key, bindings in ((None, provider.OPS), *getattr(provider, "OVERRIDES", {}).items()):
            npu_ops.update(bindings)
            npu_ops.update(ext_ops if target_key is None else ext_overrides.get(target_key, {}))
    covered_ops = set()
    ops_by_file = {}
    for item in perf_items:
        marks = item["api"]
        assert marks, f"{item['nodeid']}: missing api mark"
        for mark in marks:
            names = set(mark["names"])
            ops = set(
                mark["ops"]
                if mark["ops"] is not None
                else (name.removeprefix("functions.") for name in names)
            )
            assert names and names <= public, (item["nodeid"], names)
            assert ops and ops <= OPS.keys(), (item["nodeid"], ops)
            covered_ops.update(ops)
            ops_by_file.setdefault(item["path"], set()).update(ops)
    assert npu_ops <= covered_ops, f"NPU operators missing performance tests: {sorted(npu_ops - covered_ops)}"
    for scope in ("public", "private"):
        table_path = root / f"tests/ci/test_selection_{scope}.yaml"
        if not table_path.is_file():
            continue
        table = yaml.load(table_path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        for op, entry in table["operators"].items():
            perf_files = {
                test_file
                for rule in entry["rules"]
                for job_key, target_value in rule["jobs"].items()
                if job_key.endswith("/performance") and isinstance(target_value, list)
                for test_file in target_value
            }
            if perf_files:
                assert any(op in ops_by_file.get(f, set()) for f in perf_files), (
                    f"{scope}:{op}: performance test files {sorted(perf_files)} do not cover {op!r}"
                )


def test_benchmark_declaration_and_unregistered_provider_checks(monkeypatch):
    from mojo_opset import config
    from tests.performance.conftest import benchmark

    for declared in ([], [pytest.mark.api("functions.gelu").mark]):
        request = SimpleNamespace(
            node=SimpleNamespace(nodeid="test_api", iter_markers=lambda _, d=declared: iter(d)),
            config=SimpleNamespace(_mojo_perf_report={"cases": []}),
        )
        run = benchmark.__wrapped__(request, (None, "cpu", "npu.a2", "triton"), monkeypatch)
        with pytest.raises(ValueError, match="missing from its api mark"):
            run(factory=lambda: (_ for _ in ()).throw(AssertionError("unexpected workload")), op="silu")

    skip_req = SimpleNamespace(
        node=SimpleNamespace(nodeid="case", iter_markers=lambda _: iter([pytest.mark.api("functions.gelu").mark])),
        config=SimpleNamespace(_mojo_perf_report={"cases": []}),
    )
    with pytest.raises(pytest.skip.Exception, match="no provider"):
        benchmark.__wrapped__(skip_req, (None, "cpu", "npu.a5.950pr", "native"), monkeypatch)

    a5_native_mark = pytest.mark.api(
        "functions.expert_mlp",
        ops=["group_gemm"],
        targets=["npu.a5"],
        required_implementation="native",
    ).mark
    constrained_req = SimpleNamespace(
        node=SimpleNamespace(nodeid="bf16_moe", iter_markers=lambda _: iter([a5_native_mark])),
        config=SimpleNamespace(_mojo_perf_report={"cases": []}),
    )
    with pytest.raises(pytest.skip.Exception, match="requires target"):
        benchmark.__wrapped__(constrained_req, (None, "cpu", "npu.a2.910b2", None), monkeypatch)
    with pytest.raises(pytest.skip.Exception, match="requires implementation='native'"):
        benchmark.__wrapped__(constrained_req, (None, "cpu", "npu.a5.950pr", "triton"), monkeypatch)
    benchmark.__wrapped__(constrained_req, (None, "cpu", "npu.a5.950pr", None), monkeypatch)
    assert config.get_config()["npu.a5"]["group_gemm"] == "native"
    benchmark.__wrapped__(constrained_req, (None, "cpu", "npu.a2.910b2", "torch"), monkeypatch)


def test_trace_span_precision_and_selector_matching():
    trace = [
        {"ph": "X", "name": "flush", "ts": "1788949893187000.000", "dur": 200, "cat": "kernel"},
        {"ph": "X", "name": "mojo_perf_sample_0", "ts": "1788949893187500.000", "dur": 20},
        {"ph": "X", "name": "first", "ts": "1788949893187501.001", "dur": 2, "cat": "kernel"},
        {"ph": "X", "name": "second", "ts": "1788949893187505.123", "dur": 1, "cat": "kernel"},
        {"ph": "X", "name": "cpu", "ts": "1788949893187500.000", "dur": 19, "cat": "cpu_op"},
    ]
    select = lambda event: event.get("cat") == "kernel"
    assert timing.kernel_spans(trace, select, 1) == pytest.approx([5.122])
    assert timing.kernel_spans({"traceEvents": trace}, select, 1) == pytest.approx([5.122])
    with pytest.raises(RuntimeError, match="No device kernels"):
        timing.kernel_spans(trace, lambda _: False, 1)
    with pytest.raises(RuntimeError, match="measurement ranges"):
        timing.kernel_spans(trace, select, 2)
    with pytest.raises(ValueError, match="Duplicate profiler range"):
        timing.kernel_spans(trace + [trace[1]], select, 1)

    int_trace = [
        {"ph": "X", "name": "mojo_perf_sample_0", "ts": 0, "dur": 10},
        {"ph": "X", "name": "first", "ts": 1, "dur": 4, "cat": "kernel"},
        {"ph": "X", "name": "second", "ts": 2, "dur": 4, "cat": "kernel"},
    ]
    assert timing.kernel_spans(int_trace, select, 1) == [5]
    assert timing.kernel_spans(int_trace, select, 1, reduction="sum") == [8]
    for match, selector in (("exact", "first"), ("contains", "irs"), ("regex", "^fir.*")):
        details = []
        assert timing.kernel_spans(int_trace, select, 1, selectors=[selector], match=match, details=details) == [4]
        assert details == [[{"name": "first", "start_us": 0, "duration_us": 4}]]
    with pytest.raises(ValueError, match="missing in sample"):
        timing.kernel_spans(int_trace, select, 1, selectors=["missing"])


def _npu_flow_functions():
    path = Path(__file__).parents[1] / "performance/_adapters/npu.py"
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in ("is_kernel", "kernel_owners")
    ]
    namespace = {"Decimal": Decimal}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


def _npu_trace(repeats=20, device_offset=-20):
    origin = Decimal("1789479422900000.000")
    events = []

    def stamp(value):
        return str(origin + Decimal(str(value)))

    def launch(flow_id, source, device_start, name, duration, *, host_pid=1, host_tid=11, task_type="KERNEL_AIVEC"):
        events.extend(
            [
                {
                    "ph": "X",
                    "name": name,
                    "pid": 2,
                    "tid": 7,
                    "ts": stamp(device_start),
                    "dur": duration,
                    "args": {"Task Type": task_type},
                },
                {
                    "ph": "s",
                    "cat": "async_npu",
                    "name": "torch_to_npu",
                    "id": flow_id,
                    "pid": host_pid,
                    "tid": host_tid,
                    "ts": stamp(source),
                },
                {
                    "ph": "f",
                    "cat": "async_npu",
                    "name": "torch_to_npu",
                    "id": flow_id,
                    "pid": 2,
                    "tid": 7,
                    "ts": stamp(device_start),
                },
            ]
        )

    for index in range(repeats):
        start = 100 + 20 * index
        events.append(
            {"ph": "X", "name": f"mojo_perf_sample_{index}", "pid": 1, "tid": 11, "ts": stamp(start), "dur": 10}
        )
        launch(2 * index, start + 1, start + device_offset + 2.125, "zero", 1.125)
        launch(2 * index + 1, start + 4, start + device_offset + 6.375, "rms", 2.5)
    launch("warmup", 90, 103.333, "warmup", 2)
    launch("other_thread", 101, 102.75, "other_thread", 1, host_tid=12)
    launch("memcpy", 104, 105.75, "copy", 1, task_type="MEMCPY_ASYNC")
    return events


@pytest.mark.parametrize("device_offset", [-10000, -20, 0, 10000])
def test_npu_flow_spans_and_task_types(device_offset):
    adapter = _npu_flow_functions()
    for included in ("KERNEL_AIVEC", "AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"):
        assert adapter.is_kernel({"args": {"Task Type": included}})
    for excluded in ("MEMCPY_ASYNC", "PLACE_HOLDER_SQE", "EVENT_WAIT", "", "UNKNOWN"):
        assert not adapter.is_kernel({"args": {"Task Type": excluded}})

    trace = _npu_trace(device_offset=device_offset)
    options = dict(kernel_owners=adapter.kernel_owners)
    assert timing.kernel_spans(trace, adapter.is_kernel, 20, **options) == pytest.approx([6.75] * 20)
    assert timing.kernel_spans(trace, adapter.is_kernel, 20, reduction="sum", **options) == pytest.approx([3.625] * 20)
    details = []
    assert (
        timing.kernel_spans(
            {"traceEvents": trace}, adapter.is_kernel, 20, selectors=["rms"], details=details, **options
        )
        == [2.5] * 20
    )
    assert details == [[{"name": "rms", "start_us": 0.0, "duration_us": 2.5}]] * 20
    if device_offset == -20:
        with pytest.raises(RuntimeError, match="No device kernels in sample 19"):
            timing.kernel_spans(trace, adapter.is_kernel, 20)


def _native_npu_trace(*, device_offset=0, worker=False):
    trace = _npu_trace(repeats=2, device_offset=device_offset)
    for event in trace:
        if event.get("cat") == "async_npu" and event.get("id") in (0, 2, "warmup", "other_thread"):
            event.update(cat="HostToDevice", name="HostToDevice" + str(event["id"]))
            if event["ph"] == "s":
                event["pid"] = 99
                if worker and event["id"] in (0, 2):
                    event["tid"] = 21
    trace.extend(
        [
            {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "Python"}},
            {"ph": "M", "name": "process_name", "pid": 99, "args": {"name": "CANN"}},
        ]
    )
    if worker:
        for start in (100, 120):
            trace.append(
                {
                    "ph": "X",
                    "name": "autograd::engine::evaluate_function: NativeBackward",
                    "pid": 1,
                    "tid": 21,
                    "ts": next(e["ts"] for e in trace if e.get("name") == f"mojo_perf_sample_{(start - 100) // 20}"),
                    "dur": 10,
                }
            )
    return trace


@pytest.mark.parametrize("device_offset,worker", [(-10000, False), (0, True), (10000, True)])
def test_native_npu_launch_flows(device_offset, worker):
    adapter = _npu_flow_functions()
    trace = _native_npu_trace(device_offset=device_offset, worker=worker)
    assert timing.kernel_spans(trace, adapter.is_kernel, 2, kernel_owners=adapter.kernel_owners) == pytest.approx(
        [6.75] * 2
    )


@pytest.mark.parametrize("problem", ["missing_start", "duplicate_flow", "unknown_process", "multiple_processes"])
def test_native_npu_launch_rejects_incomplete_correlation(problem):
    adapter = _npu_flow_functions()
    trace = _native_npu_trace()
    start = next(e for e in trace if e.get("cat") == "HostToDevice" and e.get("id") == 0 and e["ph"] == "s")
    if problem == "missing_start":
        trace.remove(start)
    elif problem == "duplicate_flow":
        trace.extend(
            {**e, "id": "duplicate"} for e in list(trace) if e.get("cat") == "HostToDevice" and e.get("id") == 0
        )
    elif problem == "unknown_process":
        start["pid"] = 998
    else:
        trace.append({"ph": "M", "name": "process_name", "pid": 998, "args": {"name": "Python"}})
    with pytest.raises(ValueError):
        timing.kernel_spans(trace, adapter.is_kernel, 2, kernel_owners=adapter.kernel_owners)


def test_npu_profiler_collects_launch_correlation(tmp_path):
    path = Path(__file__).parents[1] / "performance/_adapters/npu.py"
    node = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "collect_trace"
    )
    calls = []

    @contextmanager
    def profile(**options):
        assert options["experimental_config"].profiler_level == "level1"
        assert options["experimental_config"].aic_metrics == "no_pmu"
        yield SimpleNamespace(step=lambda: calls.append("step"))

    profiler = SimpleNamespace(
        profile=profile,
        ProfilerActivity=SimpleNamespace(CPU="cpu", NPU="npu"),
        ProfilerLevel=SimpleNamespace(Level1="level1"),
        AiCMetrics=SimpleNamespace(AiCoreNone="no_pmu"),
        _ExperimentalConfig=SimpleNamespace,
        schedule=lambda **options: options,
        tensorboard_trace_handler=lambda directory: directory,
    )
    namespace = {"Path": Path, "torch_npu": SimpleNamespace(profiler=profiler)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    trace = tmp_path / "trace_view.json"
    trace.write_text("[]")
    assert namespace["collect_trace"](lambda: calls.append("run"), tmp_path) == trace
    assert calls == ["run", "step"]


@pytest.mark.parametrize(
    "problem",
    [
        "missing_start",
        "missing_finish",
        "missing_pair",
        "duplicate_start",
        "duplicate_finish",
        "duplicate_target_endpoint",
        "cross_sample_flow_id",
        "duplicate_flow",
        "duplicate_kernel",
        "dangling_target",
        "overlap",
        "wrong_thread",
        "wrong_process",
        "missing_pid",
        "missing_id",
        "invalid_timestamp",
    ],
)
def test_npu_flow_rejects_incomplete_or_ambiguous_trace(problem):
    adapter = _npu_flow_functions()
    trace = _npu_trace(repeats=2)
    start = next(e for e in trace if e.get("id") == 0 and e.get("ph") == "s")
    finish = next(e for e in trace if e.get("id") == 0 and e.get("ph") == "f")
    if problem == "missing_start":
        trace.remove(start)
    elif problem == "missing_finish":
        trace.remove(finish)
    elif problem == "missing_pair":
        trace.remove(start)
        trace.remove(finish)
    elif problem in ("duplicate_start", "duplicate_finish"):
        trace.append(copy.deepcopy(start if problem == "duplicate_start" else finish))
    elif problem == "duplicate_target_endpoint":
        trace.extend(copy.deepcopy(e) for e in (start, finish))
    elif problem == "cross_sample_flow_id":
        for e in trace:
            if e.get("id") == 2 and e.get("ph") in ("s", "f"):
                e["id"] = 0
    elif problem == "duplicate_flow":
        trace.extend({**e, "id": "duplicate"} for e in (start, finish))
    elif problem == "duplicate_kernel":
        trace.append(copy.deepcopy(next(e for e in trace if adapter.is_kernel(e))))
    elif problem == "dangling_target":
        finish["ts"] = str(Decimal(finish["ts"]) + 1)
    elif problem == "overlap":
        ranges = [e for e in trace if e["name"].startswith("mojo_perf_sample_")]
        ranges[1]["ts"] = ranges[0]["ts"]
    elif problem in ("wrong_thread", "wrong_process"):
        for e in trace:
            if e.get("ph") == "s" and e.get("id") in (2, 3):
                e["tid" if problem == "wrong_thread" else "pid"] = 999
    elif problem == "missing_pid":
        del start["pid"]
    elif problem == "missing_id":
        del start["id"]
    else:
        start["ts"] = "NaN"
    with pytest.raises((ValueError, RuntimeError)):
        timing.kernel_spans(trace, adapter.is_kernel, 2, kernel_owners=adapter.kernel_owners)


def test_npu_flow_multi_stream_sample_thread_and_worker_backward():
    adapter = _npu_flow_functions()
    options = dict(kernel_owners=adapter.kernel_owners)

    # Multi-stream launches sharing one device-nanosecond flow ID within a sample.
    multi = _npu_trace(repeats=2)
    s0 = next(e for e in multi if e.get("id") == 0 and e.get("ph") == "s")
    f0 = next(e for e in multi if e.get("id") == 0 and e.get("ph") == "f")
    multi.extend(
        [
            {
                "ph": "X",
                "name": "aux_stream_kernel",
                "pid": f0["pid"],
                "tid": 8,
                "ts": f0["ts"],
                "dur": 2.0,
                "args": {"Task Type": "MIX_AIV"},
            },
            {**s0, "ts": str(Decimal(s0["ts"]) + 1)},
            {**copy.deepcopy(f0), "tid": 8},
        ]
    )
    assert timing.kernel_spans(multi, adapter.is_kernel, 2, **options) == pytest.approx([6.75, 6.75])
    assert timing.kernel_spans(multi, adapter.is_kernel, 2, reduction="sum", **options) == pytest.approx([5.625, 3.625])

    # Sample-specific host thread attribution.
    per_thread = _npu_trace(repeats=2)
    ranges = [e for e in per_thread if e["name"].startswith("mojo_perf_sample_")]
    ranges[1].update(ts=ranges[0]["ts"], tid=13)
    for e in per_thread:
        if e.get("ph") == "s" and e.get("id") in (2, 3):
            e.update(tid=13, ts=str(Decimal(e["ts"]) - 20))
    assert timing.kernel_spans(per_thread, adapter.is_kernel, 2, **options) == pytest.approx([6.75, 6.75])

    # Autograd worker backward threads.
    for phase in ("backward", "forward_backward"):
        worker_trace = _npu_trace(repeats=2)
        for index in range(2):
            sample = next(e for e in worker_trace if e["name"] == f"mojo_perf_sample_{index}")
            worker_trace.append(
                {
                    "ph": "X",
                    "name": "autograd::engine::evaluate_function: GeluFunctionBackward",
                    "pid": sample["pid"],
                    "tid": 77,
                    "ts": sample["ts"],
                    "dur": sample["dur"],
                }
            )
            for event in worker_trace:
                if event.get("ph") == "s" and event.get("id") in (2 * index, 2 * index + 1):
                    if phase == "backward" or event["id"] % 2:
                        event["tid"] = 77
        assert timing.kernel_spans(worker_trace, adapter.is_kernel, 2, **options) == pytest.approx([6.75, 6.75])
        assert timing.kernel_spans(worker_trace, adapter.is_kernel, 2, reduction="sum", **options) == pytest.approx(
            [3.625, 3.625]
        )


def _native_queue_trace():
    trace = _npu_trace(repeats=2)
    trace.extend(
        [
            {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "Python"}},
            {"ph": "M", "name": "process_name", "pid": 99, "args": {"name": "CANN"}},
        ]
    )
    extra = []
    connections = {
        key: i + 1 for i, key in enumerate(dict.fromkeys(e["id"] for e in trace if e.get("cat") == "async_npu"))
    }
    for event in list(trace):
        if event.get("cat") != "async_npu":
            continue
        connection = connections[event["id"]]
        if event["ph"] == "f":
            event.update(cat="HostToDevice", id=str(connection << 32))
            continue
        trace.remove(event)
        stamp = event["ts"]
        dequeue_stamp = str(Decimal(stamp) + 1000)
        extra.extend(
            [
                {**event, "cat": "async_task_queue", "id": connection, "name": "enqueue_to_dequeue"},
                {
                    **event,
                    "cat": "async_task_queue",
                    "id": connection,
                    "name": "enqueue_to_dequeue",
                    "ph": "f",
                    "tid": 77 + connection,
                    "ts": dequeue_stamp,
                },
                {
                    "ph": "X",
                    "cat": "dequeue",
                    "name": "Dequeue@native",
                    "pid": 1,
                    "tid": 77 + connection,
                    "ts": dequeue_stamp,
                    "dur": 1,
                    "args": {"correlation_id": connection},
                },
                {
                    "ph": "X",
                    "name": "AscendCL@aclrtLaunchKernelWithArgsArray",
                    "pid": 99,
                    "tid": 77 + connection,
                    "ts": str(Decimal(dequeue_stamp) + Decimal("0.1")),
                    "dur": 0.5,
                    "args": {"connection_id": connection},
                },
            ]
        )
    return trace + extra


def test_native_task_queue_correlation_and_error_guards():
    adapter = _npu_flow_functions()
    assert timing.kernel_spans(
        _native_queue_trace(), adapter.is_kernel, 2, kernel_owners=adapter.kernel_owners
    ) == pytest.approx([6.75, 6.75])

    for problem in ("missing_api", "duplicate_api", "missing_queue_end", "wrong_correlation"):
        trace = _native_queue_trace()
        api = next(e for e in trace if e.get("name") == "AscendCL@aclrtLaunchKernelWithArgsArray")
        if problem == "missing_api":
            trace.remove(api)
        elif problem == "duplicate_api":
            trace.append(copy.deepcopy(api))
        elif problem == "missing_queue_end":
            trace.remove(next(e for e in trace if e.get("cat") == "async_task_queue" and e["ph"] == "f"))
        else:
            next(e for e in trace if e.get("cat") == "dequeue")["args"]["correlation_id"] = "unrelated"
        with pytest.raises((ValueError, RuntimeError)):
            timing.kernel_spans(trace, adapter.is_kernel, 2, kernel_owners=adapter.kernel_owners)


def test_timing_measurement_modes_and_input_rotation(monkeypatch):
    for calls in (lambda: None, [], [lambda: None]):
        with pytest.raises(ValueError, match="two independent"):
            timing.measure(calls, None)
    with pytest.raises(ValueError):
        load_platform("unsupported")

    # E2E + profiler rotation and cache flush boundaries.
    calls = []
    clock = iter(range(0, 6000, 1000))
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: (calls.append("clock"), next(clock))[1])

    @contextmanager
    def record(name):
        calls.append("range_start")
        yield
        calls.append("range_end")

    def collect(run, directory):
        run()
        path = directory / "trace.json"
        path.write_text("[]")
        return path

    monkeypatch.setattr(timing.torch.autograd.profiler, "record_function", record)
    monkeypatch.setattr(timing, "kernel_spans", lambda *args, **kwargs: [2.0] * 3)
    adapter = SimpleNamespace(
        runtime=SimpleNamespace(synchronize=lambda: calls.append("sync")),
        collect_trace=collect,
        is_kernel=lambda _: True,
    )
    result = timing.measure(
        [lambda: calls.append("a"), lambda: calls.append("b")],
        adapter,
        warmup=1,
        repeats=3,
        make_flush_buffer=lambda: SimpleNamespace(fill_=lambda i: calls.append(("flush", i))),
        barrier=lambda: calls.append("barrier"),
    )
    assert result["e2e_us"]["samples"] == [1.0] * 3
    clocks = [index for index, call in enumerate(calls) if call == "clock"]
    for start, end, workload in zip(clocks[::2], clocks[1::2], ["b", "a", "b"]):
        assert calls[start + 1 : end] == [workload, "sync"]
    assert "barrier" not in calls[: clocks[-1]]
    assert ("flush", 1) not in calls[: clocks[-1]]
    for sample, start in enumerate((i for i, c in enumerate(calls) if c == "range_start"), 1):
        assert calls[start - 3 : start] == [("flush", sample), "sync", "barrier"]
        assert calls[start + 1 : start + 4] == ["a", "sync", "range_end"]

    # Profiler-only single-workload warmup & sample ordering.
    prof_calls = []

    def prof_collect(run, directory):
        prof_calls.append("capture")
        run()
        path = directory / "trace.json"
        path.write_text("[]")
        return path

    prof_adapter = SimpleNamespace(
        runtime=SimpleNamespace(synchronize=lambda: prof_calls.append("sync")),
        collect_trace=prof_collect,
        is_kernel=lambda _: True,
    )
    monkeypatch.setattr(
        timing.torch.autograd.profiler,
        "record_function",
        contextmanager(lambda _: (prof_calls.append("start"), (yield), prof_calls.append("end"))[1]),
    )
    stateful = timing.StatefulWorkload(lambda: prof_calls.append(0), lambda: prof_calls.append("reset"))
    prof_res = timing.measure(
        [stateful], prof_adapter, timers=["profiler"], warmup=3, repeats=3,
        make_flush_buffer=lambda: SimpleNamespace(fill_=lambda _: prof_calls.append("flush")),
    )
    before = prof_calls[prof_calls.index("capture") + 1 : prof_calls.index("start")]
    assert [v for v in before if isinstance(v, int)] == [0] * 3
    for index, action in enumerate(prof_calls):
        if action == "start":
            assert prof_calls[index - 3:index] == ["reset", "flush", "sync"]
    assert prof_res["profiler_span_us"]["samples"] == [2.0] * 3

    # Adaptive Event timing via mojo_opset.utils.benchmark (single workload allowed; profiler flush untouched).
    monkeypatch.undo()
    event_calls = []
    ev_flushes = []

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self, stream=None):
            event_calls.append("event")

        def synchronize(self):
            event_calls.append("ev_sync")

        def elapsed_time(self, other):
            return 0.010

    monkeypatch.setattr("mojo_opset.utils.benchmark.time.sleep", lambda _s: None)
    event_adapter = SimpleNamespace(
        runtime=SimpleNamespace(Event=Event, synchronize=lambda: event_calls.append("sync"))
    )
    event_res = timing.measure(
        [lambda: event_calls.append("a")],
        event_adapter,
        timers=["event"],
        make_flush_buffer=lambda: pytest.fail("Event must not allocate profiler flush buffer"),
        make_event_flush_buffer=lambda: SimpleNamespace(zero_=lambda: ev_flushes.append("zero")),
        warmup=1,
        repeats=3,
    )
    assert "event_us" in event_res
    assert event_res["event_us"]["median"] == pytest.approx(10.0)
    assert len(event_res["event_us"]["samples"]) >= 3
    assert event_res["event_us"]["plan"]["tier"] == "peak_burst"
    assert event_res["event_us"]["plan"]["batch_per_event"] == 1
    assert ev_flushes

    # Factory mode (fn=None, factory=...) enables Cold-L2 rotated batching for microsecond ops.
    created = 0

    def event_factory():
        nonlocal created
        idx = created
        created += 1
        return lambda: event_calls.append(f"f{idx}")

    factory_res = timing.measure(
        None,
        event_adapter,
        factory=event_factory,
        timers=["event"],
        make_event_flush_buffer=lambda: SimpleNamespace(zero_=lambda: ev_flushes.append("zero")),
        warmup=1,
        repeats=3,
    )
    assert factory_res["event_us"]["plan"]["batch_per_event"] == created > 1
    with pytest.raises(ValueError, match="either workload callables or a factory"):
        timing.measure(None, event_adapter, timers=["event"])
    with pytest.raises(ValueError, match="not both"):
        timing.measure([lambda: None], event_adapter, factory=event_factory, timers=["event"])
    with pytest.raises(ValueError, match="batch must"):
        timing.measure([lambda: None], event_adapter, timers=["event"], batch=0)


@pytest.mark.parametrize("timer", ["event", "e2e"])
def test_stateful_measurement_restores_input_outside_timer(monkeypatch, timer):
    calls = []
    clock = iter(range(0, 6000, 1000))
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: (calls.append("clock"), next(clock))[1])

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self):
            calls.append("clock")

        def elapsed_time(self, other):
            return 0.001

    def make_workload(name):
        ready = False

        def prepare():
            nonlocal ready
            ready = True
            calls.append(("prepare", name))

        def run():
            nonlocal ready
            assert ready
            ready = False
            calls.append(("run", name))

        return timing.StatefulWorkload(run, prepare)

    workloads = [make_workload("a"), make_workload("b")]
    adapter = SimpleNamespace(runtime=SimpleNamespace(Event=Event, synchronize=lambda: calls.append("sync")))
    result = timing.measure(workloads, adapter, timers=[timer], warmup=1, repeats=3)
    assert result[f"{timer}_us"]["samples"] == [1.0] * 3
    clocks = [position for position, call in enumerate(calls) if call == "clock"]
    sampled = clocks[-6:]
    for start, end, name in zip(sampled[::2], sampled[1::2], ("b", "a", "b"), strict=True):
        assert calls[start - 2:start] == [("prepare", name), "sync"]
        expected = [("run", name), "sync"] if timer == "e2e" else [("run", name)]
        assert calls[start + 1:end] == expected

    with pytest.raises(ValueError, match="Event batching is unavailable"):
        timing.measure(workloads, adapter, timers=["event"], warmup=1, repeats=3, batch=2)


def _report(samples=(100, 100, 100)):
    return {
        "schema_version": 2,
        "exitstatus": 0,
        "skipped": [],
        "environment": {"target": "npu.a2", "device_name": "test"},
        "measurement": {
            "cache": {
                "e2e": {"instances": 2, "flush_bytes": 0},
                "profiler": {"instances": 1, "flush_bytes": 768 * 1024**2},
            },
            "repeats": 3,
            "timers": ["profiler", "e2e"],
            "reduction": "span",
        },
        "cases": [
            {
                "id": "case",
                "parameters": {"shape": [128, 1024], "implementation": "triton"},
                "metrics": {name: timing.summarize(list(samples)) for name in ("profiler_span_us", "e2e_us")},
            }
        ],
    }


def _memory_report(peak=150, baseline=100):
    result = _report()
    result["measurement"]["memory"] = "allocator_peak_after_timing_v1"
    result["cases"][0]["memory"] = {
        "baseline_allocated_bytes": baseline,
        "peak_allocated_bytes": peak,
        "incremental_peak_bytes": peak - baseline,
    }
    return result


def test_report_comparison_validation_and_cli_contracts(tmp_path):
    for samples, status in (
        ((90, 90, 90), "improvement"),
        ((110, 110, 110), "regression"),
        ((102, 102, 102), "stable"),
        ((80, 100, 120), "noisy"),
    ):
        current = _report(samples)
        current["cases"][0]["parameters"]["implementation"] = "torch_npu"
        rows = compare_reports(_report(), current)
        assert {row["status"] for row in rows} == {status}
        assert rows[0]["implementations"] == ["triton", "torch_npu"]

    # Cached baseline compatibility.
    cached_base = _report()
    cached_base["environment"].update(torch="2.7.0", torch_npu="2.7.0", triton="3.2.0", runner_id="old")
    cached_curr = copy.deepcopy(cached_base)
    cached_curr["environment"].update(torch="2.7.1", torch_npu="2.7.1", triton="3.2.1", runner_id="current")
    with pytest.raises(ValueError):
        compare_reports(cached_base, cached_curr)
    assert {row["status"] for row in compare_reports(cached_base, cached_curr, cached_baseline=True)} == {"stable"}
    cached_curr["environment"]["target"] = "npu.a5"
    with pytest.raises(ValueError):
        compare_reports(cached_base, cached_curr, cached_baseline=True)

    # Incompatible / malformed report guards.
    for mutate in (
        lambda r: r["environment"].update(changed=True),
        lambda r: r["measurement"].update(changed=True),
        lambda r: r.update(exitstatus=1),
        lambda r: r.update(skipped=["missing"]),
        lambda r: r["cases"].append(copy.deepcopy(r["cases"][0])),
        lambda r: r["cases"][0]["metrics"]["profiler_span_us"]["samples"].__setitem__(0, float("nan")),
        lambda r: r["cases"][0]["parameters"].update(shape=[1]),
        lambda r: r["cases"][0]["metrics"].pop("e2e_us"),
        lambda r: r["cases"][0]["metrics"].update(event_us=timing.summarize([1, 1, 1])),
        lambda r: r.update(schema_version=1),
        lambda r: r["measurement"].update(timers=["event"]),
        lambda r: r["measurement"].update(reduction="sum"),
    ):
        bad = _report()
        mutate(bad)
        with pytest.raises(ValueError):
            compare_reports(_report(), bad)

    # Event-only reports: legacy fixed-batch mismatch and adaptive_event_v2 variable sample counts.
    ev_base = _report()
    ev_base["measurement"].update(timers=["event"], batch=10, cache={"event": {"instances": 2, "flush_bytes": 0}})
    ev_base["cases"][0]["metrics"] = {"event_us": timing.summarize([10, 10, 10])}
    ev_curr = copy.deepcopy(ev_base)
    assert [row["metric"] for row in compare_reports(ev_base, ev_curr)] == ["event_us"]
    ev_curr["measurement"]["batch"] = 20
    with pytest.raises(ValueError, match="Incompatible measurement: batch"):
        compare_reports(ev_base, ev_curr)

    adapt_base = _report()
    adapt_base["measurement"].update(
        timers=["event"],
        event_timer="adaptive_event_v2",
        cache={"event": {"instances": 1, "flush_bytes": 256 * 1024**2}},
        event={
            "regime": "peak",
            "flush_l2": True,
            "warmup_ms": 1000.0,
            "rep_ms": 5000.0,
            "profile": "npu.a5.950pr",
            "calibrated": True,
        },
    )
    adapt_base["cases"][0]["metrics"] = {"event_us": timing.summarize([10.0] * 12)}
    adapt_curr = copy.deepcopy(adapt_base)
    adapt_curr["cases"][0]["metrics"] = {"event_us": timing.summarize([10.0] * 16)}
    assert [row["metric"] for row in compare_reports(adapt_base, adapt_curr)] == ["event_us"]

    adapt_too_few = copy.deepcopy(adapt_base)
    adapt_too_few["cases"][0]["metrics"] = {"event_us": timing.summarize([10.0, 10.0])}
    with pytest.raises(ValueError, match="Invalid or incomplete samples"):
        validate(adapt_too_few)

    adapt_mismatch = copy.deepcopy(adapt_base)
    adapt_mismatch["measurement"]["event"]["regime"] = "sustained"
    with pytest.raises(ValueError, match="Incompatible measurement: event"):
        compare_reports(adapt_base, adapt_mismatch)

    # CLI exit codes, Markdown output & baseline overwrite protection.
    for mode, expected in (("regression", 0), ("noisy", 0), ("missing", 2), ("new", 0)):
        base_r = _report()
        curr_r = _report((110, 110, 110) if mode == "regression" else (80, 100, 120) if mode == "noisy" else (100, 100, 100))
        if mode in ("missing", "new"):
            target_r = base_r if mode == "missing" else curr_r
            extra = copy.deepcopy(target_r["cases"][0])
            extra["id"] = "another"
            target_r["cases"].append(extra)
        old, new, output = tmp_path / "old.json", tmp_path / "new.json", tmp_path / "report.md"
        old.write_text(json.dumps(base_r))
        new.write_text(json.dumps(curr_r))
        assert main([str(old), str(new), "--output", str(output)]) == expected
        assert "Profiler span/sum" in output.read_text()

    protected = tmp_path / "baseline.json"
    original_json = json.dumps(_report())
    protected.write_text(original_json)
    assert main([str(protected), str(protected), "--output", str(protected)]) == 2
    assert protected.read_text() == original_json


def test_stateful_memory_measurement_excludes_reset_allocations():
    state = {"input": 3, "peak": 100}
    inputs = []
    operation_peaks = iter((140, 120))

    def prepare():
        state.update(input=3, peak=999)

    def run():
        inputs.append(state["input"])
        state["input"] *= 2
        state["peak"] = next(operation_peaks)

    def reset_peak(device):
        state["peak"] = 100

    runtime = SimpleNamespace(
        synchronize=lambda: None,
        memory_allocated=lambda device: 100,
        max_memory_allocated=lambda device: state["peak"],
        reset_peak_memory_stats=reset_peak,
    )
    workload = timing.StatefulWorkload(run, prepare)
    measured = measure_memory([workload, workload], SimpleNamespace(runtime=runtime), "fake:1")
    assert inputs == [3, 3]
    assert measured == {"baseline_allocated_bytes": 100, "peak_allocated_bytes": 140, "incremental_peak_bytes": 40}


def test_memory_measurement_and_report_comparison(tmp_path):
    calls = []

    class Output:
        def __del__(self):
            calls.append("free")

    runtime = SimpleNamespace(
        synchronize=lambda: calls.append("sync"),
        memory_allocated=lambda device: 100,
        max_memory_allocated=lambda device: 150,
        reset_peak_memory_stats=lambda device: calls.append(("reset", device)),
    )
    measured = measure_memory([lambda: (calls.append("run"), Output())[1]] * 2, SimpleNamespace(runtime=runtime), "fake:1")
    assert calls == ["sync", ("reset", "fake:1"), "run", "sync", "free", "run", "sync", "free"]
    assert measured == _memory_report()["cases"][0]["memory"]

    allocated_bytes = [100]

    class CyclicTensor:
        def __init__(self, size):
            self.size = size
            self.peer = None
            allocated_bytes[0] += size

        def __del__(self):
            allocated_bytes[0] -= self.size

    def leak_cycle():
        left, right = CyclicTensor(64), CyclicTensor(64)
        left.peer = right
        right.peer = left

    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        leak_cycle()
        assert allocated_bytes[0] == 228
        cyclic_runtime = SimpleNamespace(
            synchronize=lambda: None,
            memory_allocated=lambda device: allocated_bytes[0],
            max_memory_allocated=lambda device: allocated_bytes[0] + 50,
            reset_peak_memory_stats=lambda device: None,
        )
        cleaned = measure_memory(lambda: None, SimpleNamespace(runtime=cyclic_runtime), "fake:0")
    finally:
        if was_gc_enabled:
            gc.enable()
    assert cleaned == _memory_report()["cases"][0]["memory"]

    with pytest.raises(RuntimeError, match="memory_allocated"):
        measure_memory(lambda: None, SimpleNamespace(runtime=SimpleNamespace()), "fake")

    for mutate in (
        lambda r: r["cases"][0]["memory"].pop("peak_allocated_bytes"),
        lambda r: r["cases"][0]["memory"].update(baseline_allocated_bytes=-1),
        lambda r: r["cases"][0]["memory"].update(baseline_allocated_bytes=True),
        lambda r: r["cases"][0]["memory"].update(incremental_peak_bytes=99),
        lambda r: r["measurement"].pop("memory"),
    ):
        bad = _memory_report()
        mutate(bad)
        with pytest.raises(ValueError):
            validate(bad)

    for peak, status in ((150, "stable"), (200, "regression"), (120, "improvement")):
        rows = compare_reports(_memory_report(), _memory_report(peak))
        memory = [row for row in rows if row["metric"].endswith("bytes")]
        assert len(memory) == 2 and {row["status"] for row in memory} == {status}
        assert "Device memory" in markdown(rows, _memory_report(), _memory_report(peak))

    zero_rows = compare_reports(_memory_report(100), _memory_report(150))
    inc_row = next(row for row in zero_rows if row["metric"] == "incremental_peak_bytes")
    assert inc_row["status"] == "regression" and inc_row["delta_percent"] is None
    assert "N/A" in markdown(zero_rows, _memory_report(100), _memory_report(150))
    assert all(row["status"] == "stable" for row in compare_reports(_memory_report(100), _memory_report(100)))
    with pytest.raises(ValueError, match="Incompatible measurement"):
        compare_reports(_report(), _memory_report())

    old, new = tmp_path / "mem_old.json", tmp_path / "mem_new.json"
    old.write_text(json.dumps(_memory_report()))
    new.write_text(json.dumps(_memory_report(200)))
    assert main([str(old), str(new)]) == 0


def test_pytest_options_session_hooks_and_tensor_release(tmp_path):
    from tests.conftest import pytest_addoption
    from tests.performance.conftest import pytest_configure
    from tests.performance.conftest import pytest_runtest_makereport
    from tests.performance.conftest import pytest_runtest_teardown
    from tests.performance.conftest import pytest_sessionfinish

    option_defs = {}
    parser = SimpleNamespace()
    parser.getgroup = lambda _: parser
    parser.addoption = lambda name, **kwargs: option_defs.update({name: kwargs})
    pytest_addoption(parser)
    assert option_defs["--mojo-implementation"]["default"] is None
    assert option_defs["--perf-output"]["default"] == "tests/performance/results/current.json"
    assert option_defs["--perf-instances"]["default"] >= 2
    assert option_defs["--perf-regime"]["default"] == "peak"
    assert option_defs["--perf-flush-l2"]["default"] is True

    for problem in ("output", "xdist", "warmup_ms", "rep_ms", "e2e_instances"):
        defaults = {name: kw.get("default") for name, kw in option_defs.items()}
        defaults["--perf-output"] = str(tmp_path / ("current.md" if problem == "output" else "current.json"))
        if problem == "warmup_ms":
            defaults["--perf-warmup-ms"] = -1.0
        elif problem == "rep_ms":
            defaults["--perf-rep-ms"] = 0.0
        elif problem == "e2e_instances":
            defaults["--perf-timers"] = "e2e"
            defaults["--perf-instances"] = 1
        cfg = SimpleNamespace(getoption=defaults.get, option=SimpleNamespace(collectonly=False))
        if problem == "xdist":
            cfg.option.numprocesses = 2
        with pytest.raises(pytest.UsageError):
            pytest_configure(cfg)

    # Event-only and Profiler-only allow single-instance execution.
    for solo_timer in ("profiler", "event"):
        defaults = {name: kw.get("default") for name, kw in option_defs.items()}
        defaults["--perf-output"] = str(tmp_path / f"{solo_timer}.json")
        defaults["--perf-timers"] = solo_timer
        defaults["--perf-instances"] = 1
        cfg = SimpleNamespace(getoption=defaults.get, option=SimpleNamespace(collectonly=False))
        pytest_configure(cfg)

    for exitstatus in (0, 1):
        out_file = tmp_path / f"report_{exitstatus}.json"
        cfg = SimpleNamespace(
            _mojo_perf_report=_report(),
            getoption={"--perf-output": str(out_file)}.get,
            pluginmanager=SimpleNamespace(getplugin=lambda _: None),
        )
        session = SimpleNamespace(config=cfg, exitstatus=exitstatus)
        pytest_sessionfinish(session, exitstatus)
        assert json.loads(out_file.read_text())["exitstatus"] == exitstatus

    references = []

    def factory():
        tensor = torch.ones(4)
        references.append(weakref.ref(tensor))
        return lambda: tensor.square()

    def collect(run, directory):
        run()
        path = directory / "trace.json"
        path.write_text(json.dumps([{"ph": "X", "name": f"mojo_perf_sample_{i}", "ts": i * 10, "dur": 5} for i in range(3)]))
        return path

    adapter = SimpleNamespace(
        runtime=SimpleNamespace(synchronize=lambda: None), collect_trace=collect, is_kernel=lambda _: False
    )
    with pytest.raises(RuntimeError, match="No device kernels") as failure:
        timing.measure([factory(), factory()], adapter, timers=["profiler"], warmup=1, repeats=3)
    assert all(ref() is not None for ref in references)
    message = str(failure.value)
    item = SimpleNamespace(
        config=SimpleNamespace(_mojo_perf_report={"skipped": []}),
        path=Path("tests/performance/functions/test_activation.py"),
    )
    hook = pytest_runtest_makereport(item, SimpleNamespace(excinfo=failure))
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(SimpleNamespace(get_result=lambda: SimpleNamespace(failed=True, skipped=False)))
    assert all(ref() is None for ref in references)
    assert str(failure.value) == message and failure.value.__traceback__ is not None

    class CyclicNode:
        pass

    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        def make_cycle():
            left, right = CyclicNode(), CyclicNode()
            left.peer, right.peer = right, left
            return weakref.ref(left)

        cycle_ref = make_cycle()
        assert cycle_ref() is not None
        teardown = pytest_runtest_teardown(item)
        next(teardown)
        with pytest.raises(StopIteration):
            teardown.send(None)
        assert cycle_ref() is None
    finally:
        if was_gc_enabled:
            gc.enable()

    import os
    import pwd
    import tests.conftest as root_conftest

    entry = pwd.getpwuid(os.getuid())
    assert entry.pw_uid == os.getuid()
    missing_uid = 2_147_483_646
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("USER", "mojo-opset")
        fallback = root_conftest._safe_getpwuid(missing_uid)
        assert (fallback.pw_name, fallback.pw_uid, fallback.pw_dir) == ("mojo-opset", missing_uid, "/tmp")
        mp.delenv("USER", raising=False)
        mp.delenv("LOGNAME", raising=False)
        assert root_conftest._safe_getpwuid(missing_uid).pw_name == f"uid_{missing_uid}"
