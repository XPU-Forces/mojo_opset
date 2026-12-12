import hashlib
import json
from pathlib import Path

import pytest
import torch

from mojo_opset import functions
from tests._fixtures import check_implementation
from tests.functions.test_indexed_scale_shift_ import MODEL_CASES
from tests.functions.test_indexed_scale_shift_ import make_model_inputs
from tests.performance.timing import SAMPLE_PREFIX
from tests.performance.timing import kernel_spans
from tests.performance.timing import summarize


OP = "indexed_scale_shift_"
KERNEL = "_indexed_scale_shift_kernel"
FLUSH_BYTES = 1024**3


@pytest.fixture(scope="module")
def cold_l2_cases(pytestconfig, perf_environment):
    # The session report can also contain other operators with a different
    # timer or eviction policy. This file describes only the six cold cases.
    common = pytestconfig._mojo_perf_report
    output = Path(pytestconfig.getoption("--perf-output"))
    output = output.with_name(f"{output.stem}.indexed-scale-shift-cold-l2.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 2,
        "created_at": common["created_at"],
        "revision": common["revision"],
        "host": common["host"],
        "environment": common["environment"],
        "measurement": {
            "timers": ["profiler"],
            "profiler_timer": common["measurement"]["profiler_timer"],
            "batch": 1,
            "reduction": "span",
            "cache": {"profiler": {"instances": 1, "flush_bytes": FLUSH_BYTES, "restore_input_each_sample": True}},
            "warmup": pytestconfig.getoption("--perf-warmup"),
            "repeats": pytestconfig.getoption("--perf-repeats"),
            "harness_sha256": common["measurement"]["harness_sha256"],
        },
        "exitstatus": int(pytest.ExitCode.TESTS_FAILED),
        "cases": [],
        "skipped": [],
    }

    def write_report():
        staging = output.with_suffix(".json.tmp")
        staging.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staging.replace(output)

    # Replace any previous successful report before collecting new samples.
    write_report()
    yield report["cases"]
    if len(report["cases"]) == len(MODEL_CASES):
        report["exitstatus"] = int(pytest.ExitCode.OK)
    write_report()


@pytest.mark.api("functions.indexed_scale_shift_")
@pytest.mark.parametrize("rows,text_rows,counts", MODEL_CASES)
def test_indexed_scale_shift(perf_environment, cold_l2_cases, request, tmp_path, rows, text_rows, counts):
    adapter, device, target, implementation = perf_environment
    selected = check_implementation((OP,), implementation, target)[OP]
    if selected != "triton":
        pytest.skip("Indexed scale/shift cold-L2 benchmark requires the Triton provider")

    warmup = request.config.getoption("--perf-warmup")
    repeats = request.config.getoption("--perf-repeats")
    pristine, shift, scale, indices = make_model_inputs(rows, text_rows, counts, device)
    x = pristine.clone()
    eviction = torch.zeros(FLUSH_BYTES // 4, dtype=torch.float32, device=device)
    synchronize = adapter.runtime.synchronize

    def run():
        functions.indexed_scale_shift_(x, shift, scale, indices, implementation=selected)

    for _ in range(warmup):
        x.copy_(pristine)
        run()
    synchronize()

    def capture_samples():
        for index in range(repeats):
            x.copy_(pristine)
            eviction.add_(1.0)
            synchronize()
            with torch.autograd.profiler.record_function(f"{SAMPLE_PREFIX}{index}"):
                run()
                synchronize()

    trace_path = adapter.collect_trace(capture_samples, tmp_path)
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    kernels = []
    samples = kernel_spans(
        trace, adapter.is_kernel, repeats, details=kernels,
        kernel_owners=getattr(adapter, "kernel_owners", None),
    )
    for sample in kernels:
        assert len(sample) == 1 and KERNEL in sample[0]["name"], sample

    cold_l2_cases.append({
        "id": request.node.nodeid,
        "parameters": {
            "op": OP,
            "shape": [rows, x.shape[1]],
            "text_rows": text_rows,
            "condition_counts": counts,
            "dtype": "bfloat16",
            "phase": "forward",
            "implementation": selected,
            "workload_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "metrics": {"profiler_span_us": {**summarize(samples), "kernels": kernels}},
    })
