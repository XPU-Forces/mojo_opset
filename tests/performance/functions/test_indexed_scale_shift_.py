import json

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


@pytest.mark.api("functions.indexed_scale_shift_")
@pytest.mark.parametrize("rows,text_rows,counts", MODEL_CASES)
def test_indexed_scale_shift(perf_environment, request, tmp_path, rows, text_rows, counts):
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

    # The suite's standard case rows describe the selected session-wide timers.
    # Record this dedicated cold-only measurement separately in the same JSON.
    report = request.config._mojo_perf_report.setdefault(
        "indexed_scale_shift_cold_l2", {"flush_bytes": FLUSH_BYTES, "warmup": warmup, "repeats": repeats, "cases": []}
    )
    report["cases"].append({
        "scene": request.node.callspec.id,
        "shape": [rows, x.shape[1]],
        "condition_counts": counts,
        "implementation": selected,
        "device_us": summarize(samples),
        "kernels": kernels,
    })
