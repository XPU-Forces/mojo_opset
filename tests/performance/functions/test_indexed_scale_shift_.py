import hashlib
import time
from functools import partial
from pathlib import Path

import pytest
import torch

from mojo_opset import functions
from tests._fixtures import check_implementation
from tests.functions.test_indexed_scale_shift_ import MODEL_CASES
from tests.functions.test_indexed_scale_shift_ import make_model_inputs
from tests.performance.memory import measure_memory
from tests.performance.timing import measure
from tests.performance.timing import summarize


OP = "indexed_scale_shift_"
KERNEL = "_indexed_scale_shift_kernel"


class _RestoreAndFlush:
    """Restore the in-place input before measure() evicts L2 and opens its profiler range."""

    def __init__(self, original, x, eviction):
        self.original = original
        self.x = x
        self.eviction = eviction
        self.prepared = False

    def fill_(self, value):
        self.x.copy_(self.original)
        self.eviction.fill_(value)
        self.prepared = True


def _profile(call, prepare, adapter, settings):
    def run():
        # Only measured samples receive the framework's fill_ call.
        if not prepare.prepared:
            prepare.fill_(1)
        prepare.prepared = False
        return call()

    metrics = measure(
        [run], adapter, timers=["profiler"], make_flush_buffer=lambda: prepare,
        warmup=settings["warmup"], repeats=settings["repeats"],
    )
    for sample in metrics["profiler_span_us"]["kernels"]:
        assert len(sample) == 1 and KERNEL in sample[0]["name"], sample
    return metrics


def _measure_rotating(timer, calls, preparations, runtime, settings):
    # Event and wall timers have no pre-sample callback in measure().
    if timer == "event":
        start, end = runtime.Event(enable_timing=True), runtime.Event(enable_timing=True)
        start.record()
        end.record()
    samples = []
    for step in range(settings["warmup"] + settings["repeats"]):
        index = step % len(calls)
        call = calls[index]
        preparations[index].fill_(step + 1)
        runtime.synchronize()
        if timer == "event":
            start.record()
            call()
            end.record()
            runtime.synchronize()
            elapsed = start.elapsed_time(end) * 1000
        else:
            begin = time.perf_counter_ns()
            call()
            runtime.synchronize()
            elapsed = (time.perf_counter_ns() - begin) / 1000
        if step >= settings["warmup"]:
            samples.append(elapsed)
    return summarize(samples)


def _measure_cold(adapter, device, settings, flush_bytes, rows, text_rows, counts):
    eviction = torch.empty(flush_bytes // 4, dtype=torch.float32, device=device)
    calls, preparations = [], []
    for _ in range(max(policy["instances"] for policy in settings["cache"].values())):
        original, shift, scale, indices = make_model_inputs(rows, text_rows, counts, device)
        x = torch.empty_like(original)
        preparations.append(_RestoreAndFlush(original, x, eviction))
        calls.append(partial(functions.indexed_scale_shift_, x, shift, scale, indices, implementation="triton"))

    metrics = {}
    for timer in settings["timers"]:
        if timer == "profiler":
            metrics.update(_profile(calls[0], preparations[0], adapter, settings))
        else:
            metrics[f"{timer}_us"] = _measure_rotating(timer, calls, preparations, adapter.runtime, settings)

    # Keep the eviction buffer out of the separate allocator measurement.
    for prepare in preparations:
        prepare.x.copy_(prepare.original)
    return metrics, calls, list(x.shape)


@pytest.mark.api("functions.indexed_scale_shift_")
@pytest.mark.parametrize("rows,text_rows,counts", MODEL_CASES)
def test_indexed_scale_shift(perf_environment, request, rows, text_rows, counts):
    adapter, device, target, implementation = perf_environment
    selected = check_implementation((OP,), implementation, target)[OP]
    if selected != "triton":
        pytest.skip("Indexed scale/shift cold-L2 benchmark requires the Triton provider")

    report = request.config._mojo_perf_report
    settings = report["measurement"]
    cache = settings["cache"]
    l2 = report["environment"]["l2_bytes"]
    if "profiler" in cache:
        flush_bytes = cache["profiler"]["flush_bytes"]
    else:
        flush_bytes = 4 * l2 if l2 is not None and l2 > 0 else 768 * 1024**2
    metrics, calls, shape = _measure_cold(adapter, device, settings, flush_bytes, rows, text_rows, counts)
    report["cases"].append({
        "id": request.node.nodeid,
        "parameters": {
            "op": OP,
            "shape": shape,
            "text_rows": text_rows,
            "condition_counts": counts,
            "dtype": "bfloat16",
            "phase": "forward",
            "implementation": selected,
            "restore_input_each_sample": True,
            "flush_bytes_per_sample": flush_bytes,
            "workload_sha256": hashlib.sha256(Path(request.node.path).read_bytes()).hexdigest(),
        },
        "metrics": metrics,
        "memory": measure_memory(calls, adapter, device),
    })
