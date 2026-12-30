"""Per-call profiler span/sum, adaptive stream events and synchronized wall latency."""

import json
import math
import re
import statistics
import tempfile
import time

from decimal import Decimal
from pathlib import Path

import torch

from mojo_opset.utils import benchmark as benchmark_utils

SAMPLE_PREFIX = "mojo_perf_sample_"


def summarize(samples):
    if not samples or any(not math.isfinite(value) or value <= 0 for value in samples):
        raise ValueError("Timing samples must be finite and positive")
    ordered = sorted(samples)
    median = statistics.median(ordered)
    return {
        "median": median,
        "p10": ordered[int((len(ordered) - 1) * 0.1)],
        "p90": ordered[int((len(ordered) - 1) * 0.9)],
        "mad": statistics.median(abs(value - median) for value in ordered),
        "samples": samples,
    }


def kernel_spans(
    trace, is_kernel, repeats, *, reduction="span", selectors=(), match="contains", details=None, kernel_owners=None
):
    """Group kernels by platform correlation, or synchronized ranges on a shared clock."""
    events = trace if isinstance(trace, list) else trace["traceEvents"]
    ranges = {}
    kernels = []
    origin = next((Decimal(str(e["ts"])) for e in events if e.get("ph") == "X"), Decimal(0))
    for event_index, event in enumerate(events):
        if event.get("ph") != "X":
            continue
        # NPU timestamps may be absolute microseconds encoded as decimal strings.
        start = float(Decimal(str(event["ts"])) - origin)
        duration = float(event.get("dur", 0))
        if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid trace timestamp/duration")
        end = start + duration
        name = event.get("name", "")
        if name.startswith(SAMPLE_PREFIX):
            if name in ranges:
                raise ValueError(f"Duplicate profiler range: {name}")
            ranges[name] = (start, end, event)
        elif is_kernel(event):
            kernels.append((start, end, name, event_index))
    if len(ranges) != repeats:
        raise RuntimeError(f"Expected {repeats} measurement ranges; profiler returned {len(ranges)}")
    owners = kernel_owners(events, {name: value[2] for name, value in ranges.items()}) if kernel_owners else None
    samples = []
    for index in range(repeats):
        sample_name = f"{SAMPLE_PREFIX}{index}"
        lower, upper, _ = ranges[sample_name]
        selected = [
            (start, end, name)
            for start, end, name, event_index in kernels
            if (owners.get(event_index) == sample_name if owners is not None else lower <= start and end <= upper)
        ]
        if not selected:
            raise RuntimeError(f"No device kernels in sample {index}; check profiler support and the platform adapter")
        if selectors:
            matches = lambda name, selector: (
                name == selector
                if match == "exact"
                else selector in name
                if match == "contains"
                else re.search(selector, name)
            )
            for selector in selectors:
                if not any(matches(name, selector) for _, _, name in selected):
                    raise ValueError(
                        f"Kernel selector {selector!r} missing in sample {index}; "
                        f"available: {sorted({name for _, _, name in selected})}"
                    )
            selected = [event for event in selected if any(matches(event[2], selector) for selector in selectors)]
        origin = min(start for start, _, _ in selected)
        if details is not None:
            details.append(
                [
                    {"name": name, "start_us": start - origin, "duration_us": end - start}
                    for start, end, name in selected
                ]
            )
        samples.append(
            sum(end - start for start, end, _ in selected)
            if reduction == "sum"
            else max(end for _, end, _ in selected) - origin
        )
    return samples


def measure(
    fn,
    adapter,
    *,
    warmup=10,
    repeats=20,
    timers=("profiler", "e2e"),
    batch=1,
    make_flush_buffer=None,
    barrier=None,
    reduction="span",
    selectors=(),
    match="contains",
    factory=None,
    instances=None,
    event_options=None,
    event_device=None,
    event_flush_bytes=None,
    make_event_flush_buffer=None,
):
    if warmup < 1 or repeats < 3:
        raise ValueError("warmup must be >= 1 and repeats >= 3")
    if not timers or len(set(timers)) != len(timers) or set(timers) - {"profiler", "event", "e2e"}:
        raise ValueError("Choose distinct profiler, event and/or e2e timers")
    if batch < 1:
        raise ValueError("batch must be >= 1")
    if reduction not in ("span", "sum") or match not in ("exact", "contains", "regex"):
        raise ValueError("Invalid profiler reduction or selector match mode")
    if "profiler" not in timers and (selectors or reduction != "span"):
        raise ValueError("Kernel selection/reduction requires profiler timing")
    if match == "regex":
        for selector in selectors:
            re.compile(selector)
    if fn is None and factory is None:
        raise ValueError("Provide either workload callables or a factory")
    if fn is not None and factory is not None:
        raise ValueError("Provide either workload callables or a factory, not both")
    if factory is not None and not callable(factory):
        raise ValueError("factory must be callable")
    if instances is not None and (isinstance(instances, bool) or not isinstance(instances, int) or instances < 1):
        raise ValueError("instances must be a positive integer")

    owned = []
    if factory is not None:
        if "e2e" in timers or "profiler" in timers:
            needed = instances if instances is not None else (2 if "e2e" in timers else 1)
            if "e2e" in timers and needed < 2:
                raise ValueError("rotate requires at least two independent callables")
            owned = [factory() for _ in range(needed)]
            if not all(callable(function) for function in owned):
                raise ValueError("factory() must return a callable workload")
        functions = owned
    else:
        functions = list(fn) if isinstance(fn, (list, tuple)) else []
        if "e2e" not in timers:
            functions = functions[:1]
            if not functions or not callable(functions[0]):
                raise ValueError("Requested timers require at least 1 callable workload(s)")
        elif len(functions) < 2 or not all(callable(function) for function in functions):
            raise ValueError("rotate requires at least two independent callables")
    cursor = 0

    def invoke():
        nonlocal cursor
        function = functions[cursor % len(functions)]
        cursor += 1
        return function()

    synchronize = adapter.runtime.synchronize

    if "e2e" in timers or "profiler" in timers:
        for function in functions:
            function()  # Initialize every rotated instance, including saved backward state.
        for _ in range(warmup):
            invoke()
        synchronize()  # Includes lazy imports, JIT and autotuning, all outside measurement.

    metrics = {}
    if "e2e" in timers:
        e2e = []
        for _ in range(repeats):
            synchronize()
            start = time.perf_counter_ns()
            result = invoke()
            synchronize()
            e2e.append((time.perf_counter_ns() - start) / 1000)
            del result
        metrics["e2e_us"] = summarize(e2e)

    if "event" in timers:
        options = benchmark_utils.BenchmarkOptions() if event_options is None else event_options
        metrics["event_us"] = benchmark_utils.measure(
            None if factory is not None else functions[0],
            options,
            factory=factory,
            device=event_device,
            runtime=adapter.runtime,
            flush_bytes=event_flush_bytes,
            make_flush_buffer=make_event_flush_buffer,
            barrier=barrier,
        ).to_metric_us()

    def profile_samples():
        profile_fn = functions[0]
        flush_buffer = make_flush_buffer() if make_flush_buffer is not None else None
        for _ in range(warmup):
            profile_fn()
        synchronize()
        for index in range(repeats):
            if flush_buffer is not None:
                flush_buffer.fill_(index + 1)
            synchronize()
            if barrier is not None:
                barrier()
            with torch.autograd.profiler.record_function(f"{SAMPLE_PREFIX}{index}"):
                result = profile_fn()
                synchronize()
            del result

    if "profiler" in timers:
        details = []
        with tempfile.TemporaryDirectory(prefix="mojo-perf-") as directory:
            trace_path = adapter.collect_trace(profile_samples, Path(directory))
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            samples = kernel_spans(
                trace,
                adapter.is_kernel,
                repeats,
                reduction=reduction,
                selectors=selectors,
                match=match,
                details=details,
                kernel_owners=getattr(adapter, "kernel_owners", None),
            )
        metrics[f"profiler_{reduction}_us"] = {**summarize(samples), "kernels": details}
    return metrics
