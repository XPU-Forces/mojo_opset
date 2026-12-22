# Performance testing

```sh
pytest tests/performance
pytest tests/performance -k rms_norm --mojo-implementation triton
pytest tests/performance --perf-timers event --perf-regime peak --perf-output peak.json
pytest tests/performance --perf-timers event --perf-regime sustained --no-perf-flush-l2 --perf-output hot.json
pytest tests/performance --perf-timers e2e --perf-output after.json
```

The suite measures public functions/modules, not every implementation automatically.
Select cases with pytest paths or `-k`; list them with `--collect-only -q`.
Use an idle device and run revisions serially, without pytest-xdist.

Each run uses the configured implementation, or the one selected by
`--mojo-implementation`. Compare implementations in separate runs. Unsupported
providers are skipped; missing libraries for a registered provider remain failures.
Skipped reports cannot be promoted as complete comparison baselines.

Cases cover a range of workload sizes, including long attention sequences.
The full suite is expensive; select files or cases for development.
Forward, backward, and combined forward/backward are
reported separately. Input construction and saved backward graphs are outside
the timed region; legacy hardware-specific MFU estimates are not reported.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--mojo-target` | Detected | Target configuration, e.g. `npu.a2`; does not select a physical card |
| `--mojo-implementation` | Target config | Exact implementation for all selected cases |
| `--perf-device` | `0` | Logical device index within the visible devices |
| `--perf-timers` | `profiler,e2e` | Comma-separated `profiler`, `e2e`, or `event` |
| `--perf-warmup` | `10` | Warmup calls, at least 1 |
| `--perf-repeats` | `20` | Samples per timer, at least 3 |
| `--perf-instances` | `2` | Independent input/state instances for E2E rotation (at least 2 for E2E; Profiler and Event use 1) |
| `--perf-regime` | `peak` | Adaptive Event timing regime: `peak` (unthrottled clock) or `sustained` (continuous TDP steady-state) |
| `--perf-flush-l2` / `--no-perf-flush-l2` | `True` | Flush L2 before each measured sample for Event and Profiler timers |
| `--perf-warmup-ms` | `1000.0` | Warmup duration (ms) for Event `sustained` regime |
| `--perf-rep-ms` | `5000.0` | Measurement duration (ms) for Event `sustained` regime |
| `--perf-output` | `tests/performance/results/current.json` | JSON output, overwritten each run |

`MOJO_ACCURACY_IMPLEMENTATION` is no longer used. Select implementations through
config (including `MOJO_OPS_CONFIG_PATH`) or `--mojo-implementation`.

## Measurements

- **Profiler:** time from the first device kernel's start to the last kernel's
  end for one call, including gaps. Reports include individual kernel details;
  NPU backward kernels launched by autograd worker threads are included.
- **E2E:** host wall time for one call followed by device synchronization.
- **Event (`adaptive_event_v2`):** pure-PyTorch adaptive current-stream Event
  timing powered by `mojo_opset.utils.benchmark`, with built-in calibrated
  hardware profiles (`npu.a5.950pr`, `npu.a2.910b2`, and a conservative
  `default` fallback for other PyTorch accelerators). Supports orthogonal
  `--perf-regime {peak,sustained}` and `--perf-flush-l2 / --no-perf-flush-l2`
  controls, automatic microsecond hot-L2 batching and factory-backed Cold-L2
  rotated-instance batching, DVFS-aware burst/paced scheduling, and low-outlier
  filtering.
- **Memory:** allocator peak/incremental memory, measured separately after timing.
  Allocations outside PyTorch's allocator may not be visible.

Each input instance is initialized before measurement, and warmup is excluded.
Profiler warms and measures one workload instance; when `--perf-flush-l2` is
enabled (default), it fills a separate 4×L2 buffer (768 MiB if the device
reports no positive L2 size), synchronizes the device and, for multi-rank
workloads, completes a host barrier.
Event warms and measures one workload instance by default; when `--perf-flush-l2`
is enabled, it clears `>= 2×L2` via an `int32` `zero_()` buffer sized from device
properties and the hardware timing profile, and for sub-25 µs workloads constructed
via `factory` it automatically rotates `K` disjoint instances per Event pair behind
a backlogged L2 flush to amortize fixed Event overhead without polluting Cold-L2
semantics.
E2E rotates through the configured instances without flushing L2.
Reports record the instance count, flush size, and Event regime/profile in
`measurement`.
Stateful workloads must reset or otherwise bound state across repeated calls.

## Standalone Python benchmarking API

For standalone tuning scripts outside pytest, use `mojo_opset.utils.benchmark`
directly:

```python
from mojo_opset.utils.benchmark import BenchmarkOptions, measure, measure_comparison

timing = measure(fn, BenchmarkOptions(regime="peak", flush_l2=True))
# Enable Cold-L2 rotated-instance batching for sub-25 us ops by passing fn=None with factory:
tiny = measure(None, BenchmarkOptions(regime="peak", flush_l2=True), factory=make_fn)
comp = measure_comparison({"baseline": fn_a, "candidate": fn_b}, BenchmarkOptions(regime="sustained"))
```

## Comparing revisions

Measure both revisions on the same device and software stack, with matching cases
and measurement settings. No baseline is committed to the repository.

```sh
# Run in the respective revision checkouts, serially.
pytest tests/performance --perf-output /tmp/before.json
pytest tests/performance --perf-output /tmp/after.json
python scripts/compare_perf.py /tmp/before.json /tmp/after.json --output /tmp/comparison.md
```

The script prints and optionally saves a Markdown comparison of latency and
memory. The threshold defaults to 5% (`--threshold-percent`). Regressions and
noisy results are report-only; invalid, incompatible or missing results fail.
