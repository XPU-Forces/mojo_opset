"""Backend-agnostic PyTorch Event benchmarking with hardware-calibrated timing profiles."""

from __future__ import annotations

import math
import statistics
import time
import warnings

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from typing import Any
from typing import Literal

import torch

from .target import Target
from .target import TargetLike
from .target import detect_target
from .target import get_torch_device

Regime = Literal["peak", "sustained"]
TimingTier = Literal["sustained", "peak_burst", "peak_paced", "peak_ultra_long"]
ReturnMode = Literal["min", "max", "mean", "median"]
Workload = Callable[[], object] | Sequence[Callable[[], object]]
WorkloadFactory = Callable[[], Callable[[], object]]


@dataclass(frozen=True)
class TimingProfile:
    """Hardware-specific calibration parameters for adaptive Event timing."""

    name: str
    calibrated: bool = False
    default_l2_bytes: int = 256 * 1024 * 1024
    l2_flush_multiplier: float = 2.0
    min_flush_bytes: int = 256 * 1024 * 1024
    estimate_iters: int = 8
    event_batch_size: int = 1_024
    low_outlier_ratio: float = 0.1
    hot_batch_target_ms: float = 0.5
    hot_min_batch_iters: int = 10
    cold_batch_target_ms: float = 0.025
    cold_min_batch_iters: int = 4
    cold_max_batch_iters: int = 16
    cold_max_flush_budget_ms: float = 3.0
    cold_max_extra_memory_bytes: int = 64 * 1024 * 1024
    peak_cold_small_threshold_ms: float = 1.0
    peak_hot_small_threshold_ms: float = 3.0
    peak_mid_kernel_dvfs_ms: float = 45.0
    peak_burst_target_ms: float = 18.0
    peak_burst_sleep_ms: float = 50.0
    peak_burst_count: int = 4
    peak_burst_discard: int = 4
    peak_medium_warmups: int = 3
    peak_medium_iters: int = 12
    peak_medium_sleep_ratio: float = 2.5
    peak_medium_min_sleep_ms: float = 20.0
    peak_medium_max_sleep_ms: float | None = None
    peak_ultra_long_warmups: int = 1
    peak_ultra_long_iters: int = 4
    peak_ultra_long_sleep_ms: float = 500.0

    def __post_init__(self) -> None:
        if not self.name or self.default_l2_bytes <= 0 or self.min_flush_bytes <= 0:
            raise ValueError("TimingProfile requires non-empty name and positive cache sizes")
        if self.cold_max_batch_iters < self.cold_min_batch_iters or self.peak_medium_iters < 3:
            raise ValueError("Invalid batch or iteration bounds in TimingProfile")
        if self.peak_medium_max_sleep_ms is not None and self.peak_medium_max_sleep_ms < self.peak_medium_min_sleep_ms:
            raise ValueError("peak_medium_max_sleep_ms must be >= peak_medium_min_sleep_ms")


# Empirically calibrated hardware profiles:
# - npu.a5.950pr (128 MiB L2): 256 MiB flush (~180 us), ~45 ms unthrottled window, 15..45 ms recovery.
_A5_950PR_PROFILE = TimingProfile(
    name="npu.a5.950pr",
    calibrated=True,
    default_l2_bytes=128 * 1024 * 1024,
    min_flush_bytes=256 * 1024 * 1024,
    hot_batch_target_ms=0.2,
    peak_cold_small_threshold_ms=0.5,
    peak_burst_sleep_ms=45.0,
    peak_medium_min_sleep_ms=15.0,
    peak_ultra_long_sleep_ms=1_000.0,
)

# - npu.a2.910b2 (192 MiB L2): 384 MiB flush (~250 us), ~200 ms unthrottled window (1800 MHz);
#   recovers in 25..50 ms, but sleeping >= 500 ms downclocks to 800 MHz idle -> cap sleep at 200 ms.
_A2_910B2_PROFILE = TimingProfile(
    name="npu.a2.910b2",
    calibrated=True,
    default_l2_bytes=192 * 1024 * 1024,
    min_flush_bytes=384 * 1024 * 1024,
    peak_cold_small_threshold_ms=5.0,
    peak_hot_small_threshold_ms=10.0,
    peak_mid_kernel_dvfs_ms=200.0,
    peak_burst_target_ms=60.0,
    peak_medium_sleep_ratio=1.0,
    peak_medium_min_sleep_ms=25.0,
    peak_medium_max_sleep_ms=200.0,
    peak_ultra_long_sleep_ms=200.0,
)

_DEFAULT_PROFILE = TimingProfile(name="default", calibrated=False)

_TIMING_PROFILES: dict[str, TimingProfile] = {
    "default": _DEFAULT_PROFILE,
    "npu.a5.950pr": _A5_950PR_PROFILE,
    "npu.a5": replace(_A5_950PR_PROFILE, name="npu.a5", calibrated=False),
    "npu.a2.910b2": _A2_910B2_PROFILE,
    "npu.a2": replace(_A2_910B2_PROFILE, name="npu.a2", calibrated=False),
}


def resolve_timing_profile(target: TargetLike | TimingProfile | None = None) -> TimingProfile:
    """Resolve a built-in TimingProfile from a Target, target string, or auto-detected hardware."""
    if isinstance(target, TimingProfile):
        return target
    if target is None:
        try:
            parsed = detect_target()
        except Exception:
            return _DEFAULT_PROFILE
    elif isinstance(target, str):
        key = target.strip().lower()
        if key in _TIMING_PROFILES:
            return _TIMING_PROFILES[key]
        parsed = Target.parse(key)
    else:
        parsed = Target.parse(target)
    for candidate in (parsed.key, parsed.arch_key, parsed.platform):
        if candidate in _TIMING_PROFILES:
            return _TIMING_PROFILES[candidate]
    return _DEFAULT_PROFILE


@dataclass(frozen=True)
class BenchmarkOptions:
    """Options controlling adaptive PyTorch Event benchmarking."""

    regime: Regime = "peak"
    flush_l2: bool = True
    warmup_ms: float = 1_000.0
    rep_ms: float = 5_000.0
    profile: TimingProfile | str | None = None

    def __post_init__(self) -> None:
        if self.regime not in ("peak", "sustained"):
            raise ValueError(f"unsupported benchmark regime: {self.regime!r}")
        if not isinstance(self.flush_l2, bool):
            raise ValueError("flush_l2 must be a bool")
        if not math.isfinite(self.warmup_ms) or self.warmup_ms < 0:
            raise ValueError("warmup_ms must be finite and non-negative")
        if not math.isfinite(self.rep_ms) or self.rep_ms <= 0:
            raise ValueError("rep_ms must be finite and positive")


@dataclass(frozen=True)
class TimingPlan:
    """Concrete execution schedule selected for an operator duration, L2 mode, and regime."""

    regime: Regime
    tier: TimingTier
    profile: str
    calibrated: bool
    flush_l2: bool
    flush_bytes: int
    flush_reps: int
    warmup_steps: int
    repeat_steps: int
    batch_per_event: int = 1
    bursts: int = 1
    discard_head: int = 0
    sleep_ms: float = 0.0
    sync_each_step: bool = False
    mid_kernel_dvfs: bool = False


@dataclass(frozen=True)
class Timing:
    """Summary statistics and filtered samples (in ms) from an Event benchmark run."""

    mean_ms: float
    p10_ms: float
    p20_ms: float
    p50_ms: float
    p80_ms: float
    p90_ms: float
    mad_ms: float
    samples_ms: tuple[float, ...]
    plan: TimingPlan

    def to_metric_us(self) -> dict[str, object]:
        """Convert to the repository's schema-v2 microsecond metric dictionary."""
        return {
            "median": self.p50_ms * 1_000.0,
            "p10": self.p10_ms * 1_000.0,
            "p90": self.p90_ms * 1_000.0,
            "mad": self.mad_ms * 1_000.0,
            "samples": [value * 1_000.0 for value in self.samples_ms],
            "mean": self.mean_ms * 1_000.0,
            "p20": self.p20_ms * 1_000.0,
            "p50": self.p50_ms * 1_000.0,
            "p80": self.p80_ms * 1_000.0,
            "plan": asdict(self.plan),
        }


def plan_timing_strategy(
    kernel_ms: float,
    *,
    flush_l2: bool,
    regime: Regime,
    profile: TimingProfile | TargetLike | None = None,
    warmup_ms: float = 1_000.0,
    rep_ms: float = 5_000.0,
    flush_ms: float = 0.2,
    flush_bytes: int = 0,
    flush_reps: int = 1,
    cold_batch_per_event: int = 1,
) -> TimingPlan:
    """Choose an adaptive Event timing plan for operator duration, L2 mode, regime, and hardware profile."""
    if not math.isfinite(kernel_ms) or kernel_ms <= 0 or flush_reps < 1 or cold_batch_per_event < 1:
        raise ValueError("Invalid kernel_ms, flush_reps, or cold_batch_per_event")
    if regime not in ("sustained", "peak") or not math.isfinite(warmup_ms) or warmup_ms < 0 or rep_ms <= 0:
        raise ValueError("Invalid regime, warmup_ms, or rep_ms")

    resolved = resolve_timing_profile(profile)
    eff_flush_bytes = flush_bytes if flush_l2 else 0
    eff_flush_reps = flush_reps if flush_l2 else 0
    batch_per_event = cold_batch_per_event if flush_l2 else 1
    if not flush_l2 and kernel_ms < resolved.hot_batch_target_ms:
        batch_per_event = max(
            resolved.hot_min_batch_iters,
            math.ceil(resolved.hot_batch_target_ms / max(kernel_ms, 1e-4)),
        )

    step_ms = kernel_ms * batch_per_event + (flush_ms * eff_flush_reps if flush_l2 else 0.0)
    common = dict(
        profile=resolved.name,
        calibrated=resolved.calibrated,
        flush_l2=flush_l2,
        flush_bytes=eff_flush_bytes,
        flush_reps=eff_flush_reps,
    )

    if regime == "sustained":
        warmup_steps = math.ceil(warmup_ms / step_ms) if warmup_ms > 0 else 0
        if not flush_l2 and batch_per_event > 1:
            warmup_steps = max(2, warmup_steps)
        return TimingPlan(
            regime="sustained",
            tier="sustained",
            batch_per_event=batch_per_event,
            warmup_steps=warmup_steps,
            repeat_steps=max(3, math.ceil(rep_ms / step_ms)),
            mid_kernel_dvfs=kernel_ms > resolved.peak_mid_kernel_dvfs_ms,
            **common,
        )

    small_threshold = resolved.peak_cold_small_threshold_ms if flush_l2 else resolved.peak_hot_small_threshold_ms
    if kernel_ms < small_threshold:
        burst_steps = max(12, min(200, int(resolved.peak_burst_target_ms / max(step_ms, 1e-3))))
        return TimingPlan(
            regime="peak",
            tier="peak_burst",
            batch_per_event=batch_per_event,
            warmup_steps=min(10, burst_steps),
            repeat_steps=burst_steps,
            bursts=resolved.peak_burst_count,
            discard_head=min(resolved.peak_burst_discard, max(1, burst_steps // 4)),
            sleep_ms=resolved.peak_burst_sleep_ms,
            **common,
        )

    if kernel_ms <= resolved.peak_mid_kernel_dvfs_ms:
        sleep_ms = max(resolved.peak_medium_min_sleep_ms, resolved.peak_medium_sleep_ratio * kernel_ms)
        if resolved.peak_medium_max_sleep_ms is not None:
            sleep_ms = min(sleep_ms, resolved.peak_medium_max_sleep_ms)
        return TimingPlan(
            regime="peak",
            tier="peak_paced",
            warmup_steps=resolved.peak_medium_warmups,
            repeat_steps=resolved.peak_medium_iters,
            sleep_ms=sleep_ms,
            sync_each_step=True,
            **common,
        )

    return TimingPlan(
        regime="peak",
        tier="peak_ultra_long",
        warmup_steps=resolved.peak_ultra_long_warmups,
        repeat_steps=resolved.peak_ultra_long_iters,
        sleep_ms=resolved.peak_ultra_long_sleep_ms,
        sync_each_step=True,
        mid_kernel_dvfs=True,
        **common,
    )


def _resolve_runtime_and_device(
    device: torch.device | str | int | None = None,
    runtime: Any = None,
) -> tuple[Any, torch.device | None]:
    if runtime is not None:
        if isinstance(device, torch.device):
            return runtime, device
        if isinstance(device, str):
            try:
                return runtime, torch.device(device)
            except (RuntimeError, ValueError):
                return runtime, None
        return runtime, None

    if device is None or isinstance(device, int):
        dev_type = get_torch_device()
        if dev_type == "meta":
            raise RuntimeError("No accelerator device available for PyTorch Event benchmarking")
        dev = torch.device(dev_type) if device is None else torch.device(dev_type, device)
    else:
        dev = torch.device(device)

    get_module = getattr(torch, "get_device_module", None)
    try:
        resolved = get_module(dev) if callable(get_module) else getattr(torch, dev.type, None)
    except Exception:
        resolved = getattr(torch, dev.type, None)
    if resolved is None or not hasattr(resolved, "Event"):
        raise RuntimeError(f"PyTorch backend for device {dev!r} does not expose Event timing APIs")
    if dev.index is None and callable(getattr(resolved, "current_device", None)):
        dev = torch.device(dev.type, int(resolved.current_device()))
    return resolved, dev


def _get_device_properties(runtime: Any, device: torch.device | None) -> Any:
    getter = getattr(runtime, "get_device_properties", None)
    if not callable(getter):
        return None
    for arg in (device if device is not None else 0, device.index if device and device.index is not None else 0):
        try:
            return getter(arg)
        except Exception:
            continue
    return None


def _query_int_prop(runtime: Any, device: torch.device | None, *attrs: str) -> int | None:
    props = _get_device_properties(runtime, device)
    for attr in attrs:
        val = getattr(props, attr, None) if props is not None else None
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _query_memory_allocated(runtime: Any, device: torch.device | None) -> int | None:
    getter = getattr(runtime, "memory_allocated", None)
    if not callable(getter):
        return None
    try:
        val = getter(device) if device is not None else getter()
    except Exception:
        return None
    return val if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else None


def resolve_flush_bytes(
    profile: TimingProfile,
    *,
    runtime: Any = None,
    device: torch.device | None = None,
    flush_bytes: int | None = None,
) -> int:
    """Resolve L2 flush buffer size in bytes (rounded up to a multiple of 4 bytes for int32)."""
    if flush_bytes is not None:
        if flush_bytes < 0:
            raise ValueError("flush_bytes must be non-negative")
        return ((int(flush_bytes) + 3) // 4) * 4
    l2 = _query_int_prop(runtime, device, "L2_cache_size", "l2_cache_size") if runtime is not None else None
    raw = max(profile.min_flush_bytes, int(math.ceil(profile.l2_flush_multiplier * (l2 or profile.default_l2_bytes))))
    return ((raw + 3) // 4) * 4


def _record_event(event: Any, stream: Any) -> None:
    if stream is not None:
        try:
            event.record(stream)
            return
        except TypeError:
            pass
    event.record()


def _sync_stream(stream: Any, runtime: Any) -> None:
    if stream is not None and callable(getattr(stream, "synchronize", None)):
        stream.synchronize()
    else:
        runtime.synchronize()


def _sync_event(event: Any, stream: Any, runtime: Any) -> None:
    if callable(getattr(event, "synchronize", None)):
        event.synchronize()
    else:
        _sync_stream(stream, runtime)


def _flush_l2(cache: Any, reps: int = 1) -> None:
    if cache is not None:
        for _ in range(reps):
            cache.zero_()


def _run_event_batch(
    invoke: Callable[[], object],
    n_steps: int,
    batch_per_event: int,
    flush_reps: int,
    cache: Any,
    runtime: Any,
    stream: Any,
) -> list[float]:
    starts = [runtime.Event(enable_timing=True) for _ in range(n_steps)]
    ends = [runtime.Event(enable_timing=True) for _ in range(n_steps)]
    for start, end in zip(starts, ends):
        _flush_l2(cache, flush_reps)
        _record_event(start, stream)
        for _ in range(batch_per_event):
            invoke()
        _record_event(end, stream)
    _sync_event(ends[-1], stream, runtime)
    return [float(start.elapsed_time(end)) / batch_per_event for start, end in zip(starts, ends)]


@dataclass(frozen=True)
class _Estimate:
    kernel_ms: float
    flush_ms: float
    flush_reps: int
    host_loop_ms: float = 0.0
    host_fn_ms: float = 0.0
    host_zero_ms: float = 0.0


def _compute_flush_reps(host_enqueue_ms: float, flush_ms: float) -> int:
    if flush_ms <= 0.01 or host_enqueue_ms <= 0.0:
        return 1
    target_ms = min(3.0, 1.5 * host_enqueue_ms)
    return 1 if target_ms <= flush_ms else min(8, max(1, math.ceil(target_ms / flush_ms)))


def _plan_cold_rotated_batch(
    estimate: _Estimate,
    profile: TimingProfile,
    *,
    instance_bytes: int = 0,
    extra_memory_budget_bytes: int | None = None,
) -> tuple[int, int]:
    """Choose ``(cold_batch_per_event, flush_reps)`` for factory-backed Cold-L2 rotation."""
    base_reps = estimate.flush_reps
    if profile.cold_batch_target_ms <= 0 or estimate.kernel_ms >= profile.cold_batch_target_ms:
        return 1, base_reps

    target_k = min(
        profile.cold_max_batch_iters,
        max(profile.cold_min_batch_iters, math.ceil(profile.cold_batch_target_ms / max(estimate.kernel_ms, 1e-4))),
    )
    mem_cap = (
        profile.cold_max_extra_memory_bytes
        if extra_memory_budget_bytes is None
        else min(profile.cold_max_extra_memory_bytes, extra_memory_budget_bytes)
    )
    if instance_bytes > 0:
        target_k = min(target_k, 1 + max(0, mem_cap) // instance_bytes)
    if target_k < 2:
        return 1, base_reps
    if estimate.flush_ms <= 0.01 or estimate.host_fn_ms <= 0.0:
        return target_k, base_reps

    eff_flush_ms = estimate.flush_ms - 1.5 * estimate.host_zero_ms
    if eff_flush_ms <= 0.01:
        return 1, base_reps

    max_reps = max(base_reps, min(16, int(profile.cold_max_flush_budget_ms / estimate.flush_ms)))
    host_events_ms = max(0.0, estimate.host_loop_ms - estimate.host_fn_ms - estimate.host_zero_ms)
    for k in range(target_k, 1, -1):
        reps = max(1, math.ceil(1.5 * (k * estimate.host_fn_ms + host_events_ms) / eff_flush_ms))
        if reps <= max_reps:
            return k, reps
    return 1, base_reps


def _estimate_kernel_and_flush_ms(
    invoke: Callable[[], object],
    cache: Any,
    runtime: Any,
    stream: Any,
    estimate_iters: int,
) -> _Estimate:
    """Estimate kernel duration, L2-flush duration, host enqueue overhead, and flush reps."""
    flush_ms = 0.0
    flush_reps = 1
    if cache is not None:
        # Finish lazy HBM/op init first, then time 5 flushes behind a 3-flush backlog and take min()
        # (bounded below by peak HBM bandwidth) so host stalls cannot inflate flush_ms.
        _flush_l2(cache, 1)
        _sync_stream(stream, runtime)
        _flush_l2(cache, 3)
        f_samples = [
            v
            for v in _run_event_batch(lambda: _flush_l2(cache, 1), 5, 1, 0, None, runtime, stream)
            if math.isfinite(v) and v > 0
        ]
        flush_ms = min(f_samples) if f_samples else 0.0

    def _probe_step(*, sync: bool = True) -> tuple[float, float, float, float]:
        s_ev, e_ev = runtime.Event(enable_timing=True), runtime.Event(enable_timing=True)
        if cache is not None:
            t0 = time.perf_counter_ns()
            _flush_l2(cache, 1)
            t1 = time.perf_counter_ns()
            _record_event(s_ev, stream)
            t2 = time.perf_counter_ns()
            invoke()
            t3 = time.perf_counter_ns()
            _record_event(e_ev, stream)
            t4 = time.perf_counter_ns()
            if sync:
                _sync_event(e_ev, stream, runtime)
                dev_ms = float(s_ev.elapsed_time(e_ev))
            else:
                dev_ms = 0.0
            return dev_ms, (t4 - t0) / 1e6, (t3 - t2) / 1e6, (t1 - t0) / 1e6
        invoke()
        _record_event(s_ev, stream)
        t0 = time.perf_counter_ns()
        invoke()
        t1 = time.perf_counter_ns()
        _record_event(e_ev, stream)
        _sync_event(e_ev, stream, runtime)
        fn_ms = (t1 - t0) / 1e6
        return float(s_ev.elapsed_time(e_ev)), fn_ms, fn_ms, 0.0

    probe_ms, host_loop_ms, host_fn_ms, host_zero_ms = _probe_step()
    if not math.isfinite(probe_ms) or probe_ms <= 0:
        raise RuntimeError(f"invalid Event runtime estimate: {probe_ms}")

    # Confirm a >= 2 ms probe once (unless already a clean >= 50 ms device kernel) against cold/GC spikes.
    if probe_ms >= 2.0 and (probe_ms < 50.0 or host_loop_ms >= 0.5 * probe_ms):
        p2, hl2, hf2, hz2 = _probe_step()
        if math.isfinite(p2) and 0 < p2 < probe_ms:
            probe_ms, host_loop_ms, host_fn_ms, host_zero_ms = p2, hl2, hf2, hz2

    if probe_ms >= 2.0:
        return _Estimate(probe_ms, flush_ms, flush_reps, host_loop_ms, host_fn_ms, host_zero_ms)

    if cache is not None:
        samples = [(host_loop_ms, host_fn_ms, host_zero_ms), *(_probe_step(sync=False)[1:] for _ in range(3))]
        _sync_stream(stream, runtime)
        host_loop_ms = statistics.median(s[0] for s in samples)
        host_fn_ms = statistics.median(s[1] for s in samples)
        host_zero_ms = statistics.median(s[2] for s in samples)
        flush_reps = _compute_flush_reps(host_loop_ms, flush_ms)
        kernel_ms = statistics.median(_run_event_batch(invoke, estimate_iters, 1, flush_reps, cache, runtime, stream))
    else:
        for _ in range(4):
            invoke()
        kernel_ms = _run_event_batch(invoke, 1, estimate_iters, 0, None, runtime, stream)[0]

    if not math.isfinite(kernel_ms) or kernel_ms <= 0:
        raise RuntimeError(f"invalid Event runtime estimate: {kernel_ms}")
    return _Estimate(kernel_ms, flush_ms, flush_reps, host_loop_ms, host_fn_ms, host_zero_ms)


def _broadcast_plan_if_distributed(plan: TimingPlan, barrier: Callable[[], object] | None) -> TimingPlan:
    if barrier is None:
        return plan
    dist = getattr(torch, "distributed", None)
    if dist is None or not dist.is_available() or not dist.is_initialized() or dist.get_world_size() <= 1:
        return plan
    payload = [asdict(plan)]
    dist.broadcast_object_list(payload, src=0)
    return TimingPlan(**payload[0])


def _quantile_linear(ordered: Sequence[float], q: float) -> float:
    pos = q * (len(ordered) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def _summarize_timing(samples_ms: Sequence[float], plan: TimingPlan, low_outlier_ratio: float) -> Timing:
    finite = [float(v) for v in samples_ms if math.isfinite(v) and v > 0]
    if not finite:
        raise RuntimeError("all Event timing samples were non-positive or non-finite")
    med = statistics.median(finite)
    filtered = [v for v in finite if v >= med * low_outlier_ratio]
    if not filtered:
        raise RuntimeError("all Event timing samples were rejected as low outliers")
    ordered = sorted(filtered)
    median = statistics.median(ordered)
    return Timing(
        mean_ms=statistics.fmean(filtered),
        p10_ms=ordered[int((len(ordered) - 1) * 0.1)],
        p20_ms=_quantile_linear(ordered, 0.2),
        p50_ms=median,
        p80_ms=_quantile_linear(ordered, 0.8),
        p90_ms=ordered[int((len(ordered) - 1) * 0.9)],
        mad_ms=statistics.median(abs(v - median) for v in ordered),
        samples_ms=tuple(filtered),
        plan=plan,
    )


def measure(
    fn: Workload | None = None,
    options: BenchmarkOptions | None = None,
    *,
    factory: WorkloadFactory | None = None,
    device: torch.device | str | int | None = None,
    runtime: Any = None,
    flush_bytes: int | None = None,
    make_flush_buffer: Callable[[], Any] | None = None,
    barrier: Callable[[], object] | None = None,
) -> Timing:
    """Measure a PyTorch accelerator workload using adaptive Event timing.

    Pass either ``fn`` (a zero-argument callable or sequence of callables) or ``fn=None``
    with ``factory`` (enabling automatic Cold-L2 rotated-instance batching for sub-25 us ops).
    """
    if fn is None and factory is None:
        raise ValueError("either fn or factory must be provided")
    if fn is not None and factory is not None:
        raise ValueError("provide either fn or factory, not both")
    if factory is not None and not callable(factory):
        raise ValueError("factory must be callable")

    opts = BenchmarkOptions() if options is None else options
    resolved_runtime, resolved_device = _resolve_runtime_and_device(device=device, runtime=runtime)
    profile = resolve_timing_profile(opts.profile)

    owned: list[Callable[[], object]] = []
    instance_bytes = 0
    if factory is not None:
        resolved_runtime.synchronize()
        mem_before = _query_memory_allocated(resolved_runtime, resolved_device)
        first = factory()
        if not callable(first):
            raise ValueError("factory() must return a zero-argument callable")
        owned.append(first)
        first()
        resolved_runtime.synchronize()
        mem_after = _query_memory_allocated(resolved_runtime, resolved_device)
        if mem_before is not None and mem_after is not None:
            instance_bytes = max(0, mem_after - mem_before)
        functions = owned
    else:
        if callable(fn):
            functions = [fn]
        elif isinstance(fn, Sequence) and fn and all(callable(item) for item in fn):
            functions = list(fn)
        else:
            raise ValueError("fn must be a callable or a non-empty sequence of callables")
        for func in functions:
            func()
        resolved_runtime.synchronize()

    cursor = 0

    def invoke() -> object:
        nonlocal cursor
        func = functions[cursor % len(functions)]
        cursor += 1
        return func()

    try:
        getter = getattr(resolved_runtime, "current_stream", None)
        stream = None
        if callable(getter):
            try:
                stream = getter(resolved_device) if resolved_device is not None else getter()
            except TypeError:
                stream = getter()

        eff_flush_bytes = 0
        cache = None
        if opts.flush_l2:
            eff_flush_bytes = resolve_flush_bytes(
                profile, runtime=resolved_runtime, device=resolved_device, flush_bytes=flush_bytes
            )
            if make_flush_buffer is not None:
                cache = make_flush_buffer()
            elif eff_flush_bytes > 0 and resolved_device is not None:
                cache = torch.empty(eff_flush_bytes // 4, dtype=torch.int32, device=resolved_device)

        # Prime lazy event timing state before estimation.
        s0, e0 = resolved_runtime.Event(enable_timing=True), resolved_runtime.Event(enable_timing=True)
        _record_event(s0, stream)
        _record_event(e0, stream)
        _sync_event(e0, stream, resolved_runtime)
        s0.elapsed_time(e0)

        estimate = _estimate_kernel_and_flush_ms(invoke, cache, resolved_runtime, stream, profile.estimate_iters)
        cold_batch, eff_flush_reps = 1, estimate.flush_reps
        if factory is not None and cache is not None:
            total_mem = _query_int_prop(resolved_runtime, resolved_device, "total_memory")
            extra_budget = (
                profile.cold_max_extra_memory_bytes
                if total_mem is None
                else min(profile.cold_max_extra_memory_bytes, int(total_mem * 0.10))
            )
            cold_batch, eff_flush_reps = _plan_cold_rotated_batch(
                estimate, profile, instance_bytes=instance_bytes, extra_memory_budget_bytes=extra_budget
            )

        plan = _broadcast_plan_if_distributed(
            plan_timing_strategy(
                estimate.kernel_ms,
                flush_l2=opts.flush_l2,
                regime=opts.regime,
                profile=profile,
                warmup_ms=opts.warmup_ms,
                rep_ms=opts.rep_ms,
                flush_ms=estimate.flush_ms,
                flush_bytes=eff_flush_bytes,
                flush_reps=eff_flush_reps,
                cold_batch_per_event=cold_batch,
            ),
            barrier,
        )

        if factory is not None and cache is not None and plan.batch_per_event > len(functions):
            for _ in range(plan.batch_per_event - len(functions)):
                instance = factory()
                if not callable(instance):
                    raise ValueError("factory() must return a zero-argument callable")
                owned.append(instance)
                instance()
            resolved_runtime.synchronize()
            cursor = 0

        if plan.mid_kernel_dvfs and plan.regime == "peak":
            warnings.warn(
                f"Single-call duration ({estimate.kernel_ms:.1f} ms) exceeds the "
                f"~{profile.peak_mid_kernel_dvfs_ms:.0f} ms unthrottled DVFS window for {profile.name!r}; "
                "mid-kernel frequency throttling is expected.",
                RuntimeWarning,
                stacklevel=3,
            )

        if plan.sync_each_step:
            if plan.sleep_ms > 0:
                time.sleep(plan.sleep_ms / 1_000.0)
            for _ in range(plan.warmup_steps):
                _flush_l2(cache, plan.flush_reps)
                invoke()
                _sync_stream(stream, resolved_runtime)
                if plan.sleep_ms > 0:
                    time.sleep(plan.sleep_ms / 1_000.0)

            samples: list[float] = []
            for _ in range(plan.repeat_steps):
                _flush_l2(cache, plan.flush_reps)
                if barrier is not None:
                    _sync_stream(stream, resolved_runtime)
                    barrier()
                samples.extend(_run_event_batch(invoke, 1, 1, 0, None, resolved_runtime, stream))
                if plan.sleep_ms > 0:
                    time.sleep(plan.sleep_ms / 1_000.0)
            return _summarize_timing(samples, plan, profile.low_outlier_ratio)

        for _ in range(plan.warmup_steps):
            _flush_l2(cache, plan.flush_reps)
            for _ in range(plan.batch_per_event):
                invoke()

        if plan.tier == "peak_burst":
            _sync_stream(stream, resolved_runtime)
            if plan.sleep_ms > 0:
                time.sleep(plan.sleep_ms / 1_000.0)
            samples = []
            for _ in range(plan.bursts):
                if barrier is not None:
                    barrier()
                burst = _run_event_batch(
                    invoke, plan.repeat_steps, plan.batch_per_event, plan.flush_reps, cache, resolved_runtime, stream
                )
                samples.extend(burst[plan.discard_head:])
                if plan.sleep_ms > 0:
                    time.sleep(plan.sleep_ms / 1_000.0)
            return _summarize_timing(samples, plan, profile.low_outlier_ratio)

        samples = []
        remaining = plan.repeat_steps
        while remaining > 0:
            batch_size = min(profile.event_batch_size, remaining)
            if barrier is not None:
                _sync_stream(stream, resolved_runtime)
                barrier()
            samples.extend(
                _run_event_batch(
                    invoke, batch_size, plan.batch_per_event, plan.flush_reps, cache, resolved_runtime, stream
                )
            )
            remaining -= batch_size
        return _summarize_timing(samples, plan, profile.low_outlier_ratio)
    finally:
        owned.clear()


def do_bench(
    fn: Workload | None = None,
    *,
    factory: WorkloadFactory | None = None,
    regime: Regime = "peak",
    flush_l2: bool = True,
    warmup_ms: float = 1_000.0,
    rep_ms: float = 5_000.0,
    quantiles: Sequence[float] | None = None,
    return_mode: ReturnMode = "median",
    profile: TimingProfile | str | None = None,
    device: torch.device | str | int | None = None,
    runtime: Any = None,
) -> float | list[float]:
    """Convenience wrapper returning latency in ms (scalar or requested quantiles)."""
    if return_mode not in ("min", "max", "mean", "median"):
        raise ValueError(f"unsupported return_mode: {return_mode!r}")
    if quantiles is not None and (not quantiles or any(not math.isfinite(q) or not 0.0 <= q <= 1.0 for q in quantiles)):
        raise ValueError("quantiles must be non-empty values in [0, 1]")
    timing = measure(
        fn,
        BenchmarkOptions(regime=regime, flush_l2=flush_l2, warmup_ms=warmup_ms, rep_ms=rep_ms, profile=profile),
        factory=factory,
        device=device,
        runtime=runtime,
    )
    ordered = sorted(timing.samples_ms)
    if quantiles is not None:
        values = [_quantile_linear(ordered, float(q)) for q in quantiles]
        return values[0] if len(values) == 1 else values
    return {"min": ordered[0], "max": ordered[-1], "mean": timing.mean_ms, "median": timing.p50_ms}[return_mode]


def measure_comparison(
    functions: Mapping[str, Workload],
    options: BenchmarkOptions | None = None,
    *,
    rounds: int = 3,
    rest_seconds: float = 5.0,
    drift_threshold: float = 0.05,
    on_sample: Callable[[str, dict[str, object]], None] | None = None,
    device: torch.device | str | int | None = None,
    runtime: Any = None,
) -> dict[str, dict[str, object]]:
    """Rotate implementations each round on the same device and summarize their Event timings."""
    if not functions or isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("functions must be non-empty and rounds must be a positive integer")
    if (
        not math.isfinite(rest_seconds)
        or rest_seconds < 0
        or not math.isfinite(drift_threshold)
        or drift_threshold <= 0
    ):
        raise ValueError("rest_seconds must be >= 0 and drift_threshold must be > 0")

    opts = BenchmarkOptions() if options is None else options
    resolved_runtime, resolved_device = _resolve_runtime_and_device(device=device, runtime=runtime)
    mapping = dict(functions)
    samples: dict[str, list[dict[str, object]]] = {name: [] for name in mapping}
    fields = ("mean_ms", "p10_ms", "p20_ms", "p50_ms", "p80_ms", "p90_ms", "mad_ms")

    def drift(rows: Sequence[dict[str, object]]) -> float:
        means = [float(row["mean_ms"]) for row in rows]
        return max(means) / min(means) - 1.0

    def run_round(iteration: int) -> None:
        names = list(mapping)
        offset = iteration % len(names)
        for name in names[offset:] + names[:offset]:
            start = time.time()
            timing = measure(mapping[name], opts, device=resolved_device, runtime=resolved_runtime)
            sample: dict[str, object] = {
                "round": iteration,
                "start_time": start,
                "end_time": time.time(),
                **{field: getattr(timing, field) for field in fields},
                "plan": asdict(timing.plan),
            }
            samples[name].append(sample)
            if on_sample is not None:
                on_sample(name, sample)
            resolved_runtime.synchronize()
            if rest_seconds > 0:
                time.sleep(rest_seconds)

    for iteration in range(rounds):
        run_round(iteration)
    if rounds >= 3 and any(drift(rows) > drift_threshold for rows in samples.values()):
        for iteration in range(rounds, rounds + 2):
            run_round(iteration)

    return {
        name: {
            **{field: statistics.median(float(row[field]) for row in rows) for field in fields},
            "drift": drift(rows),
            "samples": rows,
        }
        for name, rows in samples.items()
    }


__all__ = [
    "BenchmarkOptions",
    "Regime",
    "ReturnMode",
    "Timing",
    "TimingPlan",
    "TimingProfile",
    "TimingTier",
    "Workload",
    "WorkloadFactory",
    "do_bench",
    "measure",
    "measure_comparison",
    "plan_timing_strategy",
    "resolve_flush_bytes",
    "resolve_timing_profile",
]
