"""Time the same six single-token shapes used by the paged KDA accuracy suite."""

import pytest

from mojo_opset import functions
from tests.functions.test_fused_recurrent_kda import CASES
from tests.functions.test_fused_recurrent_kda import make_inputs


@pytest.mark.api("functions.fused_recurrent_kda_infer")
@pytest.mark.parametrize("case", CASES, ids=[f"D{i}" for i in range(1, 7)])
def test_fused_recurrent_kda_infer(benchmark, perf_environment, pytestconfig, case):
    _, device, _, implementation = perf_environment
    timers = pytestconfig.getoption("--perf-timers").split(",")
    warmup = pytestconfig.getoption("--perf-warmup")
    repeats = pytestconfig.getoption("--perf-repeats")
    instances = pytestconfig.getoption("--perf-instances") if "e2e" in timers else 1
    first = True

    def factory():
        nonlocal first
        kw = make_inputs(case, device)
        pool = kw.pop("initial_state")
        if "event" in timers:
            # Adaptive timing has no fixed call count. Include restoration explicitly.
            return lambda: functions.fused_recurrent_kda_infer(
                **kw, initial_state=pool.clone(), implementation=implementation
            )

        # Keep the in-place state pristine without timing a copy. Every instance
        # is initialized and used once for memory; only the first is profiled.
        rotated = warmup + (repeats if "e2e" in timers else 0)
        count = 2 + (rotated + instances - 1) // instances
        if first and "profiler" in timers:
            count += warmup + repeats
        first = False
        pools = iter([pool.clone() for _ in range(count)])
        return lambda: functions.fused_recurrent_kda_infer(
            **kw, initial_state=next(pools), implementation=implementation
        )

    benchmark(
        factory=factory,
        op="fused_recurrent_kda_infer",
        phase="forward",
        batch=case.batch,
        tokens_per_sequence=1,
        heads=case.heads,
        head_dim=case.dim,
        dtype=str(case.dtype),
        use_qk_l2norm_in_kernel=case.normalize_qk,
        use_gate_in_kernel=case.gate,
        safe_gate=case.safe_gate,
        scale=case.scale,
        gate_logit_normalizer=case.normalizer,
        state_reset="timed_clone" if "event" in timers else "preallocated",
    )
