"""Forward, backward and training timings for the 13 upstream KDA benchmark cases."""

import pytest

from mojo_opset import functions
from tests.functions.test_chunk_kda import PERF_CASES
from tests.functions.test_chunk_kda import make_inputs
from tests.performance._workload import training


@pytest.mark.parametrize(
    "phase",
    [
        pytest.param("forward", marks=pytest.mark.api("functions.chunk_kda_infer")),
        pytest.param("backward", marks=pytest.mark.api("functions.chunk_kda")),
        pytest.param("forward_backward", marks=pytest.mark.api("functions.chunk_kda")),
    ],
)
@pytest.mark.parametrize("case", PERF_CASES, ids=lambda case: f"P{case.id}")
def test_chunk_kda(benchmark, perf_environment, case, phase):
    _, device, _, implementation = perf_environment
    op = functions.chunk_kda_infer if phase == "forward" else functions.chunk_kda

    def factory():
        kwargs, do, dht = make_inputs(case, device, backward=phase != "forward")
        upstream = iter((do, dht))
        return training(
            lambda: op(**kwargs, implementation=implementation),
            tuple(kwargs.values()),
            phase,
            grad_factory=lambda _: next(upstream),
        )

    benchmark(
        factory=factory,
        op="chunk_kda_infer" if phase == "forward" else "chunk_kda",
        phase=phase,
        shape=case.shape,
        dtype=str(case.dtype).removeprefix("torch."),
        lower_bound=case.lower_bound,
        cu_seqlens=case.cu_seqlens,
        transpose_state_layout=case.cu_seqlens is None,
        chunk_size=64,
    )
