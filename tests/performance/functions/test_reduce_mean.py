import pytest
import torch

from mojo_opset import functions


@pytest.mark.api("functions.reduce_mean")
@pytest.mark.parametrize(
    "shape,axis",
    [
        ((8, 2048, 2048), 1),
        ((8, 2048, 2048), 2),
        ((16, 1024, 4096), 2),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_reduce_mean(benchmark, perf_environment, shape, axis, dtype):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.randn(shape, dtype=dtype, device=device)
        return lambda: functions.reduce_mean(x, axis, implementation=implementation)

    benchmark(factory=factory, op="reduce_mean", shape=list(shape), axis=axis, dtype=str(dtype), phase="forward")
