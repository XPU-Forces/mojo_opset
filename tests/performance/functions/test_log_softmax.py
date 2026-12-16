import pytest
import torch

from mojo_opset import functions
from tests.performance._workload import training


@pytest.mark.api("functions.log_softmax")
@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((1024, 1024), torch.float32),
        ((128, 8192), torch.bfloat16),
        ((512, 4096), torch.float16),
        ((2, 64, 3072), torch.bfloat16),
        ((17, 513), torch.float32),
    ],
)
@pytest.mark.parametrize("phase", ["forward", "backward", "forward_backward"])
def test_log_softmax(benchmark, perf_environment, shape, dtype, phase):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.randn(shape, device=device, dtype=dtype, requires_grad=phase != "forward")
        return training(lambda: functions.log_softmax(x, implementation=implementation), (x,), phase)

    benchmark(factory=factory, op="log_softmax", shape=list(shape), dtype=str(dtype), phase=phase)
