import pytest
import torch

from mojo_opset import functions as F

MATMUL_CASES = [
    ((256, 256), (256, 256)),
    ((8, 1024, 1024), (1024, 1024)),
    ((4, 4096, 4096), (4096, 4096)),
    ((512,), (512, 512)),
]


@pytest.mark.api("functions.matmul")
@pytest.mark.parametrize("shapes", MATMUL_CASES)
def test_matmul(benchmark, perf_environment, shapes):
    _, device, _, implementation = perf_environment
    a_shape, b_shape = shapes

    def factory():
        a = torch.rand(*a_shape, device=device, dtype=torch.bfloat16) - 0.5
        b = torch.rand(*b_shape, device=device, dtype=torch.bfloat16) - 0.5
        return lambda: F.matmul(a, b, implementation=implementation)

    benchmark(
        factory=factory,
        op="matmul",
        a_shape=list(a_shape),
        b_shape=list(b_shape),
        dtype="bfloat16",
        phase="forward",
    )
