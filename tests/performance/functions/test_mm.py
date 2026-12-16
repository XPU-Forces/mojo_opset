import pytest
import torch

from mojo_opset import functions as F

GEMM_CASES = [(256, 256, 256), (1024, 1024, 1024), (32, 4096, 4096), (4096, 4096, 4096)]


@pytest.mark.api("functions.mm")
@pytest.mark.parametrize("m,n,k", GEMM_CASES)
def test_mm(benchmark, perf_environment, m, n, k):
    _, device, _, implementation = perf_environment

    def factory():
        a = torch.rand(m, k, device=device, dtype=torch.bfloat16) - 0.5
        b = torch.rand(k, n, device=device, dtype=torch.bfloat16) - 0.5
        return lambda: F.mm(a, b, implementation=implementation)

    benchmark(factory=factory, op="mm", m=m, n=n, k=k, dtype="bfloat16", phase="forward")
