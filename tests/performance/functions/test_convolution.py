import pytest
import torch

from mojo_opset import functions
from tests.performance._workload import training


@pytest.mark.api("functions.causal_conv1d")
@pytest.mark.parametrize("batch,tokens,hidden,width,extras", [(2, 64, 1024, 3, True), (2, 128, 4096, 4, False)])
@pytest.mark.parametrize("phase", ["forward", "backward"])
def test_causal_conv1d(benchmark, perf_environment, batch, tokens, hidden, width, extras, phase):
    _, device, _, implementation = perf_environment
    shape = (batch, tokens, hidden)

    def factory():
        def tensor(shape):
            return torch.rand(shape, dtype=torch.float16, device=device, requires_grad=True)

        x, weight = tensor(shape), tensor((hidden, width))
        bias = tensor((hidden,)) if extras else None
        residual = tensor(shape) if extras else None
        call = lambda: functions.causal_conv1d(
            x, weight, bias, residual=residual, activation="swish", implementation=implementation
        )
        return training(call, (x, weight, bias, residual), phase, grad_factory=torch.rand_like)

    benchmark(
        factory=factory,
        op="causal_conv1d",
        shape=list(shape),
        width=width,
        bias=extras,
        residual=extras,
        activation="swish",
        dtype="float16",
        phase=phase,
    )


@pytest.mark.api("functions.causal_conv1d_fwd")
@pytest.mark.parametrize(
    "batch,tokens,hidden,width,extras,dtype",
    [
        # batch, tokens, hidden, width, extras (bias + residual), dtype: two small, four medium, four large.
        (2, 64, 1024, 3, True, "float16"),
        (4, 32, 2048, 4, True, "float16"),
        (2, 128, 4096, 4, False, "float16"),
        (4, 256, 2048, 4, True, "float16"),
        (2, 512, 4096, 3, False, "float16"),
        (8, 128, 1024, 4, True, "float16"),
        (1, 12291, 8192, 4, False, "float16"),
        (4, 2048, 4096, 4, True, "float16"),
        (2, 8192, 8192, 4, False, "float16"),
        (1, 32768, 4096, 4, True, "float16"),
        # Unified-buffer bound: wide hidden with bias/residual, width 3, float32, and a wide medium shape.
        (2, 256, 16384, 4, True, "float16"),
        (4, 1024, 8192, 3, False, "float16"),
        (2, 512, 4096, 3, False, "float32"),
        (8, 512, 2048, 4, False, "float16"),
    ],
)
def test_causal_conv1d_fwd(benchmark, perf_environment, batch, tokens, hidden, width, extras, dtype):
    _, device, _, implementation = perf_environment
    shape = (batch, tokens, hidden)

    def factory():
        x = torch.rand(shape, dtype=getattr(torch, dtype), device=device)
        weight = torch.rand((hidden, width), dtype=getattr(torch, dtype), device=device)
        bias = torch.rand((hidden,), dtype=getattr(torch, dtype), device=device) if extras else None
        residual = torch.rand(shape, dtype=getattr(torch, dtype), device=device) if extras else None
        return lambda: functions.causal_conv1d_fwd(
            x, weight, bias, residual=residual, activation="swish", implementation=implementation
        )

    benchmark(
        factory=factory,
        op="causal_conv1d_fwd",
        shape=list(shape),
        width=width,
        bias=extras,
        residual=extras,
        activation="swish",
        dtype=dtype,
        phase="forward",
    )
