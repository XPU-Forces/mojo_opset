import pytest
import torch

from mojo_opset import functions
from tests.performance._workload import training


@pytest.mark.api("functions.kimi_rms_norm")
@pytest.mark.parametrize("shape", [(32, 1024), (64, 8192), (57, 7338), (2, 32769)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fp32_weight", [False, True])
def test_kimi_rms_norm(benchmark, perf_environment, shape, dtype, fp32_weight):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.randn(shape, dtype=dtype, device=device)
        weight = torch.randn(shape[-1], dtype=torch.float32 if fp32_weight else dtype, device=device)
        return lambda: functions.kimi_rms_norm(x, weight, implementation=implementation)

    benchmark(factory=factory, op="kimi_rms_norm", shape=list(shape), dtype=str(dtype),
              weight_dtype=str(torch.float32 if fp32_weight else dtype), phase="forward")


# Union of original perf and perf_new function cases.
@pytest.mark.api("functions.rms_norm")
@pytest.mark.parametrize(
    "shape,dtype,gradient",
    [
        (shape, dtype, "uniform")
        for shape in [(32, 1024), (64, 8192), (57, 7338), (77, 489), (763, 8777), (7762, 18778)]
        for dtype in [torch.float32, torch.bfloat16]
    ]
    + [(shape, torch.bfloat16, "normal") for shape in [(32, 1024), (64, 8192)]],
)
@pytest.mark.parametrize("phase", ["forward", "backward"])
def test_rms_norm(benchmark, perf_environment, shape, dtype, gradient, phase):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.randn(shape, dtype=dtype, device=device, requires_grad=True)
        weight = torch.randn(shape[-1], dtype=torch.float32, device=device, requires_grad=True)
        return training(
            lambda: functions.rms_norm(x, weight, 1e-6, implementation=implementation),
            (x, weight),
            phase,
            grad_factory=torch.rand_like if gradient == "uniform" else torch.randn_like,
        )

    benchmark(
        factory=factory,
        op="rms_norm",
        shape=list(shape),
        dtype=str(dtype),
        gradient=gradient,
        weight_dtype="float32",
        phase=phase,
    )


@pytest.mark.api("functions.rms_norm")
@pytest.mark.parametrize(
    "parent_shape,head_slice,dtype",
    [
        ((1, 1024, 38, 256), (2, 38), torch.bfloat16),
        ((1, 1024, 38, 256), (0, 2), torch.bfloat16),
        ((1, 1024, 2, 3072), (0, 1), torch.bfloat16),
    ],
)
@pytest.mark.parametrize("phase", ["forward", "backward"])
def test_rms_norm_outer_strided(benchmark, perf_environment, parent_shape, head_slice, dtype, phase):
    _, device, _, implementation = perf_environment
    start, end = head_slice
    shape = (*parent_shape[:-2], end - start, parent_shape[-1])

    def factory():
        packed = torch.randn(parent_shape, dtype=dtype, device=device)
        x = packed[:, :, start:end, :].requires_grad_(True)
        weight = torch.randn(parent_shape[-1], dtype=torch.float32, device=device, requires_grad=True)
        return training(
            lambda: functions.rms_norm(x, weight, 1e-6, implementation=implementation),
            (x, weight),
            phase,
            grad_factory=torch.randn_like,
        )

    benchmark(
        factory=factory,
        op="rms_norm",
        shape=list(shape),
        parent_shape=list(parent_shape),
        dtype=str(dtype),
        layout="outer_strided",
        weight_dtype="float32",
        phase=phase,
    )
