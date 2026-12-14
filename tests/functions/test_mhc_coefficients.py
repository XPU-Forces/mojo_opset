import math

from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from mojo_opset.kernels.torch.mhc_coefficients import mhc_coefficients_fwd as reference
from tests._checks import assert_dual_close
from tests._checks import check_dual_reference
from tests._compile import compile_fullgraph

BF16 = torch.bfloat16
FP16 = torch.float16
PERF_CASES = (
    ((1, 16384, 4, 7168), BF16, 39573, 1e-6, False),
    ((1, 16384, 4, 4096), BF16, 39571, 1e-6, False),
    ((1, 8192, 4, 4096), BF16, 39592, 1e-5, False),
    ((21, 256, 4, 7168), BF16, 39535, 1e-6, True),
    ((21, 256, 4, 7168), FP16, 39537, 1e-6, True),
    ((5376, 4, 7168), BF16, 39559, 1e-6, True),
    ((5376, 4, 4096), FP16, 39558, 1e-6, True),
    ((21, 256, 4, 4096), FP16, 39534, 1e-6, True),
    ((21, 256, 4, 4096), BF16, 39536, 1e-6, True),
    ((1, 4096, 4, 4096), BF16, 39602, 1e-5, False),
)
ACCURACY_CASES = PERF_CASES + (
    ((2, 0, 4, 4096), BF16, 3901, 1e-5, False),
    ((1, 4, 4096), FP16, 3902, 1e-5, False),
    ((1, 63, 4, 4096), FP16, 3903, 1e-6, False),
    ((1, 64, 4, 4096), BF16, 3904, 1e-5, False),
    ((1, 65, 4, 7168), BF16, 3905, 1e-6, False),
    ((2, 257, 4, 513), FP16, 3906, 1e-5, False),
    ((65, 4, 1), BF16, 3907, 1e-5, False),
    ((7, 4, 8192), FP16, 3908, 1e-5, False),
)


def case_name(case):
    shape, dtype, *_ = case
    return "x".join(map(str, shape)) + "-" + str(dtype).removeprefix("torch.")


def make_inputs(case):
    shape, dtype, seed, _, wide_range = case
    generator = torch.Generator().manual_seed(seed)
    width = 4 * shape[-1]
    if wide_range:
        # Preserve the bounds of the portable benchmark inputs.
        bound = 0.0078125 if shape[-1] == 4096 else 0.0059056949

        def uniform(shape, low, high):
            return torch.empty(shape, dtype=torch.float32).uniform_(low, high, generator=generator)

        x = uniform(shape, 1, min(100_000, torch.finfo(dtype).max)).to(dtype)
        return x, uniform((24, width), -bound, bound), uniform((3,), -0.5, 0.5), uniform((24,), -0.2, 0.2)

    x = torch.empty(shape, dtype=dtype).normal_(generator=generator)
    phi = torch.empty((24, width), dtype=torch.float32).normal_(std=1 / math.sqrt(width), generator=generator)
    alpha = torch.tensor([0.16, 0.24, 0.12], dtype=torch.float32)
    bias = torch.randn((24,), generator=generator, dtype=torch.float32) * 0.25
    return x, phi, alpha, bias


pytestmark = pytest.mark.api("functions.mhc_coefficients")


@pytest.fixture
def provider(accuracy_backend):
    implementation, target, device = accuracy_backend
    if not target.startswith(("npu.a2", "npu.a5")) or implementation not in (None, "triton"):
        pytest.skip("MHC accelerator coverage requires the Ascend Triton provider")
    return implementation, device


@pytest.mark.accuracy
@pytest.mark.parametrize("case", ACCURACY_CASES, ids=case_name)
def test_mhc_coefficients_accuracy(provider, case):
    implementation, device = provider
    inputs = tuple(x.to(device) for x in make_inputs(case))
    eps = case[3]
    check_dual_reference(
        partial(F.mhc_coefficients, rms_norm_eps=eps),
        inputs,
        implementation=implementation,
        golden_fn=partial(reference, rms_norm_eps=eps),
        golden_dtype=torch.float64,
        backward=False,
    )


@pytest.mark.reference
def test_mhc_coefficients_reference():
    x, phi, alpha, bias = make_inputs(((2, 3, 4, 17), BF16, 3909, 1e-5, False))
    pre, post, comb = F.mhc_coefficients(x, phi.zero_(), alpha, bias.zero_(), implementation="torch")
    torch.testing.assert_close(pre, torch.full((2, 3, 4), 0.5 + 1e-6), atol=0, rtol=0)
    torch.testing.assert_close(post, torch.ones((2, 3, 4)), atol=0, rtol=0)
    torch.testing.assert_close(comb, torch.full((2, 3, 4, 4), 0.25), atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match="contiguous"):
        F.mhc_coefficients(x[..., ::2], phi[:, :36], alpha, bias, implementation="torch")
    with pytest.raises(ValueError, match="finite and positive"):
        F.mhc_coefficients(x, phi, alpha, bias, 0.0, implementation="torch")
    oversized = torch.empty((50_000_000, 4, 1), dtype=BF16, device="meta")
    with pytest.raises(ValueError, match="int32 indexing"):
        F.mhc_coefficients(oversized, phi, alpha, bias, implementation="torch")
    with pytest.raises(RuntimeError, match="autograd"):
        F.mhc_coefficients(x, phi.requires_grad_(), alpha, bias, implementation="torch")


@pytest.mark.accuracy
def test_mhc_coefficients_fullgraph(provider):
    implementation, device = provider
    preload("mhc_coefficients", implementation=implementation)
    inputs = tuple(t.to(device) for t in make_inputs(((1, 17, 4, 4096), BF16, 3910, 1e-5, False)))
    run = partial(F.mhc_coefficients, implementation=implementation)
    compiled = compile_fullgraph(run, backend="aot_eager")
    for eps in (1e-5, 1e-6, 1e-5):
        eager = run(*inputs, rms_norm_eps=eps)
        result = compiled(*inputs, rms_norm_eps=eps)
        for actual, expected in zip(result, eager, strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)


@pytest.mark.accuracy
def test_mhc_coefficients_near_cancellation(provider):
    implementation, device = provider
    x = torch.ones((1, 4, 1), dtype=FP16)
    phi = torch.zeros((24, 4), dtype=torch.float32)
    phi[0, :2] = torch.tensor([4097.75, -4096.0])
    alpha = torch.ones(3, dtype=torch.float32)
    bias = torch.zeros(24, dtype=torch.float32)
    inputs = tuple(t.to(device) for t in (x, phi, alpha, bias))
    eps = 1e-6
    check_dual_reference(
        F.mhc_coefficients,
        inputs,
        implementation=implementation,
        golden_fn=reference,
        golden_dtype=torch.float64,
        backward=False,
        rms_norm_eps=eps,
    )

    # The first two weights cancel except for a residual of 1.75.
    expected_pre = 1.0 / (1.0 + math.exp(-1.75 / math.sqrt(1.0 + eps))) + 1e-6
    pre, _, _ = F.mhc_coefficients(*inputs, eps, implementation=implementation)
    assert pre[0, 0].item() == pytest.approx(expected_pre, abs=2e-4)


@pytest.mark.accuracy
def test_mhc_coefficients_graph_updates_weights(provider):
    implementation, device = provider
    eps = 1e-5
    cpu = make_inputs(((1, 4, 4096), BF16, 3911, eps, False))
    run = partial(F.mhc_coefficients, rms_norm_eps=eps, implementation=implementation)
    stream = torch.npu.Stream(device=device)
    graph = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        x, phi, alpha, bias = (t.to(device) for t in cpu)
        phi.zero_()
        run(x, phi, alpha, bias)
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream):
            outputs = run(x, phi, alpha, bias)

    cpu_x, original_phi, cpu_alpha, cpu_bias = cpu
    for updated in (original_phi, original_phi * (-0.5), torch.zeros_like(original_phi)):
        with torch.npu.stream(stream):
            phi.copy_(updated)
            graph.replay()
        stream.synchronize()
        cpu_inputs = (cpu_x, updated, cpu_alpha, cpu_bias)
        same = reference(*cpu_inputs, eps)
        golden = reference(*(t.double() for t in cpu_inputs), eps)
        for name, actual, expected, truth in zip(("pre", "post", "comb"), outputs, same, golden, strict=True):
            assert_dual_close(actual, expected, truth, BF16, name=name, tier=1)
