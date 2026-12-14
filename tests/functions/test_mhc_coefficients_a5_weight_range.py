from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset.kernels.torch.mhc_coefficients import mhc_coefficients_fwd as reference
from tests._checks import assert_dual_close
from tests._checks import check_dual_reference

pytestmark = [pytest.mark.api("functions.mhc_coefficients"), pytest.mark.accuracy]


@pytest.fixture
def a5_triton(accuracy_backend):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.a5") or implementation not in (None, "triton"):
        pytest.skip("requires A5 Triton")
    return device


def make_overflow_inputs(kind):
    hidden = 1 if kind == "projection" else 4096
    width = 4 * hidden
    x = torch.full((1, 4, hidden), 2.0**32, dtype=torch.bfloat16)
    phi = torch.zeros((24, width), dtype=torch.float32)
    alpha = torch.tensor([2.0**-97, 2.0**-96, 2.0**-96], dtype=torch.float32)
    bias = torch.zeros(24, dtype=torch.float32)
    if kind == "projection":
        phi[0].fill_(2.0**95)
    else:
        # Put one 2**127 product in each of two K splits; their unscaled sum overflows.
        phi[0, 0] = phi[0, -1] = 2.0**95
        alpha[0] *= 2.0
        if kind == "mixed":
            phi[0, 1] = 2.0**85
            phi[1, 1] = 2.0**-20
            phi[4, 0] = -(2.0**96)
            phi[4, -1] = 2.0**94
            phi[5, 1] = 2.0**92
            phi[8, 0] = phi[8, -1] = 2.0**95
            phi[10, 1] = -(2.0**92)
            phi[23, -1] = 2.0**93
            bias[1] = 0.125
    return x, phi, alpha, bias


@pytest.mark.parametrize("kind", ("projection", "split_merge", "mixed"))
def test_mhc_coefficients_a5_weight_range(a5_triton, kind):
    data = tuple(t.to(a5_triton) for t in make_overflow_inputs(kind))
    eps = 1e-5
    check_dual_reference(
        partial(F.mhc_coefficients, rms_norm_eps=eps),
        data,
        implementation="triton",
        tier=1,
        golden_fn=partial(reference, rms_norm_eps=eps),
        golden_dtype=torch.float64,
        backward=False,
    )


@pytest.mark.parametrize(
    "x_values,weights,gain",
    [
        pytest.param((1, 1, 1, 1), (2.0**33, -(2.0**32), -(2.0**32), 2.0**-10), 2.0**10, id="ordered_sum"),
        pytest.param((2.0**-40, 1, 1, 0), (2.0**73, -(2.0**33), 2.0**-10, 0), 2.0**10, id="opposite_products"),
        pytest.param((1, 1, 1, 1), (1, -1 + 2.0**-14, 0, 0), 2.0**14, id="mantissa"),
    ],
)
def test_mhc_coefficients_a5_cancellation(a5_triton, x_values, weights, gain):
    x = torch.tensor(x_values, dtype=torch.bfloat16).reshape(1, 4, 1)
    phi = torch.zeros((24, 4), dtype=torch.float32)
    phi[0] = torch.tensor(weights, dtype=torch.float32)
    alpha = torch.tensor([gain, 1, 1], dtype=torch.float32)
    bias = torch.zeros(24, dtype=torch.float32)
    eps = 1e-6
    check_dual_reference(
        partial(F.mhc_coefficients, rms_norm_eps=eps),
        tuple(t.to(a5_triton) for t in (x, phi, alpha, bias)),
        implementation="triton",
        tier=1,
        golden_fn=partial(reference, rms_norm_eps=eps),
        golden_dtype=torch.float64,
        backward=False,
    )


def test_mhc_coefficients_a5_graph_updates_weights(a5_triton):
    cpu = make_overflow_inputs("mixed")
    x, phi, alpha, bias = (t.to(a5_triton) for t in cpu)
    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    eps = 1e-5
    with torch.npu.stream(stream):
        phi.zero_()
        F.mhc_coefficients(x, phi, alpha, bias, eps, implementation="triton")
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream):
            outputs = F.mhc_coefficients(x, phi, alpha, bias, eps, implementation="triton")

    cpu_x, original_phi, cpu_alpha, cpu_bias = cpu
    for updated in (original_phi, original_phi * (-0.5), torch.zeros_like(original_phi)):
        with torch.npu.stream(stream):
            phi.copy_(updated.to(a5_triton))
            graph.replay()
        stream.synchronize()
        cpu_inputs = (cpu_x, updated, cpu_alpha, cpu_bias)
        same = reference(*cpu_inputs, eps)
        golden = reference(*(t.double() for t in cpu_inputs), eps)
        for name, actual, expected, truth in zip(("pre", "post", "comb"), outputs, same, golden, strict=True):
            assert_dual_close(actual, expected, truth, torch.bfloat16, name=name, tier=1)
