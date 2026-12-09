# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset.kernels.torch.mhc_coefficients import mhc_coefficients_fwd as reference
from tests._checks import check_dual_reference

pytestmark = [pytest.mark.api("functions.mhc_coefficients"), pytest.mark.accuracy]

_CASES = [
    pytest.param(torch.float16, (1, 1, 1, 1), (2.0**-40,) * 4, 2.0**38, id="fp16_tiny"),
    pytest.param(torch.bfloat16, (2.0**32,) * 4, (2.0**95,) * 4, 2.0**-97, id="bf16_dot_overflow"),
    pytest.param(
        torch.float16,
        (0, 1, 1, 1),
        (2.0**12, 2.0**-40, 2.0**-40, 2.0**-40),
        2.0**38,
        id="fp16_mixed_zero_input",
    ),
    pytest.param(
        torch.float16,
        (1, 1, 1, 1),
        (2.0**12, -(2.0**12), 2.0**-40, 2.0**-40),
        2.0**39,
        id="fp16_mixed_cancel",
    ),
    pytest.param(
        torch.float16,
        (1, 1, 1, 1),
        (4097.0, -4097.0, 2.0**-40, 2.0**-40),
        2.0**39,
        id="fp16_cancel_with_rounding_residual",
    ),
    pytest.param(
        torch.float16,
        (0, 1, 1, 1),
        (4097.0, 2.0**-40, 2.0**-40, 2.0**-40),
        2.0**38,
        id="fp16_mixed_with_rounding_residual",
    ),
    pytest.param(
        torch.float16,
        (1, 1, 1, 1),
        (4097.75, -4096.0, 2.0**-40, 2.0**-40),
        1.0,
        id="fp16_near_cancel_preserves_rounding_residual",
    ),
    pytest.param(
        torch.bfloat16,
        (2.0**32,) * 4,
        (2.0**110, -(2.0**110), 2.0**95, 2.0**95),
        2.0**-96,
        id="bf16_mixed_cancel_overflow",
    ),
]


@pytest.mark.parametrize("dtype,x_values,phi_values,alpha_pre", _CASES)
def test_mhc_coefficients_a2_extremes(accuracy_backend, dtype, x_values, phi_values, alpha_pre):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.a2") or implementation not in (None, "triton"):
        pytest.skip("A2 Triton regression")
    x = torch.tensor(x_values, dtype=dtype).reshape(1, 4, 1)
    phi = torch.zeros((24, 4), dtype=torch.float32)
    phi[0] = torch.tensor(phi_values)
    alpha = torch.tensor([alpha_pre, 1.0, 1.0], dtype=torch.float32)
    bias = torch.zeros(24, dtype=torch.float32)
    inputs = tuple(t.to(device) for t in (x, phi, alpha, bias))
    rms_norm_eps = 1e-6
    check_dual_reference(
        F.mhc_coefficients,
        inputs,
        implementation=implementation,
        golden_fn=reference,
        golden_dtype=torch.float64,
        backward=False,
        rms_norm_eps=rms_norm_eps,
    )

    # Sum the products before normalization so opposing large terms cancel exactly.
    # The CPU linear references may lose small terms while accumulating the dot.
    dot = math.fsum(value * weight for value, weight in zip(x_values, phi_values, strict=True))
    rms = math.sqrt(math.fsum(value * value for value in x_values) / len(x_values) + rms_norm_eps)
    expected_pre = 1.0 / (1.0 + math.exp(-dot / rms * alpha_pre)) + 1e-6
    pre, _, _ = F.mhc_coefficients(*inputs, rms_norm_eps, implementation=implementation)
    assert pre[0, 0].item() == pytest.approx(expected_pre, abs=2e-4)
