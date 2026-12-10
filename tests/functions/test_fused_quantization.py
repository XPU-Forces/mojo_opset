from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from tests._checks import assert_close
from tests._checks import assert_dual_close
from tests._checks import _relocate_callable

SWIGLU_CASES = [(12, 64, [4, 3, 5]), (20, 128, [6, 4, 7, 3]), (24, 256, [5, 8, 4, 7]), (30, 512, [6, 3, 8, 5, 8])]


def check_grouped(actual, expected, *, swiglu=False):
    q_atol, scale_tol = (0, 1e-4) if swiglu else (1, 2e-3)
    assert_close(actual[0], expected[0], torch.float32, name="quantized", rtol=0, atol=q_atol)
    assert_close(actual[1], expected[1], torch.float32, name="scale", rtol=scale_tol, atol=scale_tol)


def swiglu_case(case, device, impl, *, activate_left=False, with_bias=False):
    tokens, width, counts = case
    x = torch.randint(-1024, 1024, (tokens, width * 2), dtype=torch.int32, device=device)
    token_count = torch.tensor(counts, dtype=torch.int64, device=device)
    activation_scale = torch.rand(tokens, device=device)
    weight_scale = torch.rand(len(counts), width * 2, device=device)
    quant_scale = torch.rand(len(counts), width, device=device)
    bias = torch.randn(len(counts), width * 2, device=device) if with_bias else None
    params = dict(weight_scale=weight_scale, quant_scale=quant_scale)
    options = dict(activate_left=activate_left)

    def call(x, activation_scale, bias, quant_offset, token_count):
        return F.dequant_swiglu_quant(
            x,
            **params,
            activation_scale=activation_scale,
            bias=bias,
            quant_offset=quant_offset,
            token_count=token_count,
            **options,
            implementation=impl,
        )

    def reference(x, activation_scale, bias, quant_offset, token_count):
        return F.dequant_swiglu_quant(
            x,
            **params,
            activation_scale=activation_scale,
            bias=bias,
            quant_offset=quant_offset,
            token_count=token_count,
            **options,
            implementation="torch",
        )

    return (
        partial(call, bias=bias, quant_offset=None, token_count=token_count),
        partial(reference, bias=bias, quant_offset=None, token_count=token_count),
        (x, activation_scale),
    )


@pytest.mark.api("functions.dequant_swiglu_quant")
@pytest.mark.accuracy
@pytest.mark.parametrize("case", SWIGLU_CASES)
def test_dequant_swiglu_quant_accuracy(accuracy_backend, case):
    impl, _, device = accuracy_backend
    call, reference, inputs = swiglu_case(case, device, impl)
    actual = call(*inputs)
    ref_cpu = _relocate_callable(reference, golden_dtype=None)
    cpu_inputs = tuple(t.cpu() for t in inputs)
    baseline = ref_cpu(*cpu_inputs)
    tokens, width, counts = case
    params_cpu = {
        k: v
        for cell in (ref_cpu.func.__closure__ or ())
        if isinstance(cell.cell_contents, dict) and "weight_scale" in cell.cell_contents
        for k, v in cell.cell_contents.items()
    }
    w_scale = params_cpu["weight_scale"].double().repeat_interleave(
        torch.tensor(counts, dtype=torch.int64), dim=0, output_size=tokens
    )
    q_scale = params_cpu["quant_scale"].double().repeat_interleave(
        torch.tensor(counts, dtype=torch.int64), dim=0, output_size=tokens
    )
    val = cpu_inputs[0].double() * w_scale * cpu_inputs[1].double().unsqueeze(-1)
    left, right = val.chunk(2, dim=-1)
    swiglu_f64 = torch.nn.functional.silu(right) * left
    golden_scale = (swiglu_f64 * q_scale).abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127
    assert_close(actual[0], baseline[0].to(device), torch.float32, name="quantized", rtol=0, atol=0)
    assert_dual_close(actual[1], baseline[1], golden_scale.squeeze(-1) if actual[1].ndim == 1 else golden_scale, torch.float32, name="scale")
