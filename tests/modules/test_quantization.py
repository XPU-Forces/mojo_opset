import copy

import pytest
import torch

from mojo_opset import functions
from mojo_opset import modules
from tests._checks import assert_close
from tests._checks import assert_dual_close

STATIC_QUANT_CASES = [
    (shape, (shape[-1],)) for shape in [(1, 128), (2, 256), (8, 512), (32, 1024), (64, 4096), (57, 7338), (128, 8192)]
] + [((2, 4, 128), (4, 128)), ((3, 8, 64), (8, 64)), ((5, 2, 16, 32), (16, 32))]


DEQUANT_CASES = [
    (shape, (shape[-1],)) for shape in [(1, 128), (4, 128), (16, 512), (32, 1024), (96, 4096), (128, 8192)]
] + STATIC_QUANT_CASES[-3:]


DYNAMIC_QUANT_SHAPES = [
    (1, 128),
    (8, 128),
    (17, 320),
    (24, 512),
    (48, 1536),
    (64, 2048),
    (3, 129),
    (7, 257),
    (15, 511),
    (31, 1023),
    (63, 2047),
    (96, 4097),
    (128, 6144),
    (257, 8192),
]


def make_static_quant_case(shape, scale_shape, dtype, device):
    x = torch.randn(shape, dtype=dtype, device=device)
    axes = tuple(range(x.ndim - len(scale_shape)))
    scale = (x.float().abs().amax(dim=axes) / 127).clamp(min=1e-10)
    return x, scale


QUANT_CASES = [
    (name, shape, scale_shape, dtype, False)
    for name, cases in (("StaticQuant", STATIC_QUANT_CASES), ("Dequant", DEQUANT_CASES))
    for shape, scale_shape in cases
    for dtype in (torch.float16, torch.bfloat16)
]
QUANT_CASES += [
    ("DynamicQuant", shape, (shape[-1],), dtype, False)
    for shape in DYNAMIC_QUANT_SHAPES
    for dtype in (torch.float16, torch.bfloat16)
]
QUANT_CASES += [("DynamicQuant", shape, None, torch.bfloat16, True) for shape in ((128,), (0, 128), (2, 128))]
QUANT_CASES = [
    pytest.param(
        case,
        id=(
            f"{case[0]}-shape{case[1]}-scale{case[2]}-{str(case[3]).removeprefix('torch.')}"
            f"-{'default' if case[5] else 'zeros' if case[4] else 'random'}"
        ),
    )
    for case in [(*case, False) for case in QUANT_CASES]
    + [(name, (3, 128), (128,), torch.bfloat16, False, True) for name in ("StaticQuant", "DynamicQuant", "Dequant")]
]


def _make_quant_case(case, backend):
    name, shape, scale_shape, dtype, zero, defaults = case
    implementation, _, device = backend
    if name == "Dequant" and defaults:
        inputs = (
            torch.randint(-127, 127, shape, dtype=torch.int8, device=device),
            torch.rand(shape[-1], device=device),
        )
        options = {}
    elif name == "Dequant":
        x, scale = make_static_quant_case(shape, scale_shape, dtype, device)
        q, _ = functions.static_quant(x, scale, implementation="torch")
        inputs = (q, scale)
        options = dict(output_dtype=dtype)
    elif name == "StaticQuant":
        x, scale = make_static_quant_case(shape, scale_shape, dtype, device)
        inputs, options = (x,), dict(input_size=scale_shape, device=device)
    else:
        inputs = ((torch.zeros if zero else torch.randn)(shape, device=device, dtype=dtype),)
        options = dict(input_size=None if zero else shape[-1], device=device)
    actual = getattr(modules, name)(**options, implementation=implementation)
    reference = getattr(modules, name)(**options, implementation="torch")
    with torch.no_grad():
        if name == "StaticQuant" and not defaults:
            actual.scale.copy_(scale)
        elif name == "DynamicQuant" and not zero and not defaults:
            actual.inv_smooth_scale.copy_((torch.rand(shape[-1], device=device) + 0.1).reciprocal())
        reference.load_state_dict(actual.state_dict())
    return actual, reference, inputs


def _quant_cases(name, *, grouped=False, zeros=False):
    # CI keeps each test function on one card; separate operators and layouts.
    cases = []
    for case in QUANT_CASES:
        operator, _, scale_shape, _, zero, _ = case.values[0]
        if operator == name and (len(scale_shape or ()) > 1) == grouped and zero == zeros:
            cases.append(case)
    return cases


def _check_quant_case(accuracy_backend, case):
    actual, reference, inputs = _make_quant_case(case, accuracy_backend)
    device = accuracy_backend[2]
    dtype = case[3]
    cpu_ref = copy.deepcopy(reference).to("cpu")
    cpu_inputs = tuple(t.cpu() for t in inputs)
    output, baseline = actual(*inputs), cpu_ref(*cpu_inputs)
    if case[0] == "Dequant":
        out_dt = output.dtype
        g_dt = torch.float64 if out_dt == torch.float32 else torch.float32
        golden = (cpu_inputs[0].to(g_dt) * cpu_inputs[1].to(g_dt))
        assert_dual_close(output, baseline, golden, out_dt, allow_fp32_golden=(g_dt == torch.float32))
    else:
        assert_close(output[0], baseline[0].to(device), rtol=0, atol=0 if case[4] else 1)
        if case[4] or case[0] == "StaticQuant":
            assert_close(output[1], baseline[1].to(device), rtol=0, atol=0)
        else:
            gold_ref = copy.deepcopy(reference).to(device="cpu", dtype=torch.float32)
            golden = gold_ref(*(t.cpu().float() for t in inputs))
            assert_dual_close(output[1], baseline[1], golden[1], dtype, name="scale", allow_fp32_golden=True)


@pytest.mark.api("modules.StaticQuant", ops=["static_quant"])
@pytest.mark.parametrize("case", _quant_cases("StaticQuant"))
@pytest.mark.accuracy
def test_static_quant_accuracy(accuracy_backend, case):
    _check_quant_case(accuracy_backend, case)


@pytest.mark.api("modules.Dequant", ops=["dequant"])
@pytest.mark.parametrize("case", _quant_cases("Dequant"))
@pytest.mark.accuracy
def test_dequant_accuracy(accuracy_backend, case):
    _check_quant_case(accuracy_backend, case)


@pytest.mark.api("modules.DynamicQuant", ops=["dynamic_quant"])
@pytest.mark.parametrize("case", _quant_cases("DynamicQuant"))
@pytest.mark.accuracy
def test_dynamic_quant_accuracy(accuracy_backend, case):
    _check_quant_case(accuracy_backend, case)


@pytest.mark.api("modules.StaticQuant", ops=["static_quant"])
@pytest.mark.parametrize("case", _quant_cases("StaticQuant", grouped=True))
@pytest.mark.accuracy
def test_static_quant_grouped_accuracy(accuracy_backend, case):
    _check_quant_case(accuracy_backend, case)


@pytest.mark.api("modules.Dequant", ops=["dequant"])
@pytest.mark.parametrize("case", _quant_cases("Dequant", grouped=True))
@pytest.mark.accuracy
def test_dequant_grouped_accuracy(accuracy_backend, case):
    _check_quant_case(accuracy_backend, case)


@pytest.mark.api("modules.DynamicQuant", ops=["dynamic_quant"])
@pytest.mark.parametrize("case", _quant_cases("DynamicQuant", zeros=True))
@pytest.mark.accuracy
def test_dynamic_quant_zeros_accuracy(accuracy_backend, case):
    _check_quant_case(accuracy_backend, case)
