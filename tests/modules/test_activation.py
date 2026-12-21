import pytest
import torch

from mojo_opset import Target
from mojo_opset import modules
from mojo_opset.functions._dispatch import resolve_implementation
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference

ACTIVATION_CASES = [
    pytest.param(name, op, options, marks=pytest.mark.api("modules." + name, ops=[op]))
    for name, op, options in [
        ("SiLU", "silu", {}),
        ("GELU", "gelu", {"approximate": "tanh"}),
        ("GELU", "gelu", {"approximate": "none"}),
        ("SwiGLU", "swiglu", {"swiglu_limit": 0.0}),
        ("SwiGLU", "swiglu", {"swiglu_limit": 0.5}),
        # Kimi-K3 activation_situ_beta / activation_situ_linear_beta.
        ("SituAndMul", "situ_and_mul", {"beta": 4.0, "linear_beta": 25.0}),
    ]
]


@pytest.mark.parametrize("name,op,options", ACTIVATION_CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.accuracy
def test_activation_accuracy(accuracy_backend, name, op, options, dtype):
    implementation, target, device = accuracy_backend
    selected = implementation or resolve_implementation(op, Target.parse(target))
    if options.get("approximate") == "none" and selected == "triton":
        pytest.skip("Triton GELU supports approximate='tanh' only")

    def run(*inputs, **selection):
        return getattr(modules, name)(**options, **selection)(*inputs)

    # situ_and_mul needs an even last dimension for its [gate | up] halves.
    width = 512 if op == "situ_and_mul" else 513
    inputs = tuple(torch.randn(7, width, device=device, dtype=dtype) for _ in range(2 if op == "swiglu" else 1))
    check_dual_reference(run, inputs, implementation=implementation)


@pytest.mark.api("modules.SituAndMul", ops=["situ_and_mul"])
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "shape,dtype",
    [
        pytest.param((0, 1024), torch.bfloat16, id="empty"),
        pytest.param((1, 2), torch.bfloat16, id="minimal"),
        pytest.param((33, 1026), torch.bfloat16, id="shifted-bf16"),
        pytest.param((33, 1026), torch.float32, id="shifted-f32"),
    ],
)
def test_situ_and_mul_module_accuracy(accuracy_backend, shape, dtype):
    """Module-level empty and minimum shapes plus a non-zero-mean input
    distribution under the Tier 1 dual check (the shared matrix above keeps a
    single 7-row shape for every activation)."""
    implementation, _, device = accuracy_backend

    def run(x, **selection):
        return modules.SituAndMul(beta=4.0, linear_beta=25.0, **selection)(x)

    torch.manual_seed(11)
    # Built in FP32 and quantized once so the inputs carry a non-zero mean
    # with a distinct scale, per the accuracy standard's input coverage.
    x = torch.randn(shape, device=device, dtype=torch.float32) * 0.5 + 3.0
    check_dual_reference(run, (x.to(dtype),), implementation=implementation)


@pytest.mark.parametrize("name,op,options", ACTIVATION_CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.bitwise
def test_activation_bitwise(accuracy_backend, name, op, options, dtype):
    implementation, target, device = accuracy_backend
    selected = implementation or resolve_implementation(op, Target.parse(target))
    if options.get("approximate") == "none" and selected == "triton":
        pytest.skip("Triton GELU supports approximate='tanh' only")
    module = getattr(modules, name)(implementation=implementation, **options)
    # situ_and_mul needs an even last dimension for its [gate | up] halves.
    width = 512 if op == "situ_and_mul" else 513
    inputs = tuple(
        torch.randn(7, width, device=device, dtype=dtype, requires_grad=True) for _ in range(2 if op == "swiglu" else 1)
    )
    assert_repeatable(module, inputs)
