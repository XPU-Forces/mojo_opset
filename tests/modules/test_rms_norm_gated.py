from functools import partial

import pytest
import torch

from mojo_opset import functions, modules
from tests._checks import assert_close, assert_repeatable, check_dual_reference
from tests._compile import compile_fullgraph

# (B, H, T, D, activation, dtype); all cases are kept above the 20us perf floor.
RMS_CASES = [
    (2, 32, 2048, 128, "silu", torch.float16),
    (2, 32, 1024, 256, "sigmoid", torch.bfloat16),
    (2, 16, 1024, 512, "sigmoid", torch.float16),
    (1, 16, 1024, 1024, "silu", torch.float16),
    (2, 8, 1024, 1024, "sigmoid", torch.bfloat16),
    (2, 4, 2048, 768, "sigmoid", torch.float16),
    (4, 8, 1024, 600, "sigmoid", torch.bfloat16),
    (2, 4, 2048, 1200, "silu", torch.bfloat16),
    # --- tiling boundaries: partial tiles, non-PoT/large D, tiny D, fp32 ---
    (2, 4, 257, 1536, "silu", torch.bfloat16),       # T % BT != 0 + D=1536 (strict-PoT overflow)
    (1, 1, 7, 128, "swish", torch.float16),           # T < BT, swish alias
    (1, 1, 1024, 1, "sigmoid", torch.bfloat16),       # D == 1
    (1, 1, 1, 128, "silu", torch.float32),            # T == 1, fp32
]

# 2D (T, D) cases; all cases are kept above the 20us perf floor.
# (T, D, activation, affine, dtype)
TWO_D_CASES = [
    (131072, 128, "silu", True, torch.bfloat16),
    (16384, 1024, "sigmoid", True, torch.float16),
    # --- baseline edge shapes: odd T / non-PoT D / tiny D ---
    (131072, 50, "sigmoid", True, torch.bfloat16),
    (131072, 64, "silu", True, torch.bfloat16),
    (1400, 3000, "sigmoid", True, torch.bfloat16),   # large non-PoT D
    (2050, 2048, "sigmoid", True, torch.bfloat16),   # odd T + PoT D
    (2734, 1536, "silu", True, torch.bfloat16),      # strict-PoT overflow case
    (3500, 1200, "sigmoid", True, torch.bfloat16),   # non-PoT D from profiling
    (4101, 1024, "silu", True, torch.bfloat16),      # T % BT != 0
    (65536, 128, "silu", True, torch.bfloat16),
    # --- minimal / boundary shapes ---
    (1, 128, "silu", True, torch.bfloat16),          # T == 1
    (7, 128, "sigmoid", True, torch.bfloat16),       # T < BT
    (255, 128, "silu", True, torch.bfloat16),        # one partial tile
    (256, 128, "sigmoid", True, torch.bfloat16),     # NT < NS
    (1024, 1, "silu", True, torch.bfloat16),         # D == 1
    (1024, 2049, "sigmoid", True, torch.bfloat16),   # D just above 2048 (large-BD band)
    (3, 7, "silu", True, torch.float32),             # tiny T/D, fp32
    (1024, 256, "silu", False, torch.bfloat16),      # no affine
]


def _tolerances(dtype):
    if dtype == torch.float32:
        return 1e-3, 1e-3
    if dtype == torch.float16:
        # fp16 has 10 mantissa bits; 2e-2 (the bf16 budget) is needlessly loose.
        return 5e-3, 5e-3
    return 2e-2, 2e-2


def _run_gated_case(accuracy_backend, cls, options, shape, dtype):
    implementation, _, device = accuracy_backend
    actual = cls(**options, device=device, dtype=dtype, implementation=implementation)
    reference = cls(**options, device=device, dtype=dtype, implementation="torch")
    with torch.no_grad():
        for parameter in actual.parameters():
            parameter.normal_()
        reference.load_state_dict(actual.state_dict())

    x = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_(True)
    reference_g = g.detach().clone().requires_grad_(True)

    y = actual(x, g)
    reference_y = reference(reference_x, reference_g)
    upstream = torch.randn_like(y)
    actual_grads = torch.autograd.grad(y, (x, g, *actual.parameters()), upstream)
    reference_grads = torch.autograd.grad(
        reference_y, (reference_x, reference_g, *reference.parameters()), upstream
    )

    rtol, atol = _tolerances(dtype)
    assert_close(y, reference_y, dtype=dtype, rtol=rtol, atol=atol, name="y")
    for index, (a, b) in enumerate(zip(actual_grads, reference_grads)):
        assert_close(a, b, dtype=dtype, rtol=rtol, atol=atol, name=f"grad[{index}]")


@pytest.mark.api("modules.FusedRMSNormGated", ops=["rms_norm_gated"])
@pytest.mark.parametrize(
    "B,H,T,D,activation,dtype",
    RMS_CASES,
    ids=[f"B{t[0]}_H{t[1]}_T{t[2]}_D{t[3]}_{t[4]}_{t[5]}" for t in RMS_CASES],
)
@pytest.mark.accuracy
def test_fused_rms_norm_gated_accuracy(accuracy_backend, B, H, T, D, activation, dtype):
    options = dict(
        hidden_size=D,
        elementwise_affine=True,
        activation=activation,
    )
    _run_gated_case(accuracy_backend, modules.FusedRMSNormGated, options, (B, H, T, D), dtype)


@pytest.mark.api("modules.FusedRMSNormGated", ops=["rms_norm_gated"])
@pytest.mark.parametrize(
    "T,D,activation,affine,dtype",
    TWO_D_CASES,
    ids=[f"T{t[0]}_D{t[1]}_{t[2]}_affine{t[3]}_{t[4]}" for t in TWO_D_CASES],
)
@pytest.mark.accuracy
def test_fused_rms_norm_gated_2d_accuracy(accuracy_backend, T, D, activation, affine, dtype):
    options = dict(
        hidden_size=D,
        elementwise_affine=affine,
        activation=activation,
    )
    _run_gated_case(accuracy_backend, modules.FusedRMSNormGated, options, (T, D), dtype)


# Bitwise repeatability: two identical calls must produce byte-identical forward
# outputs and gradients. Accuracy tolerances cannot catch a reduction whose
# summation order varies run to run, so this guards the determinism contract of the
# bwd dw/db path (per-program [NS, D] partials + host-side sum, no atomics).
BITWISE_CASES = [
    (2, 4, 256, 256, "silu", torch.float16),
    (2, 4, 256, 256, "sigmoid", torch.bfloat16),
    # T=2048 keeps NT > NS so each program runs several grid-stride rounds and the
    # per-round dw/db accumulation is exercised, not just the single-tile path.
    (2, 4, 2048, 256, "silu", torch.float16),
]


@pytest.mark.api("modules.FusedRMSNormGated", ops=["rms_norm_gated"])
@pytest.mark.parametrize(
    "B,H,T,D,activation,dtype",
    BITWISE_CASES,
    ids=[f"B{t[0]}_H{t[1]}_T{t[2]}_D{t[3]}_{t[4]}_{t[5]}" for t in BITWISE_CASES],
)
@pytest.mark.bitwise
def test_fused_rms_norm_gated_bitwise(accuracy_backend, B, H, T, D, activation, dtype):
    implementation, _, device = accuracy_backend
    module = modules.FusedRMSNormGated(
        D,
        elementwise_affine=True,
        activation=activation,
        device=device,
        dtype=dtype,
        implementation=implementation,
    )
    with torch.no_grad():
        module.weight.normal_()
    x = torch.randn((B, H, T, D), device=device, dtype=dtype, requires_grad=True)
    g = torch.randn((B, H, T, D), device=device, dtype=dtype, requires_grad=True)
    assert_repeatable(module, (x, g), parameters=tuple(module.parameters()))


@pytest.mark.api("functions.rms_norm_gated", ops=["rms_norm_gated"])
@pytest.mark.bitwise
def test_rms_norm_gated_bias_residual_bitwise(accuracy_backend):
    # The module does not expose bias/residual; cover both through the public API.
    implementation, _, device = accuracy_backend
    T, D, dtype = 128, 256, torch.bfloat16
    x = torch.randn((T, D), device=device, dtype=dtype, requires_grad=True)
    g = torch.randn((T, D), device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn(D, device=device, dtype=dtype, requires_grad=True)
    bias = torch.randn(D, device=device, dtype=dtype, requires_grad=True)
    residual = torch.randn((T, D), device=device, dtype=dtype, requires_grad=True)
    run = partial(
        functions.rms_norm_gated,
        activation="silu",
        residual=residual,
        implementation=implementation,
    )
    assert_repeatable(run, (x, g, weight, bias))


# ---------------------------------------------------------------------------
# Tier 1 dual reference: the accelerator must match both the CPU torch baseline
# and an independent +1-tier CPU golden in forward and backward, so a bug shared
# by the reference and the accelerator cannot pass unnoticed.
# ---------------------------------------------------------------------------


@pytest.mark.reference
@pytest.mark.accuracy
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_rms_norm_gated_dual_reference(accuracy_backend, activation, dtype):
    implementation, _, device = accuracy_backend
    T, D, eps = 37, 129, 1e-6
    x = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn(D, device=device, dtype=dtype, requires_grad=True)
    bias = torch.randn(D, device=device, dtype=dtype, requires_grad=True)
    residual = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)

    def run(x, g, weight, bias, residual, implementation):
        return functions.rms_norm_gated(
            x,
            g,
            weight=weight,
            bias=bias,
            activation=activation,
            eps=eps,
            residual=residual,
            implementation=implementation,
        )

    check_dual_reference(
        run,
        (x, g, weight, bias, residual),
        implementation=implementation,
        tier=1,
        backward=True,
    )


@pytest.mark.api("functions.rms_norm_gated", ops=["rms_norm_gated"])
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "dtype,mean_val,std_val",
    [
        (torch.float32, 256.0, 0.1),
        (torch.float16, 256.0, 0.5),
        (torch.bfloat16, 128.0, 2.0),
    ],
    ids=["fp32", "fp16", "bf16"],
)
def test_rms_norm_gated_large_mean_low_variance(accuracy_backend, dtype, mean_val, std_val):
    # A large common-mode value makes the variance a small difference of large
    # numbers, which is where the rstd reduction loses precision first.
    implementation, _, device = accuracy_backend
    T, D, eps = 64, 256, 1e-6
    x = (torch.randn(T, D, device=device, dtype=torch.float32) * std_val + mean_val).to(dtype)
    g = torch.randn(T, D, device=device, dtype=torch.float32).to(dtype)
    weight = torch.randn(D, device=device, dtype=torch.float32).to(dtype)

    def run(x, g, weight, implementation):
        return functions.rms_norm_gated(
            x, g, weight=weight, activation="silu", eps=eps, implementation=implementation
        )

    check_dual_reference(run, (x, g, weight), implementation=implementation, tier=1, backward=True)


@pytest.mark.api("functions.rms_norm_gated", ops=["rms_norm_gated"])
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_gated_residual_magnitude_disparity(accuracy_backend, dtype):
    # The residual is an order of magnitude smaller than x; adding it must still
    # move the pre-norm value and the residual gradient.
    implementation, _, device = accuracy_backend
    T, D, eps = 64, 256, 1e-6
    x = (torch.randn(T, D, device=device, dtype=torch.float32) * 2.0 + 16.0).to(dtype)
    residual = (torch.randn(T, D, device=device, dtype=torch.float32) * 0.08 + 0.15).to(dtype)
    g = torch.randn(T, D, device=device, dtype=torch.float32).to(dtype)
    weight = torch.randn(D, device=device, dtype=torch.float32).to(dtype)

    def run(x, g, weight, residual, implementation):
        return functions.rms_norm_gated(
            x,
            g,
            weight=weight,
            residual=residual,
            activation="silu",
            eps=eps,
            implementation=implementation,
        )

    check_dual_reference(run, (x, g, weight, residual), implementation=implementation, tier=1, backward=True)


@pytest.mark.api("functions.rms_norm_gated", ops=["rms_norm_gated"])
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_gated_bias_without_weight(accuracy_backend, dtype):
    # weight=None must not drop bias from the pre-gate term; dropping it changes
    # the gate gradient (dg = dy * (xhat + bias) * a'(g)).
    implementation, _, device = accuracy_backend
    T, D, eps = 64, 128, 1e-6
    x = torch.randn(T, D, device=device, dtype=dtype)
    g = torch.randn(T, D, device=device, dtype=dtype)
    bias = torch.randn(D, device=device, dtype=dtype)

    def run(x, g, bias, implementation):
        return functions.rms_norm_gated(
            x, g, bias=bias, activation="silu", eps=eps, implementation=implementation
        )

    check_dual_reference(run, (x, g, bias), implementation=implementation, tier=1, backward=True)


@pytest.mark.api("functions.rms_norm_gated", ops=["rms_norm_gated"])
@pytest.mark.accuracy
@pytest.mark.parametrize("differentiate", ["y", "residual_out"])
def test_rms_norm_gated_prenorm_single_grad(accuracy_backend, differentiate):
    # prenorm=True returns (y, residual_out); differentiating only one output must
    # not crash on a missing/None gradient for the other.
    implementation, _, device = accuracy_backend
    T, D, eps = 64, 128, 1e-6
    dtype = torch.bfloat16
    x = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn(D, device=device, dtype=dtype, requires_grad=True)
    residual = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)
    reference = tuple(t.detach().clone().requires_grad_(True) for t in (x, g, weight, residual))

    def call(impl, tensors):
        return functions.rms_norm_gated(
            tensors[0],
            tensors[1],
            weight=tensors[2],
            residual=tensors[3],
            prenorm=True,
            activation="silu",
            eps=eps,
            implementation=impl,
        )

    y, residual_out = call(implementation, (x, g, weight, residual))
    reference_y, reference_residual_out = call("torch", reference)
    assert_close(y, reference_y, dtype)
    assert_close(residual_out, reference_residual_out, dtype)

    index = 0 if differentiate == "y" else 1
    target = (y, residual_out)[index]
    reference_target = (reference_y, reference_residual_out)[index]
    grads = torch.autograd.grad(target.sum(), (x, g, weight, residual), allow_unused=True)
    reference_grads = torch.autograd.grad(
        reference_target.sum(), reference, allow_unused=True
    )
    for grad_index, (actual, expected) in enumerate(zip(grads, reference_grads)):
        if expected is None:
            assert actual is None
        else:
            assert_close(actual, expected, dtype, name=f"grad[{grad_index}]")


# ---------------------------------------------------------------------------
# Edge cases: empty rows, non-contiguous inputs, and input distributions.
# ---------------------------------------------------------------------------


@pytest.mark.api("functions.rms_norm_gated", ops=["rms_norm_gated"])
@pytest.mark.accuracy
@pytest.mark.parametrize("shape", [(0, 128), (0, 1024)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_gated_empty(accuracy_backend, shape, dtype):
    implementation, _, device = accuracy_backend
    x = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn(shape[-1], device=device, dtype=dtype, requires_grad=True)
    y = functions.rms_norm_gated(x, g, weight=weight, implementation=implementation)
    assert y.shape == shape and y.numel() == 0
    grads = torch.autograd.grad(y.sum(), (x, g, weight), allow_unused=True)
    assert grads[0].shape == shape and grads[0].numel() == 0
    assert grads[1].shape == shape and grads[1].numel() == 0
    assert grads[2].shape == (shape[-1],)


@pytest.mark.api("functions.rms_norm_gated", ops=["rms_norm_gated"])
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_gated_non_contiguous(accuracy_backend, dtype):
    implementation, _, device = accuracy_backend
    T, D = 64, 128
    # Transposed view: [D, T] -> [T, D] with column-major strides.
    x = torch.randn(D, T, device=device, dtype=dtype).t()
    g = torch.randn(T, D, device=device, dtype=dtype)[:, ::1]
    # Sliced view: every other column of a wider tensor.
    wide = torch.randn(T, 2 * D, device=device, dtype=dtype)
    x_sliced = wide[:, ::2]
    weight = torch.randn(D, device=device, dtype=dtype)
    assert not x.is_contiguous()
    assert not x_sliced.is_contiguous()

    for actual_x in (x, x_sliced):
        actual = functions.rms_norm_gated(actual_x, g, weight=weight, implementation=implementation)
        expected = functions.rms_norm_gated(
            actual_x.contiguous(), g.contiguous(), weight=weight, implementation="torch"
        )
        assert_close(actual, expected, dtype)


@pytest.mark.api("functions.rms_norm_gated", ops=["rms_norm_gated"])
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_gated_non_contiguous_backward(accuracy_backend, dtype):
    # Saved non-contiguous x/g must still produce the correct backward.
    implementation, _, device = accuracy_backend
    T, D = 64, 128
    x = torch.randn(D, T, device=device, dtype=dtype).t().requires_grad_(True)
    g = torch.randn(D, T, device=device, dtype=dtype).t().requires_grad_(True)
    weight = torch.randn(D, device=device, dtype=dtype)
    rx = x.detach().clone().requires_grad_(True)
    rg = g.detach().clone().requires_grad_(True)
    actual = functions.rms_norm_gated(x, g, weight=weight, implementation=implementation)
    reference = functions.rms_norm_gated(rx, rg, weight=weight, implementation="torch")
    assert_close(actual, reference, dtype)
    upstream = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (x, g), upstream)
    reference_grads = torch.autograd.grad(reference, (rx, rg), upstream)
    for index, (a, b) in enumerate(zip(actual_grads, reference_grads)):
        assert_close(a, b, dtype, name=f"grad[{index}]")


@pytest.mark.api("functions.rms_norm_gated", ops=["rms_norm_gated"])
@pytest.mark.accuracy
@pytest.mark.parametrize("shape", [(2, 257, 1536), (3, 7, 128)])
def test_rms_norm_gated_3d_accuracy(accuracy_backend, shape):
    # Leading dims are flattened; 3D must behave like the equivalent 2D case.
    implementation, _, device = accuracy_backend
    dtype = torch.bfloat16
    weight = torch.randn(shape[-1], device=device, dtype=dtype)
    x = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    rx = x.detach().clone().requires_grad_(True)
    rg = g.detach().clone().requires_grad_(True)
    actual = functions.rms_norm_gated(x, g, weight=weight, implementation=implementation)
    reference = functions.rms_norm_gated(rx, rg, weight=weight, implementation="torch")
    assert_close(actual, reference, dtype)
    upstream = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (x, g), upstream)
    reference_grads = torch.autograd.grad(reference, (rx, rg), upstream)
    for index, (a, b) in enumerate(zip(actual_grads, reference_grads)):
        assert_close(a, b, dtype, name=f"grad[{index}]")


@pytest.mark.api("functions.rms_norm_gated", ops=["rms_norm_gated"])
@pytest.mark.accuracy
@pytest.mark.parametrize("distribution", ["zeros", "large", "negative", "uniform"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_gated_distribution(accuracy_backend, distribution, dtype):
    implementation, _, device = accuracy_backend
    T, D = 128, 256
    if distribution == "zeros":
        x = torch.zeros((T, D), device=device, dtype=dtype)
    elif distribution == "large":
        x = torch.randn((T, D), device=device, dtype=dtype) * 1e3
    elif distribution == "negative":
        x = -torch.rand((T, D), device=device, dtype=dtype) - 1.0
    else:
        x = torch.rand((T, D), device=device, dtype=dtype)
    g = torch.randn((T, D), device=device, dtype=dtype)
    weight = torch.randn(D, device=device, dtype=dtype)
    actual = functions.rms_norm_gated(x, g, weight=weight, implementation=implementation)
    expected = functions.rms_norm_gated(x, g, weight=weight, implementation="torch")
    assert_close(actual, expected, dtype)


# ---------------------------------------------------------------------------
# torch.compile: the public entry must be traceable and keep the eager numerics.
# ---------------------------------------------------------------------------


@pytest.mark.api("functions.rms_norm_gated", ops=["rms_norm_gated"])
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_rms_norm_gated_compiled(accuracy_backend, backend):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU contiguous-output contract")
    implementation = implementation or "triton"
    T, D, dtype = 64, 128, torch.float16
    x = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn(D, device=device, dtype=dtype, requires_grad=True)

    def run(x, g, weight):
        return functions.rms_norm_gated(x, g, weight=weight, implementation=implementation)

    eager = run(x, g, weight)  # warm the host tiling cache before tracing
    reference = functions.rms_norm_gated(x, g, weight=weight, implementation="torch")
    try:
        compiled = compile_fullgraph(run, backend=backend)
        actual = compiled(x, g, weight)
        # Both entry points are torch.library.custom_op calls, so the backward is
        # traced through the same opaque op instead of the raw Triton launch.
        actual_grads = torch.autograd.grad(actual.sum(), (x, g, weight))
    finally:
        torch._dynamo.reset()
    reference_grads = torch.autograd.grad(reference.sum(), (x, g, weight))

    assert_close(actual, reference, dtype)
    for index, (a, b) in enumerate(zip(actual_grads, reference_grads)):
        assert_close(a, b, dtype=dtype, name=f"grad[{index}]")
    assert eager.shape == actual.shape
