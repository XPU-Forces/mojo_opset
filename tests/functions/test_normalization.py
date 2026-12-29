from contextlib import nullcontext
from functools import partial
from unittest.mock import patch

import pytest
import torch

from mojo_opset import Target
from mojo_opset import functions
from mojo_opset import functions as F
from mojo_opset import preload
from mojo_opset.functions._dispatch import resolve_implementation
from tests._checks import assert_dual_close
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference
from tests._compile import compile_fullgraph

from .._checks import assert_close


# 15 组 shape/layout × 2 dtype × 2 权重精度 = 60 例；覆盖一维、空张量、非 2 的幂、隔列、转置和大宽度。
KIMI_CASES = [
    ((1,), "contiguous"),
    ((0, 128), "contiguous"),
    ((5, 127), "contiguous"),
    ((5, 128), "contiguous"),
    ((5, 129), "contiguous"),
    ((513,), "contiguous"),
    ((5, 32769), "contiguous"),
    ((5, 65537), "contiguous"),
    ((7, 128), "last_stride"),
    ((5, 513), "last_stride"),
    ((5, 2049), "last_stride"),
    ((2, 3, 1025), "last_stride"),
    ((3, 513), "transpose"),
    ((3, 4097), "transpose"),
    ((2, 3, 513), "transpose"),
]


def _kimi_input(shape, layout, dtype, device):
    width = shape[-1]
    if layout == "last_stride":
        return torch.randn((*shape[:-1], width * 2), dtype=dtype, device=device)[..., ::2]
    if layout == "transpose":
        # 交换前两维：2D 时原始形状为 (width, n)，3D 时为 (n, m, width) -> (m, n, width)
        raw = (width, shape[0]) if len(shape) == 2 else (shape[1], shape[0], width)
        return torch.randn(raw, dtype=dtype, device=device).transpose(0, 1)
    return torch.randn(shape, dtype=dtype, device=device)


def _kimi_rms_norm_golden(x, weight, eps=1e-6):
    # FP32 golden of the upcast inputs: no input-dtype rounding of the normalized value.
    return weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


@pytest.mark.api("functions.kimi_rms_norm")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fp32_weight", [False, True])
@pytest.mark.parametrize("shape,layout", KIMI_CASES)
def test_kimi_rms_norm_accuracy(accuracy_backend, dtype, fp32_weight, shape, layout):
    """Shapes and layouts stay within the Tier 1 dual-reference budget."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(43)
    x = _kimi_input(shape, layout, dtype, device)
    weight = torch.randn(shape[-1] * 2, dtype=torch.float32 if fp32_weight else dtype, device=device)[::2]
    check_dual_reference(F.kimi_rms_norm, (x, weight), implementation=implementation, golden_fn=_kimi_rms_norm_golden,
                         backward=False)
    actual = F.kimi_rms_norm(x, weight, implementation=implementation)
    assert actual.shape == x.shape and actual.dtype == torch.promote_types(x.dtype, weight.dtype)
    assert actual.is_contiguous()


# Standard section 4: non-zero mean with a shifted scale, and large-mean small-variance rows.
KIMI_DISTRIBUTION_CASES = [
    ("shifted-scale", (33, 5137)),
    ("shifted-scale", (2, 3, 7168)),
    ("large-mean-low-variance", (128, 5120)),
    ("large-mean-low-variance", (7, 8192)),
]


@pytest.mark.api("functions.kimi_rms_norm")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fp32_weight", [False, True])
@pytest.mark.parametrize("distribution,shape", KIMI_DISTRIBUTION_CASES)
def test_kimi_rms_norm_input_distributions(accuracy_backend, dtype, fp32_weight, distribution, shape):
    """Non-zero-mean, rescaled and large-mean rows under the Tier 1 dual-reference check."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(2026)
    x = torch.randn(shape, device=device, dtype=torch.float32)
    if distribution == "shifted-scale":
        x = x * 1.6 + 2.0
    else:
        x = x * (0.5 if dtype == torch.float16 else 2.0) + (256.0 if dtype == torch.float16 else 128.0)
    # Quantize once so the inputs really carry the intended mean and scale; the golden
    # re-upcasts the same quantized values.
    x = x.to(dtype)
    weight = (torch.randn(shape[-1], device=device, dtype=torch.float32) * 1.5 + 0.5).to(
        torch.float32 if fp32_weight else dtype)
    check_dual_reference(F.kimi_rms_norm, (x, weight), implementation=implementation, golden_fn=_kimi_rms_norm_golden,
                         backward=False)

GROUP_LEADING_SHAPES = [((7, 128), (3, 128)), ((7, 2, 128), (3, 4, 128))]


GROUP_SHAPES = [
    (1024, (16, 4), 96),
    (798, (16, 4, 8, 2), 128),
    (8000, (48, 8, 16, 4), 128),
    (17, (3, 5), 128),
    (33, (2, 7, 1), 128),
    (65, (4, 4, 4, 4), 128),
    (129, (1, 3, 5, 7), 128),
    (257, (6, 2), 192),
    (513, (8, 8, 8), 256),
    (1025, (12, 6, 3, 1), 128),
    (2049, (5, 9, 7, 3), 64),
]


NORM_SHAPES = [(32, 1024), (64, 8192), (57, 7338), (2, 256), (7762, 18778)]


RESIDUAL_SHAPES = NORM_SHAPES[:-1]


def assert_norm_close(actual, expected, *, rms=False):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype and actual.device == expected.device
    rtol, atol = (6e-3, 3e-2) if rms else (1e-2, 5e-2)
    assert_close(actual.float(), expected.float(), torch.float32, rtol=rtol, atol=atol)


M15_RMS_SHAPES = [(13, 192), (257, 6144)]


MOJO_RMS_SHAPES = [(32, 1024), (64, 8192), (57, 7338), (77, 489), (763, 8777), (7762, 18778)]


RMS_NORM_CASES = [(shape, torch.float32) for shape in MOJO_RMS_SHAPES + M15_RMS_SHAPES] + [
    ((7, 513), None),
    ((2, 7, 513), None),
]


@pytest.mark.api("functions.rms_norm")
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("shape,weight_dtype", RMS_NORM_CASES)
@pytest.mark.accuracy
def test_rms_norm_accuracy(accuracy_backend, dtype, shape, weight_dtype):
    implementation, target, device = accuracy_backend
    x_f32 = torch.randn(shape, device=device, dtype=torch.float32)
    if shape == (64, 8192):
        x_f32 = x_f32 * 1.6 + 2.0
    inputs = (
        x_f32.to(dtype).requires_grad_(True),
        torch.randn(shape[-1], device=device, dtype=weight_dtype or dtype, requires_grad=True),
    )
    check_dual_reference(F.rms_norm, inputs, implementation=implementation)


@pytest.mark.api("functions.rms_norm")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rms_norm_a2_large_128_training(accuracy_backend, operator_test, dtype):
    _, target, device = accuracy_backend
    if not target.startswith("npu.a2") or operator_test["rms_norm"] != "triton":
        pytest.skip("requires A2 Triton RMSNorm")
    import torch_npu

    from mojo_opset.kernels.npu_a2_triton import rmsnorm

    rows = 866304
    x = torch.randn(2, rows // 2, 128, dtype=dtype, device=device)
    x[0, 0, :2] = 1.0
    x[0, 1, :2] = -1.0
    weight = torch.randn(128, dtype=torch.bfloat16, device=device)
    weight[0] = -0.0
    weight[1] = 0.0

    with patch.object(torch_npu, "npu_rms_norm", wraps=torch_npu.npu_rms_norm) as vendor_forward:
        rmsnorm.rms_norm_fwd(x.view(rows, 128)[:-1], weight, 1e-6)
        vendor_forward.assert_not_called()
        y, rstd = rmsnorm.rms_norm_fwd(x, weight, 1e-6)
        vendor_forward.assert_called_once()
    ref_y, ref_rstd = rmsnorm.rmsnorm_fwd_impl(x, weight, 1e-6, offset=0.0, casting_mode_int=1)
    assert y.shape == x.shape and y.dtype == dtype
    assert torch.equal(y.view(torch.uint8), ref_y.view(torch.uint8))  # Includes the signs of zero outputs.
    assert rstd.shape == (rows,) and rstd.dtype == torch.float32
    assert torch.equal(rstd, ref_rstd)

    dy = torch.randn_like(x)
    dx, dw = rmsnorm.rms_norm_bwd(dy, x, weight, rstd)
    ref_dx, ref_dw = rmsnorm.rmsnorm_train_bwd_impl(dy, x, weight, ref_rstd)
    assert dx.dtype == x.dtype and torch.equal(dx, ref_dx)
    assert dw.dtype == weight.dtype and torch.equal(dw, ref_dw)


@pytest.mark.api("functions.rms_norm")
@pytest.mark.accuracy
def test_rms_norm_a2_dynamic_rows(accuracy_backend, operator_test):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.a2") or operator_test["rms_norm"] != "triton":
        pytest.skip("requires A2 Triton RMSNorm")
    from mojo_opset.kernels.npu_a2_triton import rmsnorm

    caches = getattr(rmsnorm._rmsnorm_bwd_kernel, "kernel_cache", None)
    cache = caches[torch.npu.current_device()] if caches is not None else None
    x = torch.randn(4096, 128, dtype=torch.float32, device=device, requires_grad=True)
    weight = torch.randn(128, dtype=torch.float32, device=device, requires_grad=True)
    dy = torch.randn_like(x)

    def gradients_in_order(order):
        gradients = {}
        with patch.dict(cache, clear=True) if cache is not None else nullcontext():
            # 1 row has its own tile. 97 and 4096 rows share the 32-row tile.
            for rows, expected_entries in zip(order, (1, 2, 2)):
                x_rows = x[:rows]
                y = F.rms_norm(x_rows, weight, implementation=implementation)
                gradients[rows] = torch.autograd.grad(y, (x_rows, weight), dy[:rows])
                if cache is not None:
                    assert len(cache) == expected_entries
        return gradients

    small_first = gradients_in_order((1, 4096, 97))
    large_first = gradients_in_order((4096, 1, 97))
    for rows in small_first:
        for actual, expected in zip(small_first[rows], large_first[rows]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    check_dual_reference(F.rms_norm, (x[:97], weight), implementation=implementation)


@pytest.mark.api("functions.rms_norm", "functions.rms_norm_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize("cols", [128, 4096])
def test_rms_norm_a2_zero_rows(accuracy_backend, operator_test, cols, monkeypatch):
    _, target, device = accuracy_backend
    if not target.startswith("npu.a2") or operator_test["rms_norm"] != "triton":
        pytest.skip("requires A2 Triton RMSNorm")
    from mojo_opset.kernels.npu_a2_triton import rmsnorm

    # Empty tensors must return before reaching either width's kernel launch.
    for name in (
        "_rmsnorm_infer_small_cols_kernel",
        "_rmsnorm_infer_kernel",
        "_rmsnorm_fwd_kernel",
        "_rmsnorm_bwd_kernel",
        "_rmsnorm_bwd_large_cols_kernel",
    ):
        monkeypatch.setattr(rmsnorm, name, None)

    x = torch.empty(2, 0, cols, dtype=torch.bfloat16, device=device)
    weight = x.new_ones((cols,))
    infer_y = rmsnorm.rms_norm_infer_fwd(x, weight, 1e-6)
    y, rstd = rmsnorm.rms_norm_fwd(x, weight, 1e-6)
    dx, dw = rmsnorm.rmsnorm_train_bwd_impl(torch.empty_like(x), x, weight, rstd)
    for empty in (infer_y, y, dx):
        assert empty.shape == x.shape and empty.dtype == x.dtype and empty.device == x.device
    assert rstd.shape == (0,) and rstd.dtype == torch.float32 and rstd.device == x.device
    torch.testing.assert_close(dw, torch.zeros_like(weight), rtol=0, atol=0)


@pytest.mark.accuracy
@pytest.mark.parametrize(
    "op,shape,dtype,strided,has_weight,has_bias,shape_budget",
    [
        pytest.param(op, shape, dtype, strided, weight, bias, budget, marks=pytest.mark.api("functions." + op))
        for op in ("layer_norm_infer", "rms_norm_infer")
        for shape, dtype, strided, weight, bias, budget in [
            (shape, dtype, False, True, True, True)
            for shape in NORM_SHAPES
            for dtype in (torch.float16, torch.bfloat16)
        ]
        + [
            ((2, 13, dim), dtype, True, True, True, False)
            for dim in (128, 513)
            for dtype in (torch.float32, torch.bfloat16)
        ]
        + (
            [
                ((17, 128), torch.float32, False, weight, bias, False)
                for weight, bias in ((False, False), (True, False), (False, True))
            ]
            if op == "layer_norm_infer"
            else []
        )
    ],
)
def test_normalization_infer_accuracy(accuracy_backend, op, shape, dtype, strided, has_weight, has_bias, shape_budget):
    implementation, target, device = accuracy_backend
    if not has_weight or not has_bias:
        selected = implementation or resolve_implementation(op, Target.parse(target))
        if selected == "ixformer":
            pytest.skip("ixformer LayerNorm requires affine parameters")
    if shape_budget:
        torch.manual_seed(43)
    x = torch.randn(shape, dtype=dtype, device=device)
    if strided:
        x = x.transpose(0, 1)
    weight = torch.randn(shape[-1], dtype=dtype, device=device) if has_weight else None
    inputs = (x, weight)
    if op == "layer_norm_infer":
        inputs += (torch.randn(shape[-1], dtype=dtype, device=device) if has_bias else None,)
    fn = getattr(F, op)
    check_dual_reference(partial(fn, eps=1e-5), inputs, implementation=implementation, backward=False)
    if strided:
        actual = fn(*inputs, eps=1e-5, implementation=implementation)
        assert actual.is_contiguous()


@pytest.mark.api("functions.group_rms_norm_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "tokens,heads,dim,dtype,affine,packed,shape_budget",
    [
        (17, (4, 2), 128, dtype, affine, True, False)
        for dtype in (torch.float32, torch.bfloat16)
        for affine in (True, False)
    ]
    + [
        (tokens, heads, dim, dtype, True, True, True)
        for tokens, heads, dim in GROUP_SHAPES
        for dtype in (torch.float16, torch.bfloat16)
    ]
    + [
        (3, tuple(range(1, count + 1)), dim, dtype, affine, False, False)
        for count, dim in ((1, 128), (5, 128), (4, 2048), (2, 4096), (4, 4096), (2, 8192), (4, 10240), (2, 16384))
        for dtype in (torch.float32, torch.bfloat16)
        for affine in (True, False)
    ],
)
def test_group_rms_norm_infer_accuracy(accuracy_backend, tokens, heads, dim, dtype, affine, packed, shape_budget):
    implementation, _, device = accuracy_backend
    if shape_budget:
        torch.manual_seed(43)
    if packed:
        groups = list(torch.randn(tokens, sum(heads), dim, device=device, dtype=dtype).split(heads, dim=1))
    else:
        groups = [torch.randn(tokens, head, dim, device=device, dtype=dtype) for head in heads]
    weight = torch.randn(len(heads), dim, device=device, dtype=dtype) if affine else None
    actual = F.group_rms_norm_infer(groups, weight, eps=1e-5, implementation=implementation)
    baseline = F.group_rms_norm_infer(
        [g.cpu() for g in groups], None if weight is None else weight.cpu(), eps=1e-5, implementation="torch"
    )
    g_dt = torch.float64 if dtype == torch.float32 else torch.float32
    golden = F.group_rms_norm_infer(
        [g.cpu().to(g_dt) for g in groups],
        None if weight is None else weight.cpu().to(g_dt),
        eps=1e-5,
        implementation="torch",
    )
    assert_dual_close(actual, baseline, golden, dtype, allow_fp32_golden=(g_dt == torch.float32))
    for output in actual:
        if packed and not shape_budget:
            assert output.is_contiguous()


@pytest.mark.api("functions.group_rms_norm_infer")
@pytest.mark.parametrize("shapes", GROUP_LEADING_SHAPES, ids=["2d", "different_tokens"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.accuracy
def test_group_layout(accuracy_backend, shapes, dtype):
    implementation, target, device = accuracy_backend
    selected = implementation or resolve_implementation("group_rms_norm_infer", Target.parse(target))
    if selected != "torch" and not target.startswith("npu."):
        pytest.skip("NPU grouped normalization layout regression")
    groups = [torch.randn(shape, device=device, dtype=dtype) for shape in shapes]
    weight = torch.randn(len(groups), shapes[0][-1], device=device, dtype=dtype)
    if selected == "triton":
        with pytest.raises(NotImplementedError, match="Triton group RMSNorm requires"):
            F.group_rms_norm_infer(groups, weight, implementation=implementation)
        return
    actual = F.group_rms_norm_infer(groups, weight, implementation=implementation)
    baseline = F.group_rms_norm_infer([g.cpu() for g in groups], weight.cpu(), implementation="torch")
    golden = F.group_rms_norm_infer([g.cpu().float() for g in groups], weight.cpu().float(), implementation="torch")
    assert_dual_close(actual, baseline, golden, dtype, allow_fp32_golden=True)


@pytest.mark.parametrize(
    "op",
    [
        pytest.param(op, marks=pytest.mark.api("functions." + op))
        for op in ("residual_add_layer_norm_infer", "residual_add_rms_norm_infer")
    ],
)
@pytest.mark.parametrize("norm_pos", ["pre", "post"])
@pytest.mark.parametrize(
    "shape,dtype,strided",
    [((2, 13, 128), dtype, True) for dtype in (torch.float32, torch.bfloat16)]
    + [(shape, dtype, False) for shape in RESIDUAL_SHAPES for dtype in (torch.float16, torch.bfloat16)],
)
@pytest.mark.accuracy
def test_residual_add_normalization_infer_accuracy(accuracy_backend, op, norm_pos, shape, dtype, strided):
    implementation, _, device = accuracy_backend
    if not strided:
        torch.manual_seed(43)
    x = torch.randn(shape, dtype=dtype, device=device)
    if strided:
        x = x.transpose(0, 1)
    residual = torch.randn_like(x)
    weight = torch.randn(shape[-1], dtype=dtype, device=device)
    inputs = (x, residual, weight)
    if op == "residual_add_layer_norm_infer":
        inputs += (torch.randn_like(weight),)
    originals = (x.clone(), residual.clone()) if strided else None
    fn = getattr(F, op)
    check_dual_reference(
        partial(fn, norm_pos=norm_pos, eps=1e-5), inputs, implementation=implementation, backward=False
    )
    actual = fn(*inputs, norm_pos=norm_pos, eps=1e-5, implementation=implementation)
    if strided:
        for output in actual:
            assert output.is_contiguous()
        for tensor, original in zip((x, residual), originals):
            assert_close(tensor, original, rtol=0, atol=0)
    if strided and norm_pos == "post":
        assert actual[0] is actual[1]


@pytest.mark.api("functions.residual_add_layer_norm_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize("norm_pos", ["pre", "post"])
@pytest.mark.parametrize("shape", [(1, 256), (128, 128), (256, 2048), (3, 2050)])
def test_residual_add_layer_norm_infer_fp32_low_variance(accuracy_backend, norm_pos, shape):
    implementation, _, device = accuracy_backend

    rows, cols = shape
    dtype = torch.float32
    eps = 1e-5
    delta = 2.0**-6
    offsets = torch.tensor([-delta, delta], dtype=dtype, device=device).repeat(cols // 2)
    x = (32.0 + offsets).repeat(rows, 1)
    residual = torch.full_like(x, 32.0)
    weight = x.new_ones(cols)
    bias = x.new_zeros(cols)

    # The residual sum alternates between 64 - delta and 64 + delta.
    check_dual_reference(
        partial(F.residual_add_layer_norm_infer, eps=eps, norm_pos=norm_pos),
        (x, residual, weight, bias),
        implementation=implementation,
        backward=False,
    )


@pytest.mark.api("functions.residual_add_layer_norm_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize("norm_pos", ["pre", "post"])
@pytest.mark.parametrize("shape,sign", [((2, 256), 1), ((3, 513), -1), ((3, 2051), 1), ((5, 4099), -1)])
def test_residual_add_layer_norm_infer_bf16_rounding(accuracy_backend, norm_pos, shape, sign):
    implementation, _, device = accuracy_backend

    rows, cols = shape
    dtype = torch.bfloat16
    eps = 1e-5
    x_row = 1.0 + (torch.arange(cols) % 2) * 2.0**-7
    x = (sign * x_row).to(device=device, dtype=dtype).repeat(rows, 1)
    # This residual shifts the unrounded mean by a quarter ULP, but the BF16 sum rounds back to x.
    residual = torch.full_like(x, sign * 2.0**-9)
    weight = x.new_ones(cols)
    bias = x.new_zeros(cols)

    actual, second = F.residual_add_layer_norm_infer(
        x, residual, weight, bias, eps=eps, norm_pos=norm_pos, implementation=implementation
    )
    expected, _ = F.residual_add_layer_norm_infer(
        x, residual, weight, bias, eps=eps, norm_pos=norm_pos, implementation="torch"
    )
    assert_close(actual, expected, dtype)
    assert_close(second, x if norm_pos == "pre" else actual, rtol=0, atol=0)


@pytest.mark.api("functions.rms_norm")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape,weight_dtype", RMS_NORM_CASES)
@pytest.mark.bitwise
def test_rms_norm_bitwise(accuracy_backend, dtype, shape, weight_dtype):
    implementation, _, device = accuracy_backend
    inputs = (
        torch.randn(shape, device=device, dtype=dtype, requires_grad=True),
        torch.randn(shape[-1], device=device, dtype=weight_dtype or dtype, requires_grad=True),
    )
    assert_repeatable(partial(F.rms_norm, implementation=implementation), inputs)


@pytest.mark.api("functions.rms_norm")
def test_rms_norm_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith(("npu.a2", "npu.a5")):
        pytest.skip("NPU Triton fake metadata")
    preload("rms_norm", implementation="triton", target=target)
    ops = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    x = torch.randn(17, 7, device=device, dtype=torch.bfloat16).T
    weight = torch.randn(34, device=device)[::2]
    torch.library.opcheck(ops.rms_norm_fwd.default, (x, weight, 1e-6), test_utils=("test_faketensor",))
    x, weight = x.contiguous(), weight.contiguous()
    rstd = torch.ones(x.shape[0], device=device)
    if target.startswith("npu.a5"):
        torch.library.opcheck(
            ops.rms_norm_bwd_op.default,
            (torch.randn_like(x), x, weight, rstd, 2),
            test_utils=("test_faketensor",),
        )
    else:
        # The A2 backward wrapper normalizes inputs before invoking its two leaves.
        torch.library.opcheck(
            ops.rms_norm_bwd_partial.default,
            (torch.randn_like(x), x, weight, rstd, 2),
            test_utils=("test_faketensor",),
        )
        torch.library.opcheck(
            ops.rms_norm_dw_reduce.default,
            (torch.randn(2, x.shape[1], device=device), weight.dtype),
            test_utils=("test_faketensor",),
        )


@pytest.mark.reference
@pytest.mark.api("functions.rms_norm")
@pytest.mark.parametrize("shape", [(1, 4), (4, 1), ()])
def test_rms_norm_rejects_invalid_weight_shape(shape):
    x = torch.randn(2, 4, requires_grad=True)
    weight = torch.ones(shape, requires_grad=True)
    with pytest.raises(ValueError, match="one-dimensional"):
        functions.rms_norm(x, weight, implementation="torch")


@pytest.mark.api("functions.rms_norm")
@pytest.mark.parametrize("op", ["rms_norm"])
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_compiled_layout(accuracy_backend, op, backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton", "torch") or not target.startswith("npu."):
        pytest.skip("Torch/NPU Triton contiguous-output contract")
    implementation = implementation or "triton"
    scaled = op == "swiglu_scaled"
    op = "swiglu" if scaled else op
    preload(op, implementation=implementation)
    x = torch.randn(17, 7, device=device, dtype=torch.bfloat16).T.requires_grad_()
    inputs = (x,)
    kwargs = {}
    if op == "rms_norm":
        # A strided vector also exercises backward weight metadata.
        weight = torch.randn(34, device=device)[::2].requires_grad_()
        inputs = (x, weight)

    def run(*args):
        output = getattr(F, op)(*args, **kwargs, implementation=implementation)
        outputs = output if isinstance(output, tuple) else (output,)
        return outputs, tuple((y.stride(), y.is_contiguous()) for y in outputs)

    try:
        eager, metadata = run(*inputs)
        actual, captured_metadata = compile_fullgraph(run, backend=backend)(*inputs)
        assert captured_metadata == metadata
        assert all(y.is_contiguous() for y in actual)
        assert captured_metadata == tuple((y.stride(), y.is_contiguous()) for y in actual)
        reference = getattr(F, op)(*inputs, **kwargs, implementation="torch")
        reference = reference if isinstance(reference, tuple) else (reference,)
        for y, expected in zip(actual, reference):
            torch.testing.assert_close(y, expected, rtol=2e-2, atol=2e-2)
        upstream = tuple(torch.randn_like(y) for y in eager)
        grads = torch.autograd.grad(actual, inputs, upstream)
        expected_grads = torch.autograd.grad(reference, inputs, upstream)
        for grad, expected in zip(grads, expected_grads):
            torch.testing.assert_close(grad, expected, rtol=2e-2, atol=2e-2)
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.layer_norm_infer", "functions.residual_add_layer_norm_infer")
@pytest.mark.parametrize("shape", [(16, 1024), (16, 7338)], ids=["single_tile", "multi_tile"])
@pytest.mark.parametrize(
    "dtype,mean_val,std_val",
    [
        (torch.float32, 256.0, 0.1),
        (torch.float16, 256.0, 0.5),
        (torch.bfloat16, 128.0, 2.0),
    ],
)
@pytest.mark.accuracy
def test_layer_norm_large_mean_low_variance(accuracy_backend, shape, dtype, mean_val, std_val):
    implementation, _, device = accuracy_backend
    torch.manual_seed(2026)
    x = (torch.randn(shape, device=device, dtype=torch.float32) * std_val + mean_val).to(dtype)
    weight = torch.randn(shape[-1], device=device, dtype=dtype)
    bias = torch.randn(shape[-1], device=device, dtype=dtype)
    check_dual_reference(
        partial(F.layer_norm_infer, eps=1e-5), (x, weight, bias), implementation=implementation, backward=False
    )

    x_half = (torch.randn(shape, device=device, dtype=torch.float32) * (std_val * 0.7) + mean_val * 0.5).to(dtype)
    r_half = (torch.randn(shape, device=device, dtype=torch.float32) * (std_val * 0.7) + mean_val * 0.5).to(dtype)
    for norm_pos in ("pre", "post"):
        check_dual_reference(
            partial(F.residual_add_layer_norm_infer, norm_pos=norm_pos, eps=1e-5),
            (x_half, r_half, weight, bias),
            implementation=implementation,
            backward=False,
        )


@pytest.mark.parametrize(
    "op",
    [
        pytest.param(op, marks=pytest.mark.api("functions." + op))
        for op in ("residual_add_layer_norm_infer", "residual_add_rms_norm_infer")
    ],
)
@pytest.mark.parametrize("norm_pos", ["pre", "post"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.accuracy
def test_residual_add_normalization_magnitude_disparity(accuracy_backend, op, norm_pos, dtype):
    implementation, _, device = accuracy_backend
    torch.manual_seed(2027)
    shape = (16, 1024)
    x = (torch.randn(shape, device=device, dtype=torch.float32) * 2.0 + 16.0).to(dtype)
    residual = (torch.randn(shape, device=device, dtype=torch.float32) * 0.08 + 0.15).to(dtype)
    weight = torch.randn(shape[-1], device=device, dtype=dtype)
    inputs = (x, residual, weight)
    if op == "residual_add_layer_norm_infer":
        inputs += (torch.randn(shape[-1], device=device, dtype=dtype),)
    check_dual_reference(
        partial(getattr(F, op), norm_pos=norm_pos, eps=1e-5),
        inputs,
        implementation=implementation,
        backward=False,
    )


@pytest.mark.api("functions.rms_norm")
@pytest.mark.accuracy
@pytest.mark.parametrize("shape", [(128, 256), (32, 4, 256), (513, 128), (64, 3072)])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("weight_bf16", [False, True])
def test_rms_norm_weight_bf16_contract(accuracy_backend, operator_test, shape, x_dtype, weight_bf16):
    """Verify weight_bf16 contract: forward and dx round FP32 weight to BF16, while dw stays FP32."""
    implementation, target, device = accuracy_backend
    selected = operator_test["rms_norm"]
    if selected != "torch" and not (selected == "triton" and target.startswith("npu.a5")):
        pytest.skip("rms_norm weight_bf16 targets A5 Triton and Torch")
    torch.manual_seed(202612)
    x = torch.randn(shape, device=device, dtype=x_dtype, requires_grad=True)
    # Construct FP32 weight with sub-BF16 mantissa bits so weight_bf16=True is observably distinct
    weight = (torch.ones(shape[-1], device=device, dtype=torch.float32) + 2.0**-9 * 3.0).requires_grad_(True)
    check_dual_reference(
        partial(F.rms_norm, eps=1e-6, weight_bf16=weight_bf16),
        (x, weight),
        implementation=implementation,
    )
    if weight_bf16:
        y = F.rms_norm(x, weight, eps=1e-6, weight_bf16=True, implementation=implementation)
        dy = torch.randn_like(y)
        dx, dw = torch.autograd.grad(y, (x, weight), dy)
        assert dw.dtype == torch.float32
        # Compare explicitly against BF16-rounded weight for y/dx, unrounded FP32 accumulation for dw
        x_ref = x.detach().float()
        rstd = torch.rsqrt(x_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        w_eff = weight.detach().bfloat16().float()
        x_hat = x_ref * rstd
        dy_f = dy.float()
        dw_expected = (dy_f * x_hat).reshape(-1, shape[-1]).sum(dim=0)
        assert_close(dw, dw_expected, torch.float32, name="dw_fp32_acc")


@pytest.mark.api("functions.rms_norm_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize("shape", [(128, 256), (17, 4, 128), (64, 3072)])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
def test_rms_norm_infer_weight_bf16(accuracy_backend, operator_test, shape, x_dtype):
    implementation, target, device = accuracy_backend
    selected = operator_test["rms_norm_infer"]
    if selected != "torch" and not (selected == "triton" and target.startswith("npu.a5")):
        pytest.skip("rms_norm_infer weight_bf16 targets A5 Triton and Torch")
    torch.manual_seed(202613)
    x = torch.randn(shape, device=device, dtype=x_dtype)
    weight = torch.ones(shape[-1], device=device, dtype=torch.float32) + 2.0**-9 * 5.0
    check_dual_reference(
        partial(F.rms_norm_infer, eps=1e-6, weight_bf16=True),
        (x, weight),
        implementation=implementation,
        backward=False,
    )


@pytest.mark.api("functions.residual_add_rms_norm_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize("shape", [(128, 256), (1, 64, 2, 3072)])
def test_residual_add_rms_norm_infer_mixed_precision(accuracy_backend, operator_test, shape):
    implementation, target, device = accuracy_backend
    selected = operator_test["residual_add_rms_norm_infer"]
    if selected != "torch" and not (selected == "triton" and target.startswith("npu.a5")):
        pytest.skip("A5 Triton / Torch mixed-precision infer extension")
    torch.manual_seed(99)
    x = torch.randn(shape, device=device, dtype=torch.bfloat16)
    res = torch.randn(shape, device=device, dtype=torch.float32)
    w = torch.ones(shape[-1], device=device, dtype=torch.float32) + 2.0**-9 * 5.0

    y_act, s_act = F.residual_add_rms_norm_infer(
        x, res, w, eps=1e-6, weight_bf16=True, out_dtype=torch.bfloat16, implementation=implementation
    )
    y_base, s_base = F.residual_add_rms_norm_infer(
        x.cpu(), res.cpu(), w.cpu(), eps=1e-6, weight_bf16=True, out_dtype=torch.bfloat16, implementation="torch"
    )
    y_gold, s_gold = F.residual_add_rms_norm_infer(
        x.cpu().double(),
        res.cpu().double(),
        w.cpu().double(),
        eps=1e-6,
        weight_bf16=False,
        out_dtype=None,
        implementation="torch",
    )
    assert_dual_close(y_act, y_base, y_gold, torch.bfloat16, name="infer_y")
    assert_dual_close(s_act, s_base, s_gold, torch.float32, name="infer_s")


@pytest.mark.api("functions.rms_norm")
@pytest.mark.accuracy
def test_rms_norm_outer_strided_and_fma_nr(accuracy_backend, monkeypatch):
    implementation, _, device = accuracy_backend
    torch.manual_seed(40)
    # Non-contiguous outer-strided Q slice from fused QKV: (1, 129, 52, 256) -> (1, 129, 36, 256).
    qkv = torch.randn((1, 129, 52, 256), dtype=torch.bfloat16, device=device)
    q_ref = qkv[:, :, :36, :].detach().clone().requires_grad_(True)
    w_ref = torch.randn((256,), dtype=torch.bfloat16, device=device, requires_grad=True)

    q_leaf = qkv.detach().clone().requires_grad_(True)
    q_view = q_leaf[:, :, :36, :]
    assert not q_view.is_contiguous()
    w_impl = w_ref.detach().clone().requires_grad_(True)

    y_ref = F.rms_norm(q_ref, w_ref, 1e-6, implementation="torch")
    y_impl = F.rms_norm(q_view, w_impl, 1e-6, implementation=implementation)
    assert (y_ref.float() - y_impl.float()).abs().max().item() <= 2e-2

    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_impl.backward(dy)
    assert (q_ref.grad.float() - q_leaf.grad[:, :, :36, :].float()).abs().max().item() <= 5e-2
    assert (w_ref.grad.float() - w_impl.grad.float()).abs().max().item() <= 2e-1

    monkeypatch.setenv("MOJO_RMSNORM_FMA_NR", "1")
    y_nr = F.rms_norm(qkv[:, :, :36, :].detach(), w_ref.detach(), 1e-6, implementation=implementation)
    assert (y_ref.detach().float() - y_nr.float()).abs().max().item() <= 2e-2


@pytest.mark.api("functions.rms_norm")
@pytest.mark.parametrize(
    "parent_shape,start,end,dtype",
    [
        ((1, 64, 38, 256), 2, 38, torch.bfloat16),
        ((2, 32, 3, 2048), 1, 2, torch.bfloat16),
        ((1, 32, 2, 3072), 0, 1, torch.bfloat16),
        ((1, 16, 2, 4096), 1, 2, torch.float32),
    ],
)
@pytest.mark.accuracy
def test_rms_norm_outer_strided_grad_and_wide_d(accuracy_backend, parent_shape, start, end, dtype):
    implementation, _, device = accuracy_backend
    torch.manual_seed(42)
    packed_x = torch.randn(parent_shape, dtype=dtype, device=device)
    packed_dy = torch.randn(parent_shape, dtype=dtype, device=device)
    w_init = torch.randn(parent_shape[-1], dtype=torch.float32, device=device)

    x_ref = packed_x[:, :, start:end, :].contiguous().detach().requires_grad_(True)
    w_ref = w_init.detach().clone().requires_grad_(True)
    y_ref = F.rms_norm(x_ref, w_ref, 1e-6, implementation="torch")
    y_ref.backward(packed_dy[:, :, start:end, :].contiguous())

    # Keep both x and grad_output non-contiguous outer-strided views.
    x_dut = packed_x[:, :, start:end, :].detach().requires_grad_(True)
    w_dut = w_init.detach().clone().requires_grad_(True)
    assert not x_dut.is_contiguous()
    dy_strided = packed_dy[:, :, start:end, :]
    assert not dy_strided.is_contiguous()
    y_dut = F.rms_norm(x_dut, w_dut, 1e-6, implementation=implementation)
    y_dut.backward(dy_strided)

    atol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(y_dut, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_dut.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w_dut.grad, w_ref.grad, atol=5e-2 if dtype == torch.bfloat16 else 1e-3, rtol=rtol)
