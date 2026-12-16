# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Case matrix adapted for Ascend NPU by the mojo_opset contributors.
import math

import pytest
import torch

from mojo_opset import functions
from mojo_opset import preload
from tests._checks import assert_close
from tests._checks import assert_dual_close
from tests._checks import check_dual_reference
from tests._compile import compile_fullgraph

# Finalize-routing shapes from the AscendC V2 suite and routed-MoE models:
#   * Qwen3.8-Flash-Next / Qwen4Exp: hidden 2048, Top-10;
#   * Qwen3.5-MoE: hidden 2048, Top-8;
#   * DeepSeek-V3: hidden 7168, Top-8.
# Modes 0/1 use the column-major (K, R) route map; modes 2/3 use row-major
# (R, K). Modes 1/3 use the 3D drop-pad [E, C, H] layout and -1 dropped slots.
COMMON_CASES = [
    pytest.param(257, 10, 2048, torch.bfloat16, 2, True, id="qwen3.8-flash-next-row-major"),
    pytest.param(257, 10, 2048, torch.bfloat16, 0, True, id="qwen3.8-flash-next-column-major"),
    pytest.param(128, 8, 2048, torch.bfloat16, 2, True, id="qwen3.5-moe-row-major"),
    pytest.param(17, 8, 7168, torch.float32, 2, True, id="deepseek-v3-fp32"),
    pytest.param(33, 4, 5137, torch.float16, 0, True, id="odd-tail-column-major"),
    pytest.param(7, 8, 2048, torch.bfloat16, 2, False, id="unweighted-topk8"),
    pytest.param(7, 8, 2048, torch.bfloat16, 0, False, id="unweighted-topk8-column-major"),
    pytest.param(9, 4, 5137, torch.bfloat16, 1, True, id="drop-pad-column-major"),
    pytest.param(17, 8, 2048, torch.bfloat16, 3, True, id="drop-pad-row-major"),
    pytest.param(3, 512, 128, torch.bfloat16, 2, True, id="ascendc-topk-limit-512"),
    pytest.param(0, 8, 2048, torch.bfloat16, 2, True, id="empty-rows"),
]

# vLLM-ascend call-site scenarios beyond the generic V2 contract:
#   * All2AllV `_combine_preprocess` unpermutes with no `probs`, i.e. k=1 and
#     scales=None (token_dispatcher.py);
#   * Mixtral-8x7B and GLM-5.3-Flash use Top-2/Top-8 with hidden 4096;
#   * Kimi-K3 MegaMoe uses Top-16 with routed hidden 3584;
#   * AllGather with EP `expert_map` feeds a route map containing -1 and
#     zeroes the corresponding topk weight.
# `scales_dtype=None` means call without scales; `drop_every` marks every
# N-th row-major route as -1 and zeroes its weight.
VLLM_SCENARIOS = [
    pytest.param(4096, 1, 2048, torch.bfloat16, None, 0, id="all2all-pure-unpermute-k1"),
    pytest.param(257, 1, 2048, torch.bfloat16, torch.float32, 0, id="allgather-topk1-weighted"),
    pytest.param(257, 2, 4096, torch.bfloat16, torch.bfloat16, 0, id="mixtral-8x7b-top2-bf16-scales"),
    pytest.param(129, 8, 4096, torch.bfloat16, torch.bfloat16, 0, id="glm5.3-flash-top8-bf16-scales"),
    pytest.param(65, 16, 3584, torch.bfloat16, torch.float32, 0, id="kimi-k3-mega-moe-top16"),
    pytest.param(257, 8, 7168, torch.bfloat16, torch.float32, 7, id="allgather-expert-mask-drop"),
]


def _route_map(num_rows, topk, num_expanded_rows, mode, device, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed + num_rows * 17 + topk)
    count = num_rows * topk
    if count == 0:
        return torch.empty(0, dtype=torch.int32, device=device)
    route = torch.randperm(num_expanded_rows, generator=generator)[:count].to(torch.int32).to(device)
    if mode in (1, 3):
        route[::7] = -1
    if mode in (0, 1):
        return route.view(topk, num_rows).t().contiguous().view(-1)
    return route


def _make_inputs(num_rows, topk, hidden_size, dtype, mode, with_scales, device):
    if mode in (1, 3):
        num_experts = 8
        capacity = max(1, math.ceil(num_rows * topk / num_experts))
        expanded = torch.randn(num_experts, capacity, hidden_size, dtype=dtype, device=device)
        num_expanded_rows = num_experts * capacity
    else:
        num_expanded_rows = num_rows * topk
        expanded = torch.randn(num_expanded_rows, hidden_size, dtype=dtype, device=device)
    route = _route_map(num_rows, topk, num_expanded_rows, mode, device)
    scales = torch.rand(num_rows, topk, dtype=torch.float32, device=device) if with_scales else None
    return expanded, route, scales


def _make_vllm_inputs(
    num_rows, topk, hidden_size, dtype, scales_dtype, drop_every, device
):
    num_expanded_rows = num_rows * topk
    expanded = torch.randn(num_expanded_rows, hidden_size, dtype=dtype, device=device)
    generator = torch.Generator(device="cpu").manual_seed(20261130 + num_rows + topk)
    route = torch.randperm(num_expanded_rows, generator=generator)[:num_rows * topk]
    route = route.to(torch.int32).to(device)
    if drop_every:
        route[::drop_every] = -1
    scales = (
        torch.rand(num_rows, topk, dtype=scales_dtype, device=device)
        if scales_dtype is not None
        else None
    )
    if scales is not None and drop_every:
        scales[route.view(num_rows, topk) < 0] = 0
    return expanded, route, scales


def _call(expanded, route, **kwargs):
    implementation = kwargs.pop("implementation")
    return functions.moe_finalize_routing(expanded, route, implementation=implementation, **kwargs)


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_rows,topk,hidden_size,dtype,mode,with_scales", COMMON_CASES)
def test_moe_finalize_routing_matches_torch(
    accuracy_backend, num_rows, topk, hidden_size, dtype, mode, with_scales
):
    """Route layouts, drop-pad skip, scales and unweighted Top-K stay inside
    the Tier 1 dual-reference budget.

    ``y`` (accelerator) is bounded against the CPU same-precision reference
    ``b`` and the CPU +1-tier golden ``g`` (FP32 for BF16/FP16 payloads, FP64
    for the FP32 case through the reference-only FP64 path) via the
    peak/RMSE/bias ratios.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    expanded, route, scales = _make_inputs(
        num_rows, topk, hidden_size, dtype, mode, with_scales, device
    )
    check_dual_reference(
        functions.moe_finalize_routing,
        (expanded, route),
        implementation=implementation,
        backward=False,
        scales=scales,
        drop_pad_mode=mode,
        k=topk,
    )
    # Re-run the deterministic forward for the output contract assertions.
    actual = _call(
        expanded, route, scales=scales, drop_pad_mode=mode, k=topk, implementation=implementation
    )
    assert actual.shape == (num_rows, hidden_size)
    assert actual.dtype == dtype and actual.is_contiguous()


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "num_rows,topk,hidden_size,dtype,scales_dtype,drop_every", VLLM_SCENARIOS
)
def test_moe_finalize_routing_vllm_scenarios(
    accuracy_backend,
    num_rows,
    topk,
    hidden_size,
    dtype,
    scales_dtype,
    drop_every,
):
    """vLLM-ascend All2All/AllGather, Mixtral, GLM and Kimi call-site shapes
    under the same Tier 1 dual-reference budget."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    expanded, route, scales = _make_vllm_inputs(
        num_rows,
        topk,
        hidden_size,
        dtype,
        scales_dtype,
        drop_every,
        device,
    )
    check_dual_reference(
        functions.moe_finalize_routing,
        (expanded, route),
        implementation=implementation,
        backward=False,
        scales=scales,
        drop_pad_mode=2,
        k=topk,
    )
    actual = _call(
        expanded, route, scales=scales, drop_pad_mode=2, k=topk, implementation=implementation
    )
    assert actual.shape == (num_rows, hidden_size)
    assert actual.dtype == dtype and actual.is_contiguous()


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.accuracy
@pytest.mark.parametrize("distribution", ["weight-value-magnitudes", "row-weight-spread", "shifted-scales"])
def test_moe_finalize_routing_input_distributions(accuracy_backend, distribution):
    """Standard section 4 weighted-sum distributions: route weights and
    expanded rows orders of magnitude apart, per-row weight spread, and
    non-zero means with distinct scales.

    The distributions are built in FP32 and the payloads quantized to BF16
    once, so they really carry the intended statistics; the golden re-upcasts
    the same quantized values, per the upgrade-before-reference rule.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(11)
    num_rows, topk, hidden_size = 33, 8, 2048
    expanded = torch.randn(num_rows * topk, hidden_size, device=device)
    scales = torch.rand(num_rows, topk, device=device)
    route = _route_map(num_rows, topk, num_rows * topk, 2, device)
    if distribution == "weight-value-magnitudes":
        # 1e2-scale payloads with 1e-2-scale weights, and the reverse on every
        # fourth route: both magnitude profiles feed the same weighted sum.
        flip = torch.arange(num_rows * topk, device=device) % 4 == 3
        expanded = torch.where(flip[:, None], expanded * 1e-2, expanded * 1e2)
        scales_flat = scales.view(-1)
        scales_flat[flip] *= 1e4
    elif distribution == "row-weight-spread":
        # Alternating token rows collapse with tiny or large route weights on
        # non-zero-mean payloads.
        small_rows = (torch.arange(num_rows, device=device) % 2 == 0).unsqueeze(-1)
        scales = torch.where(small_rows, scales * 1e-2, scales * 1e2)
        expanded = expanded * 0.5 + 3.0
    else:
        # Non-zero means with distinct scales on payloads and route weights.
        expanded = expanded * 0.5 + 3.0
        scales = scales * 1.5 + 0.25
    check_dual_reference(
        functions.moe_finalize_routing,
        (expanded.to(torch.bfloat16), route),
        implementation=implementation,
        backward=False,
        scales=scales,
        drop_pad_mode=2,
        k=topk,
    )


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.accuracy
def test_moe_finalize_routing_shared_expert_as_route(accuracy_backend):
    """DeepSeek-V4 mix_placement appends shared experts as Top-K+1 routes.

    ``routed_experts.py`` concatenates the shared expert id and sets its
    weight to 1.0, so the finalize-routing K is routed-TopK + n_shared.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    num_rows, routed_topk, hidden_size, shared = 65, 8, 7168, 1
    expanded, route, scales = _make_vllm_inputs(
        num_rows,
        routed_topk + shared,
        hidden_size,
        torch.bfloat16,
        torch.float32,
        0,
        device,
    )
    scales[:, -shared:] = 1.0
    check_dual_reference(
        functions.moe_finalize_routing,
        (expanded, route),
        implementation=implementation,
        backward=False,
        scales=scales,
        drop_pad_mode=2,
        k=routed_topk + shared,
    )


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.accuracy
def test_moe_finalize_routing_residual_and_bias(accuracy_backend):
    """x1/x2 residual terms and per-expert bias follow the V2 formula."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    num_rows, topk, hidden_size = 11, 8, 2048
    expanded, route, scales = _make_inputs(
        num_rows, topk, hidden_size, torch.bfloat16, 2, True, device
    )
    x1 = torch.randn(num_rows, hidden_size, dtype=torch.bfloat16, device=device)
    x2 = torch.randn(num_rows, hidden_size, dtype=torch.bfloat16, device=device)
    bias = torch.randn(16, hidden_size, dtype=torch.bfloat16, device=device)
    expert = torch.randint(0, 16, (num_rows, topk), dtype=torch.int32, device=device)
    expert[0, 0] = -1
    expert[0, 1] = bias.shape[0] + 5
    route[0] = expanded.shape[0] + 5
    check_dual_reference(
        functions.moe_finalize_routing,
        (expanded, route),
        implementation=implementation,
        backward=False,
        x1=x1,
        x2=x2,
        bias=bias,
        scales=scales,
        expert_idx=expert,
        drop_pad_mode=2,
        k=topk,
    )


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.accuracy
def test_moe_finalize_routing_special_experts(accuracy_backend):
    """Zero/copy/constant expert ranges select, replace or skip a route."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    num_rows, topk, hidden_size = 9, 8, 2048
    expanded, route, scales = _make_inputs(
        num_rows, topk, hidden_size, torch.bfloat16, 2, True, device
    )
    x = torch.randn(num_rows, hidden_size, dtype=torch.bfloat16, device=device)
    # alpha1/alpha2/v intentionally use different row and column strides so a
    # shared stride argument cannot silently read the wrong addresses.
    alpha1 = torch.randn(2, hidden_size * 2, dtype=torch.bfloat16, device=device)[:, ::2]
    alpha2 = torch.randn(4, hidden_size * 3, dtype=torch.bfloat16, device=device)[::2, ::3]
    v = torch.randn(4, hidden_size * 2, dtype=torch.bfloat16, device=device)[::2, ::2]
    expert = torch.randint(0, 12, (num_rows, topk), dtype=torch.int32, device=device)
    expert[0, 0] = 1  # zero range
    expert[0, 1] = 3  # copy range
    expert[0, 2] = 5  # constant range
    check_dual_reference(
        functions.moe_finalize_routing,
        (expanded, route),
        implementation=implementation,
        backward=False,
        scales=scales,
        expert_idx=expert,
        x=x,
        alpha1=alpha1,
        alpha2=alpha2,
        v=v,
        drop_pad_mode=2,
        k=topk,
        zero_expert_range=(0, 2),
        copy_expert_range=(2, 4),
        constant_expert_range=(4, 6),
    )


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.accuracy
def test_moe_finalize_routing_zero_and_copy_without_constant_tensors(accuracy_backend):
    """Zero/copy ranges do not require alpha1/alpha2/v (HAS_CONST=false)."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    num_rows, topk, hidden_size = 6, 8, 2048
    expanded, route, scales = _make_inputs(
        num_rows, topk, hidden_size, torch.bfloat16, 2, True, device
    )
    x = torch.randn(num_rows, hidden_size, dtype=torch.bfloat16, device=device)
    expert = torch.randint(0, 8, (num_rows, topk), dtype=torch.int32, device=device)
    check_dual_reference(
        functions.moe_finalize_routing,
        (expanded, route),
        implementation=implementation,
        backward=False,
        scales=scales,
        expert_idx=expert,
        x=x,
        drop_pad_mode=2,
        k=topk,
        zero_expert_range=(0, 2),
        copy_expert_range=(2, 4),
    )


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.accuracy
def test_moe_finalize_routing_strided_inputs(accuracy_backend):
    """Non-contiguous expanded_x/scales/residual inputs keep the same result.

    The sliced views go straight to the device kernels (check_dual_reference's
    input clones would densify them), while the CPU baseline ``b`` and FP32
    golden ``g`` run on value-equal dense copies.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    num_rows, topk, hidden_size = 7, 4, 5137
    expanded, route, scales = _make_inputs(
        num_rows, topk, hidden_size, torch.bfloat16, 2, True, device
    )
    wide = torch.randn(num_rows * topk, hidden_size * 2, dtype=torch.bfloat16, device=device)
    wide[:, ::2] = expanded
    expanded = wide[:, ::2]
    wide_scales = torch.randn(num_rows, topk * 2, dtype=torch.float32, device=device)
    wide_scales[:, ::2] = scales
    scales = wide_scales[:, ::2]
    x1 = torch.randn(num_rows, hidden_size * 2, dtype=torch.bfloat16, device=device)[:, ::2]
    options = dict(x1=x1, scales=scales, drop_pad_mode=2, k=topk)
    actual = _call(expanded, route, implementation=implementation, **options)

    cpu_options = {name: value.cpu() if isinstance(value, torch.Tensor) else value
                   for name, value in options.items()}
    baseline = _call(expanded.cpu(), route.cpu(), implementation="torch", **cpu_options)
    golden_options = {
        name: value.float() if isinstance(value, torch.Tensor) and value.is_floating_point() else value
        for name, value in cpu_options.items()
    }
    golden = _call(expanded.cpu().float(), route.cpu(), implementation="torch", **golden_options)
    assert actual.shape == (num_rows, hidden_size)
    assert actual.dtype == torch.bfloat16 and actual.is_contiguous()
    assert_dual_close(actual, baseline, golden, torch.bfloat16, name="output", allow_fp32_golden=True)


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.accuracy
def test_moe_finalize_routing_validates_arguments(accuracy_backend):
    """Reject layouts, options and optional tensors outside the V2 contract."""
    _, _, device = accuracy_backend
    expanded = torch.randn(8, 16, device=device)
    route = torch.arange(8, dtype=torch.int32, device=device)
    scales = torch.rand(4, 2, device=device)
    expert = torch.zeros(4, 2, dtype=torch.int32, device=device)
    x = torch.randn(4, 16, device=device)
    invalid_calls = [
        dict(expanded_x=expanded, expanded_row_idx=route, drop_pad_mode=4),
        dict(expanded_x=expanded, expanded_row_idx=route, scales=scales, k=3),
        dict(expanded_x=expanded, expanded_row_idx=route, scales=None, k=3),
        dict(expanded_x=expanded, expanded_row_idx=route, scales=None, k=0),
        dict(expanded_x=expanded, expanded_row_idx=route, x2=x),
        dict(expanded_x=expanded, expanded_row_idx=route, bias=torch.randn(2, 16, device=device)),
        dict(expanded_x=expanded, expanded_row_idx=route, scales=scales, expert_idx=expert[:, :1]),
        dict(
            expanded_x=expanded,
            expanded_row_idx=route,
            scales=scales,
            expert_idx=expert,
            zero_expert_range=(0, 3),
            copy_expert_range=(2, 4),
        ),
        dict(
            expanded_x=expanded,
            expanded_row_idx=route,
            scales=scales,
            expert_idx=expert,
            constant_expert_range=(0, 2),
        ),
        dict(
            expanded_x=torch.randn(4, 4, 16, device=device),
            expanded_row_idx=route,
            scales=scales,
            drop_pad_mode=2,
        ),
        dict(
            expanded_x=expanded,
            expanded_row_idx=route,
            scales=scales,
            drop_pad_mode=1,
        ),
    ]
    for call in invalid_calls:
        with pytest.raises((ValueError, TypeError)):
            functions.moe_finalize_routing(implementation="torch", **call)

    grad_input = expanded.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        functions.moe_finalize_routing(grad_input, route, implementation="torch")


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.accuracy
def test_moe_finalize_routing_custom_op_supports_compile(accuracy_backend):
    """The registered custom op keeps schema/fake metadata and graph capture."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu"):
        pytest.skip("NPU Triton custom-op compile contract")
    preload("moe_finalize_routing", implementation="triton")
    namespace = "mojo_npu_triton_a5" if target.startswith("npu.a5") else "mojo_npu_triton_a2"
    num_rows, topk, hidden_size = 4, 8, 2048
    expanded, route, scales = _make_inputs(
        num_rows, topk, hidden_size, torch.bfloat16, 2, True, device
    )
    x1 = torch.randn(num_rows, hidden_size, dtype=torch.bfloat16, device=device)
    bias = torch.randn(8, hidden_size, dtype=torch.bfloat16, device=device)
    expert = torch.randint(0, 8, (num_rows, topk), dtype=torch.int32, device=device)
    x = torch.randn(num_rows, hidden_size, dtype=torch.bfloat16, device=device)
    alpha = torch.randn(1, hidden_size, dtype=torch.bfloat16, device=device)
    v = torch.randn(1, hidden_size, dtype=torch.bfloat16, device=device)
    torch.library.opcheck(
        getattr(torch.ops, namespace).moe_finalize_routing_fwd.default,
        (expanded, route, x1, None, bias, scales, expert, x, alpha, alpha, v, 2, topk, -1, -1, -1, -1, 6, 7),
        test_utils=("test_schema", "test_faketensor"),
    )

    def run(expanded, route, scales, x1):
        return functions.moe_finalize_routing(
            expanded, route, x1=x1, scales=scales, drop_pad_mode=2, k=topk,
            implementation="triton",
        )

    try:
        eager = run(expanded, route, scales, x1).clone()
        compiled = compile_fullgraph(run)
        actual = compiled(expanded, route, scales, x1)
        assert_close(actual, eager, rtol=0, atol=0)
    finally:
        torch._dynamo.reset()
