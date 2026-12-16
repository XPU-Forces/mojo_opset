# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Case matrix adapted for Ascend NPU by the mojo_opset contributors.
import math

import pytest
import torch

from mojo_opset import functions

# Routed-MoE serving shapes:
#   * Qwen3.8-Flash-Next / Qwen4Exp (hidden 2048, 512 experts, Top-10);
#   * Qwen3.5-MoE (hidden 2048, 256 experts, Top-8);
#   * DeepSeek-V3 (hidden 7168, 256 experts, Top-8).
# Row-major drop-less (mode 2) is the vLLM combine layout. Column-major
# (mode 0) and drop-pad 3D (mode 3) cover the other V2 contracts; the
# residual/bias cases cover the fused epilogue.
FINISH_CASES = [
    pytest.param(1, 10, 2048, 2, False, False, id="qwen3.8-flash-next-decode-b1"),
    pytest.param(64, 10, 2048, 2, False, False, id="qwen3.8-flash-next-decode-b64"),
    pytest.param(256, 10, 2048, 2, False, False, id="qwen3.8-flash-next-decode-b256"),
    pytest.param(2048, 10, 2048, 2, False, False, id="qwen3.8-flash-next-prefill-2048"),
    pytest.param(8192, 10, 2048, 2, False, False, id="qwen3.8-flash-next-prefill-8192"),
    pytest.param(8192, 8, 2048, 2, False, False, id="qwen3.5-moe-prefill-8192"),
    pytest.param(2048, 8, 7168, 2, False, False, id="deepseek-v3-prefill-2048"),
    pytest.param(8192, 10, 2048, 0, False, False, id="qwen3.8-column-major-prefill-8192"),
    pytest.param(2048, 10, 2048, 3, False, False, id="qwen3.8-drop-pad-3d-prefill-2048"),
    pytest.param(256, 10, 2048, 2, True, False, id="qwen3.8-residual-decode-b256"),
    pytest.param(2048, 10, 2048, 2, False, True, id="qwen3.8-bias-prefill-2048"),
]

# vLLM-ascend scenarios selected only when their cold-L2 kernel span is >10 us.
# The small decode B1/B64 cases above stay as launch-overhead regressions.
VLLM_FINISH_CASES = [
    pytest.param(
        8192, 1, 2048, None, 0, 0, id="all2all-pure-unpermute-k1-prefill-8192"
    ),
    pytest.param(
        2048, 16, 3584, torch.float32, 0, 0, id="kimi-k3-mega-moe-top16-prefill-2048"
    ),
    pytest.param(
        2048, 8, 4096, torch.bfloat16, 0, 0, id="glm5.3-flash-top8-prefill-2048"
    ),
    pytest.param(
        8192, 2, 4096, torch.float32, 0, 0, id="mixtral-8x7b-top2-prefill-8192"
    ),
    pytest.param(
        8192, 8, 2048, torch.float32, 7, 0, id="qwen3.8-expert-mask-top8-prefill-8192"
    ),
    pytest.param(
        2048, 9, 7168, torch.float32, 0, 1,
        id="deepseek-v4-mix-placement-top8plus1-prefill-2048",
    ),
]


def _route_map(num_rows, topk, num_expanded_rows, mode, device, drop_every=0):
    count = num_rows * topk
    if count == 0:
        return torch.empty(0, dtype=torch.int32, device=device)
    route = torch.randperm(num_expanded_rows, dtype=torch.int32, device=device)[:count]
    if mode in (1, 3):
        drop_every = drop_every or 7
    if drop_every:
        route[::drop_every] = -1
    if mode in (0, 1):
        return route.view(topk, num_rows).t().contiguous().view(-1)
    return route


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.parametrize("num_rows,topk,hidden_size,mode,residual,bias", FINISH_CASES)
def test_moe_finalize_routing(
    benchmark, perf_environment, num_rows, topk, hidden_size, mode, residual, bias
):
    _, device, _, implementation = perf_environment
    if mode in (1, 3):
        num_experts = 512
        capacity = max(1, math.ceil(num_rows * topk / num_experts))
        expanded = torch.randn(num_experts, capacity, hidden_size, dtype=torch.bfloat16, device=device)
        num_expanded_rows = num_experts * capacity
    else:
        num_expanded_rows = num_rows * topk
        expanded = torch.randn(num_expanded_rows, hidden_size, dtype=torch.bfloat16, device=device)
    route = _route_map(num_rows, topk, num_expanded_rows, mode, device)
    scales = torch.rand(num_rows, topk, dtype=torch.float32, device=device)
    x1 = torch.randn(num_rows, hidden_size, dtype=torch.bfloat16, device=device) if residual else None
    x2 = torch.randn(num_rows, hidden_size, dtype=torch.bfloat16, device=device) if residual else None
    bias_t = torch.randn(512, hidden_size, dtype=torch.bfloat16, device=device) if bias else None
    expert = (
        torch.randint(0, 512, (num_rows, topk), dtype=torch.int32, device=device)
        if bias
        else None
    )

    def factory():
        return lambda: functions.moe_finalize_routing(
            expanded,
            route,
            x1=x1,
            x2=x2,
            bias=bias_t,
            scales=scales,
            expert_idx=expert,
            drop_pad_mode=mode,
            k=topk,
            implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="moe_finalize_routing",
        num_rows=num_rows,
        topk=topk,
        hidden_size=hidden_size,
        num_expanded_rows=num_expanded_rows,
        drop_pad_mode=mode,
        residual=residual,
        bias=bias,
        dtype="bfloat16",
        phase="forward",
    )


@pytest.mark.api("functions.moe_finalize_routing")
@pytest.mark.parametrize(
    "num_rows,topk,hidden_size,scales_dtype,drop_every,shared_routes",
    VLLM_FINISH_CASES,
)
def test_moe_finalize_routing_vllm_scenarios(
    benchmark,
    perf_environment,
    num_rows,
    topk,
    hidden_size,
    scales_dtype,
    drop_every,
    shared_routes,
):
    """vLLM-ascend All2All/AllGather, Mixtral, GLM and Kimi call-site shapes."""
    _, device, _, implementation = perf_environment
    num_expanded_rows = num_rows * topk
    expanded = torch.randn(
        num_expanded_rows, hidden_size, dtype=torch.bfloat16, device=device
    )
    route = _route_map(
        num_rows,
        topk,
        num_expanded_rows,
        2,
        device,
        drop_every=drop_every,
    )
    scales = (
        torch.rand(num_rows, topk, dtype=scales_dtype, device=device)
        if scales_dtype is not None
        else None
    )
    if scales is not None and drop_every:
        scales[route.view(num_rows, topk) < 0] = 0
    if scales is not None and shared_routes:
        scales[:, -shared_routes:] = 1.0

    def factory():
        return lambda: functions.moe_finalize_routing(
            expanded,
            route,
            scales=scales,
            drop_pad_mode=2,
            k=topk,
            implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="moe_finalize_routing",
        num_rows=num_rows,
        topk=topk,
        hidden_size=hidden_size,
        num_expanded_rows=num_expanded_rows,
        drop_pad_mode=2,
        residual=False,
        bias=False,
        scales_dtype=str(scales_dtype) if scales_dtype is not None else "none",
        drop_every=drop_every,
        shared_routes=shared_routes,
        dtype="bfloat16",
        phase="forward",
    )
