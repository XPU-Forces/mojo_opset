"""Kimi-K3 MoE gate performance cases.

Kimi-K3 fixes the gate at ``hidden_size=7168``, ``num_experts=896``,
``top_k=16``, ``renormalize=True`` and ``routed_scaling_factor=1.0``.  The case
matrix varies the token count (decode through prefill) and the input dtype:
bf16/fp16 use the shared Cube GEMM, fp32 the vendor ``linear``.  The top-k
router stays Vector; the shared GEMM is ``aic_mte2`` bound from 128 token rows
up and ``aic_mac`` bound on the launch-floor decode shapes.
"""

import pytest
import torch

from mojo_opset import functions

KIMI_HIDDEN = 7168
KIMI_EXPERTS = 896
KIMI_TOPK = 16

KIMI_GATE_CASES = [
    pytest.param(1, torch.bfloat16, id="decode-1"),
    pytest.param(8, torch.bfloat16, id="decode-8"),
    pytest.param(128, torch.bfloat16, id="decode-128"),
    pytest.param(1024, torch.bfloat16, id="prefill-1024"),
    pytest.param(4096, torch.bfloat16, id="prefill-4096"),
    pytest.param(8192, torch.bfloat16, id="prefill-8192"),
    pytest.param(16384, torch.bfloat16, id="prefill-16384"),
    pytest.param(32768, torch.bfloat16, id="prefill-32768"),
    pytest.param(32768, torch.float16, id="prefill-32768-fp16"),
    pytest.param(8192, torch.float32, id="prefill-8192-fp32"),
    pytest.param(16384, torch.float32, id="prefill-16384-fp32"),
]


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("num_tokens,dtype", KIMI_GATE_CASES)
def test_fused_moe_gate(benchmark, perf_environment, num_tokens, dtype):
    _, device, _, implementation = perf_environment

    def factory():
        hidden = torch.randn(num_tokens, KIMI_HIDDEN, dtype=dtype, device=device)
        weight = torch.randn(KIMI_EXPERTS, KIMI_HIDDEN, dtype=dtype, device=device)
        bias = torch.randn(KIMI_EXPERTS, dtype=torch.float32, device=device)
        return lambda: functions.fused_moe_gate(
            hidden,
            weight,
            bias,
            KIMI_TOPK,
            renormalize=True,
            routed_scaling_factor=1.0,
            implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="fused_moe_gate",
        num_tokens=num_tokens,
        hidden_size=KIMI_HIDDEN,
        num_experts=KIMI_EXPERTS,
        top_k=KIMI_TOPK,
        dtype=str(dtype).split(".")[-1],
        phase="forward",
    )
