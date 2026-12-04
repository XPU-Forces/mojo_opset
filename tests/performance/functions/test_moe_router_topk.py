"""moe_router_topk performance cases (production shapes, cold L2 via the harness)."""

import pytest
import torch

from mojo_opset import functions as F

# (num_tokens, num_experts, top_k): Qwen3.5-397B routing (512 experts, top-10)
# across the decode and prefill token counts, a wide top-k variant, and the
# 1024-expert table.
CASES = [
    (1, 512, 10),
    (32, 512, 10),
    (64, 512, 10),
    (256, 512, 10),
    (1024, 512, 10),
    (2048, 512, 10),
    (4096, 512, 10),
    (8192, 512, 10),
    (8192, 512, 64),
    (8192, 1024, 10),
]


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.parametrize(
    "num_tokens,num_experts,top_k",
    CASES,
    ids=["decode_1", "decode_32", "decode_64", "decode_256", "chunk_1024", "chunk_2048",
         "chunk_4096", "prefill_8192", "prefill_8192_k64", "prefill_8192_e1024"],
)
def test_moe_router_topk(benchmark, perf_environment, num_tokens, num_experts, top_k):
    _, device, _, implementation = perf_environment

    def factory():
        logits = torch.randn(num_tokens, num_experts, dtype=torch.bfloat16, device=device)
        return lambda: F.moe_router_topk(logits, top_k, implementation=implementation)

    benchmark(
        factory=factory,
        op="moe_router_topk",
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        dtype="bfloat16",
        phase="forward",
    )
