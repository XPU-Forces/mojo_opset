import pytest
import torch

from mojo_opset import functions


@pytest.mark.api("functions.moe_gating_top_k_hash")
@pytest.mark.parametrize("tokens", [1, 16, 64, 128, 256, 512, 1024, 4096, 8192])
def test_moe_gating_top_k_hash(benchmark, perf_environment, tokens):
    _, device, _, implementation = perf_environment
    experts, k, vocab = 256, 6, 1024

    def factory():
        x = torch.randn(tokens, experts, device=device, dtype=torch.bfloat16)
        input_ids = torch.randint(0, vocab, (tokens,), device=device)
        tid2eid = torch.randint(0, experts, (vocab, k), device=device, dtype=torch.int32)
        return lambda: functions.moe_gating_top_k_hash(
            x, k, input_ids, tid2eid, routed_scaling_factor=1.5, norm_type=1, implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="moe_gating_top_k_hash",
        shape=[tokens, experts],
        dtype="bfloat16",
        phase="forward",
    )
