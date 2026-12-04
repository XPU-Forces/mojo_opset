"""fused_inv_rope_fp8_quant performance cases (DeepSeek V4.1 attention output)."""

import pytest
import torch

from mojo_opset import functions

N_GROUPS = 16
HEADS_PER_GROUP = 8
HEADS = N_GROUPS * HEADS_PER_GROUP
NOPE_DIM, ROPE_DIM, QUANT_GROUP_SIZE = 448, 64, 128
MAX_POS = 4096
# (tokens, case): decode batches and prefill chunks at the DSv4.1 production geometry.
TOKENS = [
    (1, "decode_1x"),
    (33, "decode_33x"),
    (256, "decode_256x"),
    (2048, "prefill_2k"),
    (8192, "prefill_8k"),
]
# (tokens, n_groups, case): the no-quantize entry only. Sizes around the shared cases up to
# a 16k chunk, and the TP2 geometry that halves the groups per rank.
NOQUANT_CASES = [
    (64, N_GROUPS, "decode_64x"),
    (512, N_GROUPS, "prefill_512"),
    (4096, N_GROUPS, "prefill_4k"),
    (16384, N_GROUPS, "prefill_16k"),
    (256, 8, "tp2_decode_256x"),
]


def _cache(device):
    half = ROPE_DIM // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    freqs = torch.outer(torch.arange(MAX_POS, dtype=torch.float32, device=device), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


def _bench(benchmark, device, implementation, tokens, n_groups, case, quantize):
    heads = n_groups * HEADS_PER_GROUP
    torch.manual_seed(0)
    o = torch.randn(tokens, heads, NOPE_DIM + ROPE_DIM, dtype=torch.float32, device=device).to(torch.bfloat16)
    positions = torch.randint(0, MAX_POS, (tokens,), dtype=torch.int64, device=device)
    cache = _cache(device)

    def factory():
        return lambda: functions.fused_inv_rope_fp8_quant(
            o,
            positions,
            cache,
            n_groups,
            HEADS_PER_GROUP,
            NOPE_DIM,
            ROPE_DIM,
            QUANT_GROUP_SIZE,
            False,
            quantize,
            implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="fused_inv_rope_fp8_quant",
        case=case,
        tokens=tokens,
        heads=heads,
        quantize=quantize,
        dtype="bfloat16",
        phase="forward",
    )


@pytest.mark.api("functions.fused_inv_rope_fp8_quant")
@pytest.mark.parametrize("tokens,case", TOKENS, ids=[case for _, case in TOKENS])
@pytest.mark.parametrize("quantize", [True, False])
def test_fused_inv_rope_fp8_quant(benchmark, perf_environment, tokens, case, quantize):
    _, device, target, implementation = perf_environment
    if quantize and str(target).startswith("npu.a2"):
        pytest.skip("910B (A2) has no FP8")
    _bench(benchmark, device, implementation, tokens, N_GROUPS, case, quantize)


@pytest.mark.api("functions.fused_inv_rope_fp8_quant")
@pytest.mark.parametrize("tokens,n_groups,case", NOQUANT_CASES, ids=[case for _, _, case in NOQUANT_CASES])
def test_fused_inv_rope_fp8_quant_noquant(benchmark, perf_environment, tokens, n_groups, case):
    _, device, _, implementation = perf_environment
    _bench(benchmark, device, implementation, tokens, n_groups, case, False)
