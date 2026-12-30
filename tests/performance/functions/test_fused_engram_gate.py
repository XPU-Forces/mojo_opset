# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Case matrix adapted for Ascend NPU by the mojo_opset contributors.
import pytest
import torch

from mojo_opset import functions

# Kernel-only forward workload: the Engram gate runs once per V4.1 Engram
# layer after the wkv projection, on BF16 mHC streams. Rotated cases pay
# the block32 inverse-rotation MatMul inside the operator, exactly as
# vLLM's fused_engram_gate_a3 does.
ENGATE_PERF_CASES = [
    # Original vLLM-ascend engram gate shapes (test_engram_gate.py): the
    # DeepSeek V4.1 profile batch plus tile-tail coverage. Cases whose
    # cold-L2 kernel span stays <= 10 us (decode-1x96 4.2 us, decode-7x96
    # 4.7 us, mult8-7x5137 6.7 us, measured on 950PR) are excluded: that
    # regime measures launch/host overhead, not kernel performance.
    pytest.param(132, 4, 5120, True, False, id="orig-profile-132x5120-rotated"),
    pytest.param(432, 4, 5120, True, True, id="orig-strided-432x5120-rotated"),
    # Hidden-size variants exercised by the vLLM suite.
    pytest.param(128, 4, 4096, False, False, id="hidden-4096-decode-128"),
    pytest.param(2048, 4, 7168, False, False, id="hidden-7168-prefill-2048"),
]

# DeepSeek V4.1 serving scenarios (hc_mult=4, hidden=5120): single and
# batched decode, the vLLM profile batch, DSpark verification (256
# sequences x 5 speculative tokens) and chunked prefill around and beyond
# the 8192-token eval context length, in rotated (A3-style QuaRot
# checkpoint) and native (A5 checkpoint) bases. decode-1 rotated is the
# smallest retained case (cold-L2 span 10.5 us, just above the 10 us floor).
DSV41_PERF_CASES = [
    pytest.param(1, 4, 5120, True, False, id="v41-decode-1-rotated"),
    pytest.param(64, 4, 5120, True, False, id="v41-decode-64-rotated"),
    pytest.param(132, 4, 5120, True, False, id="v41-profile-decode-132-rotated"),
    pytest.param(256, 4, 5120, False, False, id="v41-decode-256-native"),
    pytest.param(1280, 4, 5120, False, False, id="v41-dspark-verify-1280-native"),
    pytest.param(2048, 4, 5120, True, False, id="v41-chunked-prefill-2048-rotated"),
    pytest.param(8192, 4, 5120, False, False, id="v41-chunked-prefill-8192-native"),
    pytest.param(16384, 4, 5120, False, False, id="v41-chunked-prefill-16384-native"),
]


def _perf_inputs(tokens, hc_mult, hidden_size, rotated, strided, device):
    step = 2 if strided else 1
    hidden = torch.randn(tokens * step, hc_mult, hidden_size, dtype=torch.bfloat16, device=device)[::step]
    kv = torch.randn(tokens * step, (hc_mult + 1) * hidden_size, dtype=torch.bfloat16, device=device)[::step]
    q = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device=device)
    k = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device=device)
    mask = torch.arange(tokens, device=device) % 3 != 1
    rotation = torch.linalg.qr(torch.randn(32, 32)).Q.to(device=device) if rotated else None
    return hidden, kv, q, k, mask, rotation


@pytest.mark.api("functions.fused_engram_gate")
@pytest.mark.parametrize("tokens,hc_mult,hidden_size,rotated,strided", ENGATE_PERF_CASES)
def test_fused_engram_gate(benchmark, perf_environment, tokens, hc_mult, hidden_size, rotated, strided):
    _, device, _, implementation = perf_environment

    def factory():
        hidden, kv, q, k, mask, rotation = _perf_inputs(tokens, hc_mult, hidden_size, rotated, strided, device)
        return lambda: functions.fused_engram_gate(
            hidden, kv, q, k, mask, 1e-6, rotation=rotation, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="fused_engram_gate",
        tokens=tokens,
        hc_mult=hc_mult,
        hidden_size=hidden_size,
        rotated=rotated,
        strided=strided,
        dtype="bfloat16",
        phase="forward",
    )


@pytest.mark.api("functions.fused_engram_gate")
@pytest.mark.parametrize("tokens,hc_mult,hidden_size,rotated,strided", DSV41_PERF_CASES)
def test_fused_engram_gate_deepseek_v41_scenarios(
    benchmark, perf_environment, tokens, hc_mult, hidden_size, rotated, strided
):
    _, device, _, implementation = perf_environment

    def factory():
        hidden, kv, q, k, mask, rotation = _perf_inputs(tokens, hc_mult, hidden_size, rotated, strided, device)
        return lambda: functions.fused_engram_gate(
            hidden, kv, q, k, mask, 1e-6, rotation=rotation, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="fused_engram_gate",
        tokens=tokens,
        hc_mult=hc_mult,
        hidden_size=hidden_size,
        rotated=rotated,
        strided=strided,
        dtype="bfloat16",
        phase="forward",
    )
