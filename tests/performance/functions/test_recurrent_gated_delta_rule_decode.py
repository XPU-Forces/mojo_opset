"""Decode performance cases for recurrent gated delta rule decode.

The case set matches the week4 cold baselines, so the per-case kernel duration
stays directly comparable with that record.
"""

import pytest
import torch

from mojo_opset import functions as F
from tests.performance._workload import training

# label, dtype, batch, num_k_heads, num_v_heads, head_k_dim, head_v_dim, seed
CASES = [
    ("b4-mha-64x64-bf16", torch.bfloat16, 4, 16, 16, 64, 64, 101),
    ("b8-gqa4-64x64-bf16", torch.bfloat16, 8, 8, 32, 64, 64, 102),
    ("b16-mha-64x128-fp16", torch.float16, 16, 16, 16, 64, 128, 103),
    ("b16-gqa2-128x64-bf16", torch.bfloat16, 16, 16, 32, 128, 64, 104),
    ("b32-gqa4-64x64-bf16", torch.bfloat16, 32, 8, 32, 64, 64, 105),
    ("b32-gqa2-128x64-fp16", torch.float16, 32, 16, 32, 128, 64, 106),
    ("b64-gqa4-64x64-bf16", torch.bfloat16, 64, 16, 64, 64, 64, 107),
    ("b8-gqa2-64x96-bf16", torch.bfloat16, 8, 8, 16, 64, 96, 108),
    ("b16-gqa4-96x64-fp16", torch.float16, 16, 16, 64, 96, 64, 109),
    ("b64-gqa2-64x128-fp16", torch.float16, 64, 16, 32, 64, 128, 110),
]


def _make_inputs(dtype, batch, num_k_heads, num_v_heads, head_k_dim, head_v_dim, seed, device):
    gen = torch.Generator().manual_seed(seed)

    def randn(shape, scale=1.0):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * scale

    query = randn((batch, 1, num_k_heads, head_k_dim)).to(dtype).to(device)
    key = randn((batch, 1, num_k_heads, head_k_dim)).to(dtype).to(device)
    value = randn((batch, 1, num_v_heads, head_v_dim)).to(dtype).to(device)
    b = randn((batch, 1, num_v_heads)).to(dtype).to(device)
    a = randn((batch, 1, num_v_heads)).to(dtype).to(device)
    a_log = (randn((num_v_heads,), 0.5) - 1.0).to(device)
    dt_bias = randn((num_v_heads,), 0.25).to(device)
    initial_state = randn((batch, num_v_heads, head_k_dim, head_v_dim), 0.25).to(device)
    return query, key, value, b, a, a_log, dt_bias, initial_state


def _dtype_name(dtype):
    return str(dtype).split(".")[-1]


@pytest.mark.api("functions.recurrent_gated_delta_rule_decode")
@pytest.mark.parametrize(
    "label,dtype,batch,num_k_heads,num_v_heads,head_k_dim,head_v_dim,seed",
    CASES,
)
def test_recurrent_gated_delta_rule_decode(
    benchmark,
    perf_environment,
    label,
    dtype,
    batch,
    num_k_heads,
    num_v_heads,
    head_k_dim,
    head_v_dim,
    seed,
):
    _, device, _, implementation = perf_environment

    def factory():
        inputs = _make_inputs(
            dtype, batch, num_k_heads, num_v_heads, head_k_dim, head_v_dim, seed, device
        )
        call = lambda: F.recurrent_gated_delta_rule_decode(*inputs, implementation=implementation)
        return training(call, (), "forward")

    benchmark(
        factory=factory,
        op="recurrent_gated_delta_rule_decode",
        shape=[batch, num_v_heads, head_k_dim, head_v_dim],
        dtype=_dtype_name(dtype),
        phase="forward",
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        gqa_ratio=num_v_heads // num_k_heads,
        label=label,
    )
