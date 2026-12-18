"""quantize_mxfp4_indexer performance cases (production shapes, cold L2 via the harness).

Shape derivation matches the production call sites: one 128-wide indexer query row per head,
``index_n_heads = 32``, so a batch of ``tokens`` contributes ``tokens * 32`` independent rows.
Decode cases use ``num_seqs * (1 + num_speculative_tokens)`` tokens with ``next_n = 6``; prefill
cases follow the ``max_num_batched_tokens`` ladder.
"""

import pytest
import torch

from mojo_opset import functions

HEADS = 32
WIDTH = 128

# id, tokens
CASES = [
    ("decode-8seq-n6", 48),
    ("decode-32seq-n6", 192),
    ("decode-64seq-n6", 384),
    ("decode-128seq-n6", 768),
    ("decode-253seq-n6", 1518),
    ("prefill-512", 512),
    ("prefill-1024", 1024),
    ("prefill-2048", 2048),
    ("prefill-4096", 4096),
    ("prefill-8192", 8192),
]


@pytest.mark.api("functions.quantize_mxfp4_indexer")
@pytest.mark.parametrize(("case_id", "tokens"), CASES, ids=[case[0] for case in CASES])
def test_quantize_mxfp4_indexer(benchmark, perf_environment, case_id, tokens):
    _, device, _, implementation = perf_environment

    def factory():
        query = torch.randn(tokens, HEADS, WIDTH, device=device, dtype=torch.bfloat16)
        return lambda: functions.quantize_mxfp4_indexer(query, implementation=implementation)

    benchmark(
        factory=factory,
        op="quantize_mxfp4_indexer",
        case=case_id,
        tokens=tokens,
        heads=HEADS,
        width=WIDTH,
        dtype="bfloat16",
        phase="forward",
    )
