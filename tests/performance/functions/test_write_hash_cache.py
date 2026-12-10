"""Performance cases for the Engram hash-cache write operator.

The kernel runs once per forward over the flattened token stream, so the case
ladder spans long-context prefill chunks from 48K to the 1M advertised context.
Each call moves ~20 B/token (three scalar loads, a token_map gather, one 4 B
store). The unified harness flushes L2 before every timed call (cold) and
reports profiler/event/e2e timers per its session options.
"""

import pytest
import torch

from mojo_opset import functions

# Compressed vocabulary of the V4.1 tokenizer (token_map is int32 per entry).
VOCAB = 131072
# Graph padding / skipped rows, as in the indexer perf cases.
SKIP_STRIDE = 13

CASES = [
    ("prefill-48k", 49152),
    ("prefill-64k", 65536),
    ("prefill-96k", 98304),
    ("prefill-128k", 131072),
    ("prefill-192k", 196608),
    ("prefill-256k", 262144),
    ("prefill-384k", 393216),
    ("prefill-512k", 524288),
    ("prefill-768k", 786432),
    ("prefill-1m", 1048576),
]


def _build(num_tokens, device):
    """Randomised worst case: random token ids, random page-scattered slots."""
    torch.manual_seed(1234)
    input_ids = torch.randint(0, VOCAB, (num_tokens,), dtype=torch.int64, device=device)
    token_map = torch.randint(0, VOCAB, (VOCAB,), dtype=torch.int32, device=device)
    dead_mask = torch.rand(num_tokens, device=device) < 0.1
    cache_size = (8 * num_tokens + 63) // 64 * 64
    slots = torch.randperm(cache_size, device=device)[:num_tokens]
    slots[SKIP_STRIDE // 2 :: SKIP_STRIDE] = -1
    cache = torch.zeros(cache_size, dtype=torch.int32, device=device)
    return input_ids, token_map, dead_mask, slots, cache


@pytest.mark.api("functions.write_hash_cache")
@pytest.mark.parametrize("case,num_tokens", CASES)
def test_write_hash_cache(benchmark, perf_environment, case, num_tokens):
    _, device, _, implementation = perf_environment

    def factory():
        input_ids, token_map, dead_mask, slots, cache = _build(num_tokens, device)
        return lambda: functions.write_hash_cache(
            input_ids, token_map, dead_mask, slots, cache, implementation=implementation
        )

    benchmark(factory=factory, op="write_hash_cache", case=case, shape=[num_tokens], dtype="int32")
