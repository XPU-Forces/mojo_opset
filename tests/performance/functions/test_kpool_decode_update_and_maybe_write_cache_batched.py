"""kpool_decode_update_and_maybe_write_cache_batched performance cases (decode and spec-verify shapes)."""

import pytest
import torch

from mojo_opset import functions

HEAD_DIM = 128
POOL_SIZE = 4
BLOCK = 64

# (case, requests, next_n, ring): plain decode steps and spec-verify batches, both
# with a pool-completing phase and without one.
CASES = [
    ("decode_b1_n1", 1, 1, 4),
    ("decode_b8_n1", 8, 1, 4),
    ("decode_b32_n1", 32, 1, 4),
    ("decode_b64_n1", 64, 1, 4),
    ("decode_b128_n1", 128, 1, 4),
    ("decode_b256_n1", 256, 1, 4),
    ("verify_b8_n2", 8, 2, 4),
    ("verify_b16_n4", 16, 4, 4),
    ("verify_b32_n8", 32, 8, 8),
    ("verify_b64_n4", 64, 4, 8),
]


def _inputs(requests, next_n, ring, device, seed=0):
    torch.manual_seed(seed)
    key = torch.randn(requests, next_n, HEAD_DIM, dtype=torch.bfloat16, device=device)
    slot_score = torch.randn(requests, next_n, HEAD_DIM, dtype=torch.bfloat16, device=device)
    ape = torch.randn(POOL_SIZE, HEAD_DIM, dtype=torch.float32, device=device)
    tail_cache = torch.randn(requests, 2, ring, HEAD_DIM, dtype=torch.bfloat16, device=device)

    starts = torch.arange(requests, device=device) % POOL_SIZE
    positions = starts.unsqueeze(1) + torch.arange(next_n, device=device).unsqueeze(0)
    completes = positions % POOL_SIZE == POOL_SIZE - 1
    pool_ordinal = positions // POOL_SIZE - starts.unsqueeze(1) // POOL_SIZE
    # Disjoint per-request stripes: request r writes only pool rows
    # [r * stride, (r + 1) * stride), so no row is written by two requests.
    completing_ordinals = pool_ordinal[completes]
    stride = int(completing_ordinals.max()) + 1 if completing_ordinals.numel() else 1
    slot_mapping = torch.where(
        completes, torch.arange(requests, device=device).unsqueeze(1) * stride + pool_ordinal, -1
    )
    tail_slot_mapping = torch.arange(requests, device=device).unsqueeze(1) * ring + positions % ring
    pool_cache = torch.randn(requests * stride, BLOCK, HEAD_DIM, dtype=torch.bfloat16, device=device)
    index = dict(device=device, dtype=torch.int32)
    return (
        key,
        slot_score,
        ape,
        pool_cache,
        tail_cache,
        tail_slot_mapping.to(**index),
        slot_mapping.to(**index),
        positions.to(**index),
    )


@pytest.mark.api("functions.kpool_decode_update_and_maybe_write_cache_batched")
@pytest.mark.parametrize("case,requests,next_n,ring", CASES, ids=[c[0] for c in CASES])
def test_kpool_decode_update_and_maybe_write_cache_batched(
    benchmark, perf_environment, case, requests, next_n, ring
):
    _, device, _, implementation = perf_environment
    args = _inputs(requests, next_n, ring, device)
    functions.kpool_decode_update_and_maybe_write_cache_batched(*args, POOL_SIZE, implementation=implementation)

    def factory():
        return lambda: functions.kpool_decode_update_and_maybe_write_cache_batched(
            *args, POOL_SIZE, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="kpool_decode_update_and_maybe_write_cache_batched",
        case=case,
        requests=requests,
        next_n=next_n,
        pool_size=POOL_SIZE,
        dtype="bfloat16",
        phase="forward",
    )
