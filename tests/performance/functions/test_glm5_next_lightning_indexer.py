"""glm5_next_lightning_indexer performance cases (prefill, decode, spec-verify shapes)."""

import pytest
import torch

from mojo_opset import functions

HEAD_DIM = 128
POOL_SIZE = 4
INDEX_TOPK = 2048
BLOCK = 64

# (case, tokens per request, first position per request, pack_tail, heads). Decode rows keep one
# token per request at position seq-1; verify rows continue next_n tokens past their context; prefill
# rows count from position 0. The packed row shifts its decode token back so the tail pool is non-empty.
CASES = [
    ("prefill_4k", [4096], [0], False, 64),
    ("prefill_32k", [32768], [0], False, 64),
    ("prefill_128k", [131072], [0], False, 64),
    ("prefill_mixed_8x4k", [1024, 2048, 3072, 4096, 5120, 6144, 7168, 4096], [0] * 8, False, 64),
    ("decode_b64_4k", [1] * 64, [4095] * 64, False, 64),
    ("decode_b256_32k", [1] * 256, [32767] * 256, False, 64),
    ("decode_b256_128k", [1] * 256, [131071] * 256, False, 64),
    ("verify_b64_n4", [4] * 64, [32764] * 64, False, 64),
    ("verify_b32_n2_mixed", [2] * 32, [4096 + row * 925 for row in range(32)], False, 64),
    ("short_ctx_b256", [1] * 256, [2047] * 256, False, 64),
    ("packed_tail_decode_b128", [1] * 128, [16382] * 128, True, 64),
    ("heads_16_prefill_8k", [8192], [0], False, 16),
]


def _inputs(tokens_per_request, starts, pack_tail, heads, device, seed=0):
    torch.manual_seed(seed)
    counts = torch.tensor(tokens_per_request, dtype=torch.int64)
    bases = torch.tensor(starts, dtype=torch.int64)
    requests = counts.numel()
    total = int(counts.sum())
    cum = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)])
    request_id = torch.repeat_interleave(torch.arange(requests, dtype=torch.int64), counts)
    positions = bases[request_id] + torch.arange(total, dtype=torch.int64) - cum[request_id]
    last = int((bases + counts).max())
    pool_seq_lens = (bases + counts) // POOL_SIZE
    max_pool_seq_len = -(-last // POOL_SIZE)
    pages_per_request = -(-max_pool_seq_len // BLOCK)
    pages = requests * pages_per_request
    block_table = torch.randperm(pages, device=device).reshape(requests, pages_per_request).int()
    pool_cache = torch.randn(pages, BLOCK, HEAD_DIM, dtype=torch.bfloat16, device=device)
    query = torch.randn(total, heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
    weights = torch.randn(total, heads, dtype=torch.bfloat16, device=device)
    index = dict(device=device, dtype=torch.int32)
    return (
        query,
        weights,
        pool_cache,
        block_table,
        cum.to(**index),
        pool_seq_lens.to(**index),
        positions.to(**index),
        INDEX_TOPK,
        POOL_SIZE,
        max_pool_seq_len,
        pack_tail,
    )


@pytest.mark.api("functions.glm5_next_lightning_indexer")
@pytest.mark.parametrize(
    "case,tokens_per_request,starts,pack_tail,heads",
    CASES,
    ids=[c[0] for c in CASES],
)
def test_glm5_next_lightning_indexer(benchmark, perf_environment, case, tokens_per_request, starts, pack_tail, heads):
    _, device, target, implementation = perf_environment
    args = _inputs(tokens_per_request, starts, pack_tail, heads, device)
    try:
        functions.glm5_next_lightning_indexer(*args, implementation=implementation)
    except (LookupError, NotImplementedError) as error:
        assert str(target).startswith("npu.a2") and implementation != "torch", error
        pytest.skip(f"declared unsupported: {error}")

    def factory():
        return lambda: functions.glm5_next_lightning_indexer(*args, implementation=implementation)

    benchmark(
        factory=factory,
        op="glm5_next_lightning_indexer",
        case=case,
        requests=len(tokens_per_request),
        tokens=sum(tokens_per_request),
        pool_size=POOL_SIZE,
        index_topk=INDEX_TOPK,
        dtype="bfloat16",
        phase="forward",
    )
