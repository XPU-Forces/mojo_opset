"""Bit-exact accuracy tests for the Engram hash-cache write operator.

The int32 slot cache must match a pure-Python per-row oracle exactly (zero
tolerance). The oracle never reads ids on skipped rows (``slot < 0``), which is
why graph-padding rows may carry junk ids.
"""

import pytest
import torch

from mojo_opset import functions
from tests._checks import assert_close

SENTINEL = -123456789
DEAD_ID = -1


def _tensor(data, dtype, device):
    return torch.tensor(data, dtype=dtype, device=device)


def _scalar_reference(input_ids, token_map, dead_mask, slot_mapping, cache, dead_id=DEAD_ID):
    """Verbatim per-row oracle, independent of both the kernel and the torch provider."""
    cache_list = cache.tolist()
    token_map_list = token_map.tolist()
    for token, slot, is_dead in zip(input_ids.tolist(), slot_mapping.tolist(), dead_mask.tolist()):
        if slot >= 0:
            cache_list[slot] = dead_id if is_dead else token_map_list[token]
    return torch.tensor(cache_list, dtype=cache.dtype, device=cache.device)


def _row_oracle(cache, input_ids, token_map, dead_mask, slot_mapping, dead_id=DEAD_ID):
    """Per-row oracle on a device copy, for caches too large to ``tolist()``."""
    expected = cache.clone()
    token_map_list = token_map.tolist()
    for token, slot, is_dead in zip(input_ids.tolist(), slot_mapping.tolist(), dead_mask.tolist()):
        if slot >= 0:
            expected[slot] = dead_id if is_dead else token_map_list[token]
    return expected


def _strided_view(values, stride, device):
    storage = torch.zeros(values.numel() * stride, dtype=values.dtype, device=device)
    view = storage[::stride]
    view.copy_(values)
    return view


def _build_replay_case(query_len, strided_slots, large_hashes, device):
    """Inputs ported from ``test_engram_hash_cache_replay`` (cache half)."""
    num_tokens = 2 * query_len + 3
    blocks = (3 * query_len + 15) // 16
    tables = [list(range(blocks, 2 * blocks)), list(range(blocks))]
    token_map = _tensor([i * 3091 if large_hashes else i % 7 for i in range(32)], torch.int32, device)
    cache = _tensor([SENTINEL] * (2 * blocks * 16), torch.int32, device)
    slots_storage = _tensor([-1] * (num_tokens * (2 if strided_slots else 1)), torch.int64, device)
    slots = slots_storage[::2] if strided_slots else slots_storage
    input_ids = _tensor([0] * num_tokens, torch.int64, device)
    dead_mask = _tensor([False] * num_tokens, torch.bool, device)
    return dict(
        num_tokens=num_tokens,
        tables=tables,
        token_map=token_map,
        cache=cache,
        slots=slots,
        input_ids=input_ids,
        dead_mask=dead_mask,
    )


@pytest.mark.api("functions.write_hash_cache")
@pytest.mark.accuracy
@pytest.mark.bitwise
@pytest.mark.parametrize("query_len", [1, 17, 257])
@pytest.mark.parametrize("strided_slots", [False, True])
@pytest.mark.parametrize("large_hashes", [False, True])
def test_write_hash_cache_replay_matches_reference(accuracy_backend, query_len, strided_slots, large_hashes):
    """Changing ids/slots/dead across steps, including a fully padded replay."""
    implementation, _, device = accuracy_backend
    case = _build_replay_case(query_len, strided_slots, large_hashes, device)
    num_tokens = case["num_tokens"]
    cache, slots = case["cache"], case["slots"]
    input_ids, dead_mask = case["input_ids"], case["dead_mask"]

    expected_cache = cache.tolist()
    token_map_list = case["token_map"].tolist()

    for step in range(3):
        ids = [(i + 3 * step) % 32 for i in range(num_tokens)]
        pos = list(range(step * query_len, (step + 1) * query_len)) * 2
        physical_slots = [case["tables"][i // query_len][p // 16] * 16 + p % 16 for i, p in enumerate(pos)]
        pos += [0] * 3
        physical_slots += [-1] * 3
        # A fully padded replay must leave every cache slot untouched.
        if step == 2:
            physical_slots = [-1] * num_tokens
        dead = [(i + step) % 5 == 0 for i in range(num_tokens)]

        input_ids.copy_(_tensor(ids, torch.int64, device))
        slots.copy_(_tensor(physical_slots, torch.int64, device))
        dead_mask.copy_(_tensor(dead, torch.bool, device))

        for token, slot, is_dead in zip(ids, physical_slots, dead):
            if slot >= 0:
                expected_cache[slot] = DEAD_ID if is_dead else token_map_list[token]

        returned = functions.write_hash_cache(
            input_ids, case["token_map"], dead_mask, slots, cache, implementation=implementation
        )
        assert returned is cache
        expected = _tensor(expected_cache, torch.int32, device)
        assert torch.equal(cache, expected), (
            f"step {step}: mismatch (query_len={query_len}, "
            f"strided_slots={strided_slots}, large_hashes={large_hashes})"
        )

    # Empty forward must not touch history (upstream checks this last).
    before = cache.clone()
    functions.write_hash_cache(
        input_ids[:0], case["token_map"], dead_mask[:0], slots[:0], cache, implementation=implementation
    )
    assert torch.equal(cache, before), "empty input modified the cache"


@pytest.mark.api("functions.write_hash_cache")
@pytest.mark.accuracy
@pytest.mark.bitwise
def test_write_hash_cache_scalar_golden(accuracy_backend):
    """The vectorized device kernel must agree with the per-row oracle."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(7)
    num_tokens = 513
    token_map = torch.randint(0, 200000, (1024,), dtype=torch.int32, device=device)
    input_ids = torch.randint(0, 1024, (num_tokens,), dtype=torch.int64, device=device)
    dead_mask = torch.rand(num_tokens, device=device) < 0.3
    slots = torch.randperm(4 * num_tokens, device=device)[:num_tokens]
    slots[7::11] = -1

    expected = _scalar_reference(
        input_ids,
        token_map,
        dead_mask,
        slots,
        torch.full((4 * num_tokens,), SENTINEL, dtype=torch.int32, device=device),
    )
    actual = torch.full((4 * num_tokens,), SENTINEL, dtype=torch.int32, device=device)
    functions.write_hash_cache(input_ids, token_map, dead_mask, slots, actual, implementation=implementation)
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.write_hash_cache")
@pytest.mark.accuracy
@pytest.mark.bitwise
def test_write_hash_cache_empty_input_is_noop(accuracy_backend):
    """num_tokens == 0 launches nothing and leaves history untouched."""
    implementation, _, device = accuracy_backend
    cache = torch.arange(16, dtype=torch.int32, device=device)
    before = cache.clone()
    functions.write_hash_cache(
        torch.empty(0, dtype=torch.int64, device=device),
        torch.empty(8, dtype=torch.int32, device=device),
        torch.empty(0, dtype=torch.bool, device=device),
        torch.empty(0, dtype=torch.int64, device=device),
        cache,
        implementation=implementation,
    )
    assert torch.equal(cache, before)


@pytest.mark.api("functions.write_hash_cache")
@pytest.mark.accuracy
@pytest.mark.bitwise
@pytest.mark.parametrize("seed", list(range(20)))
def test_write_hash_cache_fuzz(accuracy_backend, seed):
    """Random shapes, strides, accepted dtypes and skipped/junk graph rows."""
    implementation, _, device = accuracy_backend
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    def randint(low, high):
        return int(torch.randint(low, high, (1,), generator=gen))

    num_tokens = randint(1, 4096)
    slot_stride = [1, 2][randint(0, 2)]
    input_stride = [1, 2][randint(0, 2)]
    input_dtype = [torch.int32, torch.int64][randint(0, 2)]
    slot_dtype = [torch.int32, torch.int64][randint(0, 2)]
    vocab = randint(2, 4096)
    cache_size = 2 * num_tokens + 64
    invalid_frac = [0.0, 0.15, 0.6][randint(0, 3)]
    dead_frac = [0.0, 0.3, 0.8][randint(0, 3)]

    input_ids = torch.randint(0, vocab, (num_tokens,), dtype=input_dtype, device=device)
    input_ids = _strided_view(input_ids, input_stride, device)
    dead_mask = torch.rand(num_tokens, device=device) < dead_frac
    dead_mask = _strided_view(dead_mask, input_stride, device)
    slots = torch.randperm(cache_size, device=device)[:num_tokens].to(slot_dtype)
    slots[torch.rand(num_tokens, device=device) < invalid_frac] = -1
    slots = _strided_view(slots, slot_stride, device)
    # Skipped rows may carry junk ids (graph padding); they must stay unread.
    junk = (slots < 0).nonzero().flatten()
    if junk.numel():
        junk_ids = (torch.arange(junk.numel(), device=device) + (vocab + 1000)).to(input_ids.dtype)
        input_ids[junk] = junk_ids
    token_map = torch.randint(0, 10**9, (vocab,), dtype=torch.int32, device=device)

    expected = _scalar_reference(
        input_ids,
        token_map,
        dead_mask,
        slots,
        torch.full((cache_size,), SENTINEL, dtype=torch.int32, device=device),
    )
    actual = torch.full((cache_size,), SENTINEL, dtype=torch.int32, device=device)
    functions.write_hash_cache(input_ids, token_map, dead_mask, slots, actual, implementation=implementation)
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.write_hash_cache")
@pytest.mark.accuracy
@pytest.mark.bitwise
@pytest.mark.parametrize("cache_size", [2**24 - 1, 2**24, 2**24 + 4096], ids=["below_limit", "at_limit", "above_limit"])
def test_write_hash_cache_large_cache_boundary(accuracy_backend, cache_size):
    """Both sides of the 2**24 float32-exact limit must write bit-exactly.

    Row masks are compared in float32 while the cache stays below 2**24; at or
    above it the rounded compare would drop rows, so the int64 path takes over.
    Slots adjacent to the limit pin the boundary itself.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(11)
    num_tokens = 513
    token_map = torch.randint(0, 200000, (1024,), dtype=torch.int32, device=device)
    input_ids = torch.randint(0, 1024, (num_tokens,), dtype=torch.int64, device=device)
    dead_mask = torch.rand(num_tokens, device=device) < 0.3
    # Random slots stay far below the limit: a duplicate of a boundary slot
    # would make the parallel write order-dependent.
    slots = torch.randperm(8 * num_tokens, device=device)[:num_tokens]
    slots[7::11] = -1
    boundary = [
        slot
        for slot in sorted({2**24 - 1, 2**24, 2**24 + 1, cache_size - 2, cache_size - 1})
        if 2**24 - 64 <= slot < cache_size
    ]
    slots[: len(boundary)] = torch.tensor(boundary, dtype=torch.int64, device=device)

    cache = torch.full((cache_size,), SENTINEL, dtype=torch.int32, device=device)
    expected = _row_oracle(cache, input_ids, token_map, dead_mask, slots)
    functions.write_hash_cache(input_ids, token_map, dead_mask, slots, cache, implementation=implementation)
    assert torch.equal(cache, expected), f"mismatch at cache_size={cache_size} (boundary slots {boundary})"
