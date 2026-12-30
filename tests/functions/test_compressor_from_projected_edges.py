"""Additional C2 regressions. The original accuracy matrix is kept intact."""

import pytest
import torch

from tests._checks import assert_bitwise_equal
from tests.functions import test_compressor_from_projected as projected

pytestmark = [pytest.mark.api("functions.compressor_from_projected"), pytest.mark.accuracy]


@pytest.mark.parametrize("cores", [1, 7])
def test_shared_page_and_large_position(cores, accuracy_backend):
    # Request 1 reads the entry value of slot 0 even though request 0 writes it.
    # Requests 1 and 3 overwrite only parts of the first request's wrapped tail.
    kv, scores, state, meta, _, _ = projected._build(512, [35, 1, 10, 9], [0, 1, 31, 2**31 - 1], [2, 2, 1, 2], seed=103)
    meta[2].fill_(-999)  # Reserved output bases must have no effect.
    out, updated = projected._execute(kv, scores, state, meta, None, None, accuracy_backend[0], cores=cores)
    projected._check(kv, scores, state, meta, out, updated, None, None)


def test_last_page_order_violation(accuracy_backend):
    # The only collision is beyond the first 256 adjacent comparisons.
    count = 258
    blocks = list(range(1, count)) + [count - 1]
    kv, scores, state, meta, _, _ = projected._build(128, [2] * count, [1] * count, blocks, ring_rows=count, seed=107)
    out, updated = projected._execute(kv, scores, state, meta, None, None, accuracy_backend[0], cores=7)
    projected._check(kv, scores, state, meta, out, updated, None, None)


def test_empty_gather_and_masked_tail(accuracy_backend):
    # The final complete pair ends exactly at T. No padding is available.
    kv, scores, state, meta, prev, indices = projected._build(
        128, [31, 31, 31], [1, 3, 5], [-1, 7, 5], seed=109, capacity=31, gathered="ring"
    )
    kv, scores, prev = kv[:-2], scores[:-2], prev[:0]
    out, updated = projected._execute(kv, scores, state, meta, prev, indices, accuracy_backend[0], cores=2)
    projected._check(kv, scores, state, meta, out, updated, prev, indices)


def test_fp32_payloads_and_bf16_rounding(accuracy_backend):
    kv, scores, state, meta, _, _ = projected._build(128, [33], [0], [1], seed=113)
    kv.fill_(1.0)
    scores.zero_()
    kv[1, :2] = torch.tensor([1 + 1 / 128, 1 + 3 / 128])  # BF16 midpoints after averaging.
    scores[0, 2:5] = torch.tensor([-torch.inf, torch.inf, torch.nan])
    scores[:2, 5] = -torch.inf
    kv[0, 6:9] = torch.tensor([torch.inf, -torch.inf, torch.nan])
    # Unpaired token. Preserve -0, a subnormal, and noncanonical NaN payloads.
    payloads = torch.tensor([-(2**31), 1, 0x7FC01234, 0x7F800007], dtype=torch.int32)
    kv[32, :4].view(torch.int32).copy_(payloads)
    scores[32, :4].view(torch.int32).copy_(payloads.flip(0))
    out, updated = projected._execute(kv, scores, state, meta, None, None, accuracy_backend[0], cores=1)
    expected, ref_state, written = projected._expected(kv, scores, state, meta, None, None)
    # Here some NaNs are intentional. Compare their exact locations and Inf signs.
    torch.testing.assert_close(out[written], expected[written].bfloat16(), rtol=0, atol=0, equal_nan=True)
    assert_bitwise_equal(out[~written], expected[~written].bfloat16(), phase="untouched-out")
    assert_bitwise_equal(updated, ref_state, phase="state")
