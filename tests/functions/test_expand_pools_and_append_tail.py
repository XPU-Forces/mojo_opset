# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accuracy tests for ``expand_pools_and_append_tail``.

The operator is pure integer index arithmetic, so the comparison against the
torch reference is exact equality: there is no tolerance to tune, and a
tolerance would hide the only failure mode that matters (a pool id expanded to
the wrong column, or a tail column keeping garbage instead of -1).
"""

import pytest
import torch

from mojo_opset import functions
from tests._checks import assert_close

EXACT = {"rtol": 0, "atol": 0}

# Pool ids stay well below 2**31 / pool_size so the int32 intermediate inside
# the kernel cannot overflow.
MAX_POOL_ID = 4096
MAX_SEQ_LEN = 262144 + 64

# Official vLLM case, lifted from
# tests/v1/attention/test_sparse_indexer_decode_seq_lens.py (KPOOL=4,
# TOPK_TOKENS=16, 3 requests padded to next_n=4). Upstream asserts only two
# tail elements; here the whole [12, 19] tensor is compared.
OFFICIAL_SEQ_LENS = [31, 0, 0, 0, 101, 102, 103, 104, 8, 9, 10, 0]


def _make_ids(rows, n_groups, seed, device, invalid_frac=0.0, all_invalid_rows=0, dtype=torch.int64):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, MAX_POOL_ID, (rows, n_groups), generator=gen, dtype=torch.int64)
    if invalid_frac > 0:
        drop = torch.rand((rows, n_groups), generator=gen) < invalid_frac
        ids = torch.where(drop, torch.full_like(ids, -1), ids)
    if all_invalid_rows:
        ids[:all_invalid_rows] = -1
    return ids.to(dtype).to(device)


def _make_seq_lens(rows, pool_size, seed, device, mode="random"):
    gen = torch.Generator().manual_seed(seed + 7919)
    if mode == "zero":
        seq = torch.zeros(rows, dtype=torch.int32)
    elif mode == "tiny":
        seq = torch.randint(0, pool_size, (rows,), generator=gen, dtype=torch.int32)
    elif mode == "exact_multiple":
        k = torch.randint(0, MAX_SEQ_LEN // pool_size, (rows,), generator=gen, dtype=torch.int32)
        seq = k * pool_size
    else:  # random
        seq = torch.randint(0, MAX_SEQ_LEN, (rows,), generator=gen, dtype=torch.int32)
    return seq.to(device)


def _both(pool_ids, seq_lens, pool_size, accuracy_backend):
    implementation, _, _ = accuracy_backend
    got = functions.expand_pools_and_append_tail(
        pool_ids, seq_lens, pool_size, implementation=implementation
    )
    expected = functions.expand_pools_and_append_tail(
        pool_ids, seq_lens, pool_size, implementation="torch"
    )
    return got, expected


def _check(pool_ids, seq_lens, pool_size, case_id, accuracy_backend):
    got, expected = _both(pool_ids, seq_lens, pool_size, accuracy_backend)

    expected_cols = pool_ids.shape[1] * pool_size + pool_size - 1
    assert got.dtype == torch.int32, f"{case_id}: dtype {got.dtype} != int32"
    assert tuple(got.shape) == (pool_ids.shape[0], expected_cols), (
        f"{case_id}: shape {tuple(got.shape)} != {(pool_ids.shape[0], expected_cols)}"
    )
    assert_close(got, expected, **EXACT)


# (case_id, rows, n_groups, pool_size, ids_kwargs, seq_mode, seq_seed)
CASES = [
    # --- production-shaped widths: out_cols = n_groups*pool_size + pool_size-1
    ("pool32-rows1-decode", 1, 64, 32, dict(seed=1), "random", 1),
    ("pool32-rows256", 256, 64, 32, dict(seed=2), "random", 2),
    ("pool32-rows8192-prefill", 8192, 64, 32, dict(seed=3), "random", 3),
    # pool_size=4 with 64 groups -> out_cols=259, the official pool width but at
    # multi-tile width.
    ("pool4-rows256-multitile", 256, 64, 4, dict(seed=4), "random", 4),
    # out_cols = 32*4 + 3 = 131 -> the second history tile is partial for the
    # generic fallback (out_cols is not a multiple of 128).
    ("tile-edge-outcols131", 64, 32, 4, dict(seed=5), "random", 5),
    # --- invalid pool ids
    ("invalid-30pct-pool32", 256, 64, 32, dict(seed=6, invalid_frac=0.3), "random", 6),
    ("all-invalid-rows-pool32", 64, 64, 32, dict(seed=7, all_invalid_rows=8), "random", 7),
    # --- tail boundaries
    ("tail-exact-multiple", 128, 64, 32, dict(seed=8), "exact_multiple", 8),
    ("seq-len-tiny", 128, 64, 32, dict(seed=9), "tiny", 9),
    ("seq-len-zero", 32, 64, 32, dict(seed=10), "zero", 10),
    # --- dtype / degenerate pool size
    ("ids-int32-small", 64, 64, 32, dict(seed=11, dtype=torch.int32), "random", 11),
    ("pool-size-1-degenerate", 32, 64, 1, dict(seed=12), "random", 12),
    # --- non-power-of-two pool size: only reachable through the per-lane gather
    # (`WIN=False`), the `%` offset paths (`AND_PS=False`/`OFLAT=False`) and, at
    # rows >= 1024, the narrow border tile (`BSPLIT=True`). out_cols = 1538 puts
    # six full 256-wide tiles in front of the tail fold.
    ("pool3-rows64-gather", 64, 512, 3, dict(seed=13), "random", 13),
    # rows >= 1024 with out_cols < BLOCK_COLS: n_full == 0 keeps this on the 2D
    # kernel with BSPLIT=True (a border tile that is the whole row).
    ("pool4-rows1024-border-only", 1024, 64, 4, dict(seed=14), "random", 14),
    # rows >= 1024 and a non-power-of-two pool: n_full == 1 forces the 2D kernel
    # (the 1D one needs use_win) so tile 0 takes the gather fallback and tile 1
    # the narrow border tile.
    ("pool3-rows1024-border-gather", 1024, 384, 3, dict(seed=15), "random", 15),
]


@pytest.mark.api("functions.expand_pools_and_append_tail")
@pytest.mark.parametrize(
    ("case_id", "rows", "n_groups", "pool_size", "ids_kwargs", "seq_mode", "seq_seed"),
    CASES,
    ids=[case[0] for case in CASES],
)
@pytest.mark.accuracy
def test_expand_pools_and_append_tail_accuracy(
    accuracy_backend, case_id, rows, n_groups, pool_size, ids_kwargs, seq_mode, seq_seed
):
    _, _, device = accuracy_backend
    pool_ids = _make_ids(rows, n_groups, device=device, **ids_kwargs)
    seq_lens = _make_seq_lens(rows, pool_size, seq_seed, device, seq_mode)
    _check(pool_ids, seq_lens, pool_size, case_id, accuracy_backend)


@pytest.mark.api("functions.expand_pools_and_append_tail")
@pytest.mark.accuracy
def test_expand_pools_and_append_tail_official_case(accuracy_backend):
    """The upstream indirect case, compared over its whole [12, 19] output.

    Upstream only pins out[4,16]=100 and out[10,16:18]=[8,9]; the history
    region (pid*4+o for ids 0..3) and the four seq_len=0 rows are unpinned
    there, so a kernel that scrambled them would still pass upstream.
    """
    _, _, device = accuracy_backend
    rows, n_groups, pool_size = 12, 4, 4
    pool_ids = torch.arange(n_groups, dtype=torch.int64).expand(rows, n_groups).contiguous()
    seq_lens = torch.tensor(OFFICIAL_SEQ_LENS, dtype=torch.int32)

    got, expected = _both(pool_ids.to(device), seq_lens.to(device), pool_size, accuracy_backend)
    assert tuple(got.shape) == (12, 19)
    assert_close(got, expected, **EXACT)

    # Re-assert the two upstream anchors so a reference typo cannot hide them.
    assert int(got[4, 16]) == 100
    assert got[10, 16:18].tolist() == [8, 9]


@pytest.mark.api("functions.expand_pools_and_append_tail")
@pytest.mark.parametrize("seed", list(range(20)))
@pytest.mark.accuracy
def test_expand_pools_and_append_tail_fuzz(accuracy_backend, seed):
    """Random shapes / invalidity / tail phases across 20 seeds."""
    _, _, device = accuracy_backend
    gen = torch.Generator().manual_seed(seed)
    rows = int(torch.randint(1, 65, (1,), generator=gen))
    pool_size = [4, 32][int(torch.randint(0, 2, (1,), generator=gen))]
    n_groups = int(torch.randint(1, 65, (1,), generator=gen))
    invalid_frac = float(torch.rand((1,), generator=gen)) * 0.4

    pool_ids = _make_ids(rows, n_groups, seed, device, invalid_frac=invalid_frac)
    seq_lens = _make_seq_lens(rows, pool_size, seed, device, "random")
    _check(pool_ids, seq_lens, pool_size, f"fuzz-seed{seed}", accuracy_backend)


@pytest.mark.api("functions.expand_pools_and_append_tail")
@pytest.mark.accuracy
def test_expand_pools_and_append_tail_out_argument(accuracy_backend):
    """A caller-owned destination is written in place and returned as-is."""
    _, _, device = accuracy_backend
    pool_ids = _make_ids(16, 64, 21, device)
    seq_lens = _make_seq_lens(16, 4, 21, device)
    out = torch.full((16, 64 * 4 + 3), -7, dtype=torch.int32, device=device)

    actual = functions.expand_pools_and_append_tail(
        pool_ids, seq_lens, 4, out, implementation=accuracy_backend[0]
    )
    expected = functions.expand_pools_and_append_tail(
        pool_ids, seq_lens, 4, implementation="torch"
    )
    assert actual is out
    assert_close(out, expected, **EXACT)


@pytest.mark.api("functions.expand_pools_and_append_tail")
@pytest.mark.parametrize("shape", [(0, 64), (3, 0)])
@pytest.mark.accuracy
def test_expand_pools_and_append_tail_empty_accuracy(accuracy_backend, shape):
    rows, n_groups = shape
    torch.manual_seed(0)
    pool_ids = torch.zeros(shape, dtype=torch.int64, device=accuracy_backend[2])
    seq_lens = torch.zeros(rows, dtype=torch.int32, device=accuracy_backend[2])
    got, expected = _both(pool_ids, seq_lens, 4, accuracy_backend)
    assert tuple(got.shape) == (rows, n_groups * 4 + 3)
    if rows == 0:
        assert_close(got, expected, **EXACT)


@pytest.mark.api("functions.expand_pools_and_append_tail")
@pytest.mark.accuracy
def test_expand_pools_and_append_tail_contract_errors(accuracy_backend):
    """Malformed inputs fail fast instead of reading the wrong memory."""
    _, _, device = accuracy_backend
    ids = torch.zeros(4, 8, dtype=torch.int64, device=device)
    seq = torch.zeros(4, dtype=torch.int32, device=device)

    with pytest.raises(ValueError):
        functions.expand_pools_and_append_tail(ids[0], seq, 4)
    with pytest.raises(ValueError):
        functions.expand_pools_and_append_tail(ids, seq[:2], 4)
    with pytest.raises(TypeError):
        functions.expand_pools_and_append_tail(ids, seq.to(torch.int64), 4)
    with pytest.raises(TypeError):
        functions.expand_pools_and_append_tail(ids.to(torch.int16), seq, 4)
    with pytest.raises(ValueError):
        functions.expand_pools_and_append_tail(ids, seq, 0)
    with pytest.raises(ValueError):
        functions.expand_pools_and_append_tail(
            ids, seq, 4, torch.empty(4, 36, dtype=torch.int32, device=device)
        )


@pytest.mark.api("functions.expand_pools_and_append_tail")
@pytest.mark.accuracy
def test_expand_pools_and_append_tail_custom_op_check(accuracy_backend):
    """opcheck pins the schema, ``mutates_args`` and the fake implementation."""
    implementation, target, device = accuracy_backend
    if implementation == "torch" or not target.startswith("npu."):
        pytest.skip("opcheck targets the registered NPU Triton custom op")
    namespace = f"mojo_npu_triton_{target.split('.')[1]}"
    pool_ids = _make_ids(4, 16, 31, device)
    seq_lens = _make_seq_lens(4, 4, 31, device)
    out = torch.empty((4, 16 * 4 + 3), dtype=torch.int32, device=device)
    # Importing the backend module registers the custom op.
    functions.expand_pools_and_append_tail(pool_ids, seq_lens, 4, out, implementation=implementation)
    op = getattr(getattr(torch.ops, namespace), "expand_pools_and_append_tail_fwd")
    torch.library.opcheck(
        op, (pool_ids, seq_lens, 4, out), test_utils=("test_schema", "test_faketensor")
    )
