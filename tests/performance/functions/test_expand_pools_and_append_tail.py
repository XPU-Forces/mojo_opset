# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Performance cases for ``expand_pools_and_append_tail``.

Shapes are the GLM-5.3-Flash serving shapes (``index_kpool=4``,
``index_topk=2048`` -> 512 pool ids per row, ``out [rows, 2051]``; the
topk-4096 stress rows use 1024 pool ids -> ``out [rows, 4099]``):

  - decode: ``--max-num-seqs 16`` x MTP ``next_n=6`` -> 96 rows, plus a
    4-request wide-topk batch;
  - prefill: chunked prefill at ``--max-num-batched-tokens 8192`` and the
    2x chunk / 2x topk stress shapes.

The data distributions mirror the two call sites: ``mature`` (aged batch, long
context), ``mixed`` (continuous batching), ``fresh`` (newly admitted requests,
fewer pools than n_groups), ``causal`` (chunked prefill) and ``ramp`` (single
prompt chunk whose row i sees i+1 tokens).
"""

import pytest
import torch

from mojo_opset import functions
from tests.performance._workload import training

POOL_SIZE = 4  # GLM-5.3-Flash index_kpool
MAX_SEQ_LEN = 131072  # --max-model-len of the NPU recipe

# Columns: label, rows, seq mode, seq width, n_groups
CASES = [
    ("decode-B16-n6-mtp-128K", 96, "mature", MAX_SEQ_LEN, 512),
    ("decode-B16-n6-mtp-32K", 96, "mature", 32768, 512),
    ("decode-B16-n6-mtp-mixed", 96, "mixed", MAX_SEQ_LEN, 512),
    ("decode-B16-n6-mtp-fresh", 96, "fresh", MAX_SEQ_LEN, 512),
    ("decode-B4-n6-mtp-topk4096", 24, "mature", MAX_SEQ_LEN, 1024),
    ("prefill-8192of128K", 8192, "causal", 122880, 512),
    ("prefill-8192-topk4096", 8192, "causal", 122880, 1024),
    ("prefill-16384of128K", 16384, "causal", 122880, 512),
    ("prefill-1024of32K", 1024, "causal", 31744, 512),
    ("prefill-8192-fresh", 8192, "ramp", 0, 512),
]


def _seq_lens(rows, mode, width, device):
    """Token-granular seq_lens (positions + 1), as the two call sites pass them."""
    if mode == "mature":
        lens = torch.randint(width // 2, width + 1, (rows,), device=device, dtype=torch.int32)
    elif mode == "mixed":
        u = torch.rand(rows, device=device)
        lens = (1024.0 * (width / 1024.0) ** u).to(torch.int32)
    elif mode == "fresh":
        lens = torch.randint(0, 2048, (rows,), device=device, dtype=torch.int32)
    elif mode == "causal":
        idx = torch.arange(1, rows + 1, dtype=torch.int64, device=device)
        lens = (width + idx).clamp_max(MAX_SEQ_LEN).to(torch.int32)
    elif mode == "ramp":
        lens = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
    else:
        raise ValueError(mode)
    return lens


def _pool_ids(seq_lens, n_groups, device):
    """[rows, n_groups] int64 ids in each row's addressable pool range."""
    num_pools = seq_lens.to(torch.int64) // POOL_SIZE
    rand = torch.rand(seq_lens.shape[0], n_groups, device=device)
    ids = (rand * num_pools[:, None].to(torch.float32)).to(torch.int64)
    cols = torch.arange(n_groups, device=device)
    valid = cols[None, :] < num_pools[:, None]
    return torch.where(valid, ids, torch.full_like(ids, -1)).contiguous()


@pytest.mark.api("functions.expand_pools_and_append_tail")
@pytest.mark.parametrize(
    ("label", "rows", "seq_mode", "seq_width", "n_groups"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_expand_pools_and_append_tail(benchmark, perf_environment, label, rows, seq_mode, seq_width, n_groups):
    _, device, _, implementation = perf_environment

    def factory():
        torch.manual_seed(2024)
        seq_lens = _seq_lens(rows, seq_mode, seq_width, device)
        pool_ids = _pool_ids(seq_lens, n_groups, device)
        call = lambda: functions.expand_pools_and_append_tail(
            pool_ids, seq_lens, POOL_SIZE, implementation=implementation
        )
        return training(call, (), "forward")

    benchmark(
        factory=factory,
        op="expand_pools_and_append_tail",
        shape=[rows, n_groups],
        dtype="int64",
        phase="forward",
        pool_size=POOL_SIZE,
        out_cols=n_groups * POOL_SIZE + POOL_SIZE - 1,
        seq_mode=seq_mode,
        seq_width=seq_width,
        label=label,
    )
