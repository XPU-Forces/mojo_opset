# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused ``expand_pools_to_tokens`` + ``append_tail_to_topk`` (identity path).

Used by the GLM-5.3-Flash indexer: ``pool_ids`` holds the selected pool ids of
each row, and the kernel expands every id into its ``pool_size`` consecutive
token positions, then appends the row's trailing incomplete pool. Output is
``[rows, topk + pool_size - 1]`` int32, with ``topk = n_groups * pool_size``.

Preconditions (all enforced here):
  - ``pool_ids`` is a 2D int32/int64 tensor; ids ``< 0`` are the invalid
    sentinel and are written as ``-1``;
  - ``seq_lens`` is a 1D int32 tensor of token-granular lengths (positions + 1),
    one per row;
  - ``pool_size >= 1`` (power-of-two sizes take the 2D fast path).
"""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_OP_ID = "expand_pools_and_append_tail"


def expand_pools_and_append_tail(
    pool_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_size: int,
    out: Optional[torch.Tensor] = None,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Expand selected pools and append each row's trailing incomplete pool.

    Args:
        pool_ids: ``[rows, n_groups]`` int32/int64 pool ids; negative = invalid.
        seq_lens: ``[rows]`` int32 token-granular sequence lengths.
        pool_size: tokens covered by one pool.
        out: optional ``[rows, n_groups * pool_size + pool_size - 1]`` int32
            destination; allocated when omitted.
        implementation: optional backend override (``"torch"`` for the
            reference), resolved from the target config when omitted.

    Returns:
        The ``[rows, topk + pool_size - 1]`` int32 output tensor.
    """
    _require_inference(_OP_ID, pool_ids, seq_lens, out)
    if pool_ids.dim() != 2:
        raise ValueError(f"{_OP_ID}: pool_ids must be 2D [rows, n_groups]")
    if pool_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{_OP_ID}: pool_ids must be int32 or int64")
    if seq_lens.dim() != 1 or seq_lens.shape[0] != pool_ids.shape[0]:
        raise ValueError(f"{_OP_ID}: seq_lens must be 1D [rows] aligned with pool_ids")
    if seq_lens.dtype != torch.int32:
        raise TypeError(f"{_OP_ID}: seq_lens must be int32")
    if pool_size < 1:
        raise ValueError(f"{_OP_ID}: pool_size must be >= 1")

    # The kernel reads both inputs as unit-stride rows/columns.
    if not pool_ids.is_contiguous():
        pool_ids = pool_ids.contiguous()
    if not seq_lens.is_contiguous():
        seq_lens = seq_lens.contiguous()

    rows, n_groups = pool_ids.shape
    out_cols = n_groups * pool_size + pool_size - 1
    if out is None:
        out = torch.empty((rows, out_cols), dtype=torch.int32, device=pool_ids.device)
    else:
        if tuple(out.shape) != (rows, out_cols):
            raise ValueError(
                f"{_OP_ID}: out must be [{rows}, {out_cols}], got {tuple(out.shape)}"
            )
        if out.dtype != torch.int32:
            raise TypeError(f"{_OP_ID}: out must be int32")
        if out.device != pool_ids.device:
            raise ValueError(f"{_OP_ID}: out must live on {pool_ids.device}")
        if not out.is_contiguous():
            raise ValueError(f"{_OP_ID}: out must be contiguous")

    forward, _ = load_impl(_OP_ID, implementation)
    forward(pool_ids, seq_lens, pool_size, out)
    return out
