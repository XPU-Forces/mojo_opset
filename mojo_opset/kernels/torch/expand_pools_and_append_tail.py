# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch reference for ``expand_pools_and_append_tail`` (identity path only).

Mirrors vLLM's ``expand_pools_to_tokens`` + ``append_tail_to_topk`` sequence:
history columns ``[0, topk)`` expand pool ``g = col // pool_size`` to
``pid * pool_size + col % pool_size`` (``-1`` when ``pid < 0``), and columns
``[topk, topk + pool_size - 1)`` carry the row's trailing incomplete pool
(``-1`` past ``seq_len``).
"""

import torch


def expand_pools_and_append_tail_fwd(
    pool_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_size: int,
    out: torch.Tensor,
) -> None:
    rows, n_groups = pool_ids.shape
    if rows == 0 or n_groups == 0:
        return

    topk = n_groups * pool_size
    device = pool_ids.device

    ids = pool_ids.to(torch.int64)
    offsets = torch.arange(pool_size, device=device, dtype=torch.int64)
    expanded = ids.unsqueeze(-1) * pool_size + offsets
    valid = ids.unsqueeze(-1) >= 0
    history = torch.where(valid, expanded, torch.full_like(expanded, -1))
    out[:, :topk] = history.reshape(rows, topk).to(torch.int32)

    tail_cols = pool_size - 1
    if tail_cols == 0:
        return
    seq = seq_lens.to(torch.int64)
    tail_start = (seq // pool_size) * pool_size
    tail_off = torch.arange(tail_cols, device=device, dtype=torch.int64)
    tail = tail_start[:, None] + tail_off[None, :]
    is_tail = tail_off[None, :] < (seq - tail_start)[:, None]
    out[:, topk:] = torch.where(is_tail, tail, torch.full_like(tail, -1)).to(
        torch.int32
    )
