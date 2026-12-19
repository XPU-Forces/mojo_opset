"""Torch reference for the batch-invariant flash attention score forward."""

from __future__ import annotations

import torch

_MIN_VALUE = torch.finfo(torch.float32).min
_LAYOUT_IDS = {"BNSD": 0, "BSND": 3}


def _layout_id(input_layout) -> int:
    if isinstance(input_layout, str):
        try:
            return _LAYOUT_IDS[input_layout]
        except KeyError:
            raise ValueError(f"input_layout must be BNSD or BSND, got {input_layout!r}") from None
    layout = int(input_layout)
    if layout not in (0, 3):
        raise ValueError(f"input_layout must be BNSD (0) or BSND (3), got {layout}")
    return layout


def flash_attention_score_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    atten_mask: torch.Tensor | None,
    scale_value: float,
    head_num: int,
    input_layout,
    sparse_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(out, softmax_max, softmax_sum)`` in the CATLASS Python layout."""

    if atten_mask is not None:
        raise ValueError("flash_attention_score reference only supports atten_mask=None")
    layout = _layout_id(input_layout)
    sparse = int(sparse_mode)
    if sparse not in (0, 3):
        raise ValueError(f"sparse_mode must be 0 or 3, got {sparse}")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key and value must be rank-4 tensors")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("query dtype must be float16 or bfloat16")
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("query, key and value must share dtype")
    if key.shape != value.shape:
        raise ValueError("key and value must have identical shapes")
    if any(size == 0 for size in (*query.shape, *key.shape, *value.shape)):
        raise ValueError("flash_attention_score does not support empty dimensions")

    if layout == 0:
        batch, n_q, s_q, head_dim = query.shape
        n_kv, s_kv = key.shape[1], key.shape[2]
        q = query
        k = key
        v = value
    else:
        batch, s_q, n_q, head_dim = query.shape
        s_kv, n_kv = key.shape[1], key.shape[2]
        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)

    if int(head_num) != int(n_q):
        raise ValueError(f"head_num must match the query head count, got {head_num} and {n_q}")
    if key.shape[-1] != head_dim:
        raise ValueError("query and key must share head_dim")
    if n_kv <= 0 or n_q % n_kv:
        raise ValueError("the number of query heads must be divisible by the number of KV heads")

    group = n_q // n_kv
    k_f = k.float()
    v_f = v.float()
    if group > 1:
        k_f = k_f.repeat_interleave(group, dim=1)
        v_f = v_f.repeat_interleave(group, dim=1)

    scores = torch.matmul(q.float(), k_f.transpose(-1, -2)) * float(scale_value)
    if sparse == 3:
        q_pos = torch.arange(s_q, device=q.device, dtype=torch.int64).view(-1, 1)
        k_pos = torch.arange(s_kv, device=q.device, dtype=torch.int64).view(1, -1)
        keep = k_pos <= q_pos + (s_kv - s_q)
        scores = scores.masked_fill(~keep.view(1, 1, s_q, s_kv), float("-inf"))

    row_max_raw = scores.max(dim=-1).values
    all_masked = ~torch.isfinite(row_max_raw)
    row_max = torch.where(all_masked, torch.full_like(row_max_raw, _MIN_VALUE), row_max_raw)
    probs = torch.exp(scores - row_max.unsqueeze(-1))
    probs = torch.where(all_masked.unsqueeze(-1), torch.zeros_like(probs), probs)
    row_sum = probs.sum(dim=-1)

    probs_io = probs.to(q.dtype).float()
    out = torch.matmul(probs_io, v_f) / row_sum.clamp_min(1).unsqueeze(-1)
    out = out.to(q.dtype)

    if layout == 3:
        out = out.transpose(1, 2).contiguous()

    stats_max = row_max.unsqueeze(-1).expand(*row_max.shape, 8).contiguous()
    stats_sum = row_sum.unsqueeze(-1).expand(*row_sum.shape, 8).contiguous()
    return out, stats_max, stats_sum
