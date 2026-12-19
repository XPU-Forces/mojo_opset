"""Public flash attention score backward API."""

from typing import Optional

import torch

from ._dispatch import load_impl

_LAYOUT_IDS = {"BNSD": 0, "BSND": 1}
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)


def flash_attention_score_grad(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dy: torch.Tensor,
    *,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    attention_in: torch.Tensor,
    scale_value: float,
    head_num: Optional[int] = None,
    input_layout: str = "BNSD",
    keep_prob: float = 1.0,
    sparse_mode: int = 0,
    implementation: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(dq, dk, dv)`` for fixed-length BNSD/BSND attention."""

    if input_layout not in _LAYOUT_IDS:
        raise ValueError(f"input_layout must be BNSD or BSND, got {input_layout!r}")
    if sparse_mode not in (0, 3):
        raise ValueError(f"sparse_mode must be 0 or 3, got {sparse_mode}")
    if float(keep_prob) != 1.0:
        raise ValueError("keep_prob must be 1.0")
    if query.ndim != 4 or any(t.ndim != 4 for t in (key, value, dy, attention_in)):
        raise ValueError("query, key, value, dy and attention_in must be rank-4 tensors")
    if query.dtype not in _SUPPORTED_DTYPES or any(t.dtype != query.dtype for t in (key, value, dy, attention_in)):
        raise ValueError("query, key, value, dy and attention_in must share float16 or bfloat16 dtype")
    if any(t.device != query.device for t in (key, value, dy, attention_in, softmax_max, softmax_sum)):
        raise ValueError("all tensors must be on the same device")
    if dy.shape != query.shape or attention_in.shape != query.shape or key.shape != value.shape:
        raise ValueError("dy/attention_in must match query and value must match key")
    if any(size == 0 for size in (*query.shape, *key.shape)):
        raise ValueError("flash_attention_score_grad does not support empty dimensions")
    if key.shape[0] != query.shape[0] or key.shape[-1] != query.shape[-1]:
        raise ValueError("query and key must share batch size and head_dim")

    if input_layout == "BNSD":
        batch, n_q, s_q, head_dim = query.shape
        n_kv = key.shape[1]
    else:
        batch, s_q, n_q, head_dim = query.shape
        n_kv = key.shape[2]
    if head_dim % 16:
        raise ValueError(f"head_dim must be a multiple of 16, got {head_dim}")
    if head_dim > 128:
        raise ValueError(f"head_dim must be at most 128, got {head_dim}")
    if n_q % n_kv:
        raise ValueError(f"the number of query heads ({n_q}) must be divisible by KV heads ({n_kv})")
    if head_num is None:
        head_num = n_q
    elif int(head_num) != n_q:
        raise ValueError(f"head_num must match the query head count, got {head_num} and {n_q}")
    if softmax_max.shape != (batch, n_q, s_q, 8) or softmax_sum.shape != (batch, n_q, s_q, 8):
        raise ValueError(f"softmax_max and softmax_sum must have shape {(batch, n_q, s_q, 8)}")
    if softmax_max.dtype != torch.float32 or softmax_sum.dtype != torch.float32:
        raise ValueError("softmax_max and softmax_sum must be float32")

    forward, _ = load_impl("flash_attention_score_grad", implementation)
    return forward(
        dy,
        query,
        key,
        value,
        attention_in,
        softmax_max,
        softmax_sum,
        float(scale_value),
        int(head_num),
        _LAYOUT_IDS[input_layout],
        int(sparse_mode),
        float(keep_prob),
        None,
    )
