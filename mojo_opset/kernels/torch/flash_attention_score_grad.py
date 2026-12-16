"""Torch reference for the batch-invariant flash attention score backward."""

from __future__ import annotations

import torch

_LAYOUT_IDS = {"BNSD": 0, "BSND": 1}


def _layout_id(input_layout) -> int:
    if isinstance(input_layout, str):
        try:
            return _LAYOUT_IDS[input_layout]
        except KeyError:
            raise ValueError(f"input_layout must be BNSD or BSND, got {input_layout!r}") from None
    layout = int(input_layout)
    if layout not in (0, 1):
        raise ValueError(f"input_layout must be BNSD (0) or BSND (1), got {layout}")
    return layout


def _reduce_gqa(tensor: torch.Tensor, n_kv: int, group: int) -> torch.Tensor:
    if group == 1:
        return tensor
    batch, _, seq_len, head_dim = tensor.shape
    return tensor.view(batch, n_kv, group, seq_len, head_dim).sum(dim=2)


def flash_attention_score_grad_fwd(
    dy: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_in: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    scale_value: float,
    head_num: int,
    input_layout,
    sparse_mode: int,
    keep_prob: float,
    atten_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(dq, dk, dv)`` using the forward statistics."""

    if atten_mask is not None:
        raise ValueError("flash_attention_score_grad reference only supports atten_mask=None")
    layout = _layout_id(input_layout)
    sparse = int(sparse_mode)
    if sparse not in (0, 3):
        raise ValueError(f"sparse_mode must be 0 or 3, got {sparse}")
    if float(keep_prob) != 1.0:
        raise ValueError("keep_prob must be 1.0")
    if query.ndim != 4 or any(t.ndim != 4 for t in (key, value, dy, attention_in)):
        raise ValueError("query, key, value, dy and attention_in must be rank-4 tensors")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("query dtype must be float16 or bfloat16")
    if any(t.dtype != query.dtype for t in (key, value, dy, attention_in)):
        raise ValueError("all attention tensors must share dtype")
    if dy.shape != query.shape or attention_in.shape != query.shape or key.shape != value.shape:
        raise ValueError("dy/attention_in must match query and value must match key")
    if softmax_max.dtype != torch.float32 or softmax_sum.dtype != torch.float32:
        raise ValueError("softmax_max and softmax_sum must be float32")

    if layout == 0:
        batch, n_q, s_q, head_dim = query.shape
        n_kv, s_kv = key.shape[1], key.shape[2]
        q = query
        k = key
        v = value
        do = dy
        out = attention_in
    else:
        batch, s_q, n_q, head_dim = query.shape
        s_kv, n_kv = key.shape[1], key.shape[2]
        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
        do = dy.transpose(1, 2)
        out = attention_in.transpose(1, 2)

    if int(head_num) != int(n_q) or n_q % n_kv:
        raise ValueError("head_num must match query heads and N1 must be divisible by N2")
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
        mask = ~keep.view(1, 1, s_q, s_kv)
    else:
        mask = None

    stats_max = softmax_max[..., 0].float()
    stats_sum = softmax_sum[..., 0].float()
    probs = torch.exp(scores - stats_max.unsqueeze(-1)) / stats_sum.unsqueeze(-1).clamp_min(1e-12)
    if mask is not None:
        probs = probs.masked_fill(mask, 0)

    delta = (do.float() * out.float()).sum(dim=-1, keepdim=True)
    dp = torch.matmul(do.float(), v_f.transpose(-1, -2))
    ds = (probs * (dp - delta)).to(q.dtype).float()
    probs_io = probs.to(q.dtype).float()

    dq = float(scale_value) * torch.matmul(ds, k_f)
    dv = torch.matmul(probs_io.transpose(-1, -2), do.float())
    dk = float(scale_value) * torch.matmul(ds.transpose(-1, -2), q.float())
    dk = _reduce_gqa(dk, n_kv, group)
    dv = _reduce_gqa(dv, n_kv, group)

    if layout == 1:
        dq = dq.transpose(1, 2).contiguous()
        dk = dk.transpose(1, 2).contiguous()
        dv = dv.transpose(1, 2).contiguous()
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)
