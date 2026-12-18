"""Torch reference for single-token recurrent gated delta rule decode.

Ported from the HuggingFace Transformers Qwen3.5 MoE torch fallback at commit
``ca47a0e1416af281065529bc603231cbe93f8b50`` (``modeling_qwen3_5_moe.py``
L426-L485, L607-L626). The hub kernel decorator is dropped so the reference
always runs the plain torch path, and ``A_log``/``dt_bias`` are explicit inputs
instead of module parameters.

The reference is intentionally independent of the Triton lowering: ``beta`` is
materialized in the ``b`` dtype and ``g`` in FP32, exactly as the upstream
module does, and the state update follows the reference operation order.
"""

import torch
import torch.nn.functional as F


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def _torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    initial_dtype = query.dtype
    sequence_length = key.shape[1]
    decay = g

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)

    query = query / (query.shape[-1] ** 0.5)

    last_recurrent_state = initial_state.to(value)
    core_attn_out = torch.zeros_like(value)

    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        decay_t = decay[:, :, i].exp()[..., None, None]
        last_recurrent_state = last_recurrent_state * decay_t
        beta_t = beta[:, :, i].unsqueeze(-1)
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def recurrent_gated_delta_rule_decode_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode step of the reference recurrence; ``initial_state`` is read only."""
    # Both gate entries are evaluated in the reference dtypes: ``sigmoid`` keeps
    # the ``b`` dtype and the gate is FP32, so the low-precision beta rounding
    # used by the Triton kernel is part of this reference, not of the kernel.
    beta = b.sigmoid()
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)

    num_k_heads = key.shape[2]
    num_v_heads = value.shape[2]
    if num_v_heads // num_k_heads > 1:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    return _torch_recurrent_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=initial_state,
        use_qk_l2norm_in_kernel=True,
    )
