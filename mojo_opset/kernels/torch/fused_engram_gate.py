"""FP32 reference math for the fused Engram gate (unfused small operators)."""

from typing import Optional

import torch


def fused_engram_gate_fwd(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor,
    eps: float,
    rotation: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mirror the vLLM-ascend unfused ``engram_gate`` small-operator chain.

    Every statistic is computed in FP32 regardless of the input dtype, and
    the result rounds once to ``hidden``'s dtype, matching the fused
    Triton kernels' contract.
    """
    num_tokens, hc_mult, hidden_size = hidden.shape
    original = hidden.float()
    if rotation is not None:
        original = (original.unflatten(-1, (-1, rotation.shape[0])) @ rotation.float().T).flatten(-2)

    key, value = kv.split([hc_mult * hidden_size, hidden_size], -1)
    key = key.view(num_tokens, hc_mult, hidden_size).float()
    channel_weight = q_weight.float() * k_weight.float()

    rstd = torch.rsqrt(original.square().mean(-1) + eps)
    rstd = rstd * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (original * channel_weight * key).sum(-1) * rstd * hidden_size**-0.5
    magnitude = dot.abs().clamp_min(1e-6).sqrt()
    gate = torch.sigmoid(torch.where(torch.signbit(dot), -magnitude, magnitude))
    gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)

    mixed = hidden.float() + gate.unsqueeze(-1) * value.float().unsqueeze(-2)
    return mixed.to(hidden.dtype)
