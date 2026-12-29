# SPDX-License-Identifier: Apache-2.0
"""Eager reference for the fused MoE gate."""

import torch


def fused_moe_gate_fwd(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference full gate: fp32 main path (fp64 in, fp64 out), weights cast back."""
    out_dtype = hidden_states.dtype
    work = torch.float64 if out_dtype == torch.float64 else torch.float32
    logits = torch.nn.functional.linear(
        hidden_states.to(work), weight.to(work), None,
    )
    scores = torch.sigmoid(logits)
    scores_for_choice = scores + correction_bias.to(work)
    topk_idx = torch.topk(scores_for_choice, k=top_k, dim=-1, sorted=True).indices
    topk_weight = torch.gather(scores, -1, topk_idx)
    if top_k > 1 and renormalize:
        topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weight = topk_weight * routed_scaling_factor
    return topk_idx, topk_weight.to(out_dtype)
