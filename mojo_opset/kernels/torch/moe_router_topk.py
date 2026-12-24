"""Eager reference for the Qwen3.5 MoE router top-k selection."""

import torch


def moe_router_topk_fwd(router_logits: torch.Tensor, top_k: int, indices_type: torch.dtype):
    probs = torch.nn.functional.softmax(router_logits, dtype=torch.float32, dim=-1)
    sorted_vals, order = torch.sort(probs, dim=-1, descending=True, stable=True)
    vals = sorted_vals[:, :top_k]
    idx = order[:, :top_k]
    vals = vals / vals.sum(dim=-1, keepdim=True)
    return vals.to(router_logits.dtype), idx.to(indices_type)
