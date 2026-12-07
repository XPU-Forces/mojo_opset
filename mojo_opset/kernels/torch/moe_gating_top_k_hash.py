"""Device-independent hash MoE gating reference."""

import torch


def moe_gating_top_k_hash_fwd(
    x, k, input_ids, tid2eid, routed_scaling_factor, eps, norm_type, out_flag,
):
    logits = x.float()
    if norm_type == 0:
        scores = torch.softmax(logits, dim=-1)
    elif norm_type == 1:
        scores = torch.sigmoid(logits)
    elif norm_type == 2:
        scores = torch.sqrt(torch.log1p(torch.exp(logits)))
    else:
        raise ValueError(f"norm_type={norm_type} must be 0, 1, or 2")

    experts = tid2eid[input_ids.long()]
    selected = torch.gather(scores, 1, experts.long())
    if norm_type != 0:
        selected = selected / (selected.sum(dim=-1, keepdim=True) + eps)
    y = (selected * routed_scaling_factor).to(dtype=x.dtype)
    return y, experts.to(dtype=torch.int32), scores if out_flag else None
