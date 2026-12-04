"""Hash-based MoE gating."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def moe_gating_top_k_hash(
    x: torch.Tensor,
    k: int,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    routed_scaling_factor: float = 1.0,
    eps: float = 1e-20,
    norm_type: int = 1,
    out_flag: bool = False,
    *,
    implementation: Optional[str] = None,
):
    """Return routed scores, expert ids, and the full norm when requested."""
    _require_inference("moe_gating_top_k_hash", x, input_ids, tid2eid)
    forward, _ = load_impl("moe_gating_top_k_hash", implementation)
    return forward(
        x.contiguous(),
        int(k),
        input_ids.contiguous(),
        tid2eid.contiguous(),
        float(routed_scaling_factor),
        float(eps),
        int(norm_type),
        bool(out_flag),
    )
