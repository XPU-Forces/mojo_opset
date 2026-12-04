"""Top-k router selection for the Qwen3.5 mixture-of-experts block."""

from typing import Optional
from typing import Tuple

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_INT32_INDEX_LIMIT = 4096


def moe_router_topk(
    router_logits: torch.Tensor,
    top_k: int,
    indices_type: torch.dtype = torch.int32,
    *,
    implementation: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select and renormalize the top-k expert probabilities of every row.

    This is the selection stage of the Qwen3.5 ``Qwen3_5MoeTopKRouter`` (the
    routing GEMM stays outside): a row-wise fp32 softmax over the
    ``num_experts`` logits, the ``top_k`` largest probabilities selected with
    their expert indices, the selected probabilities renormalized to sum 1 in
    fp32, and the result cast back to the logits dtype.

    Returns ``(topk_weights, topk_indices)``: float ``[num_tokens, top_k]``
    weights of ``router_logits.dtype`` and int ``[num_tokens, top_k]``
    ``indices_type`` indices, both contiguous.

    Selection order contract: descending value, ascending index. Probability
    ties are common (bf16 logits produce bit-equal fp32 probabilities in every
    row), and ``torch.topk`` leaves their order unspecified and
    machine-dependent; this op defines the order so both implementations agree
    bit-exactly. Against a ``torch.topk``-based reference the selected value
    multiset is identical; only the order (and, when a tie straddles the
    ``top_k`` boundary, the membership) of equal-value experts differs.

    ``router_logits`` is bf16 or fp16 ``[num_tokens, num_experts]`` with unit
    column stride, ``1 <= num_experts <= 4096``; rows may be strided.
    ``top_k`` is an int in ``[1, num_experts]``. Non-finite logits are outside
    the contract (an isfinite sweep would double the traffic, and a row of
    non-finite logits is unusable downstream in any case). Autograd is
    unsupported.
    """
    _require_inference("moe_router_topk", router_logits)
    if router_logits.ndim != 2 or router_logits.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("router_logits must be a bf16/fp16 [num_tokens, num_experts] tensor")
    if router_logits.stride(1) != 1:
        raise ValueError("router_logits must have unit column stride")
    num_experts = router_logits.shape[1]
    if not 1 <= num_experts <= _INT32_INDEX_LIMIT:
        raise ValueError(f"num_experts must lie in [1, {_INT32_INDEX_LIMIT}]")
    if not isinstance(top_k, int) or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be an int in [1, num_experts]")
    if indices_type not in (torch.int32, torch.int64):
        raise ValueError("indices_type must be torch.int32 or torch.int64")
    forward, _ = load_impl("moe_router_topk", implementation)
    return forward(router_logits, top_k, indices_type)
