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

    Row-wise fp32 softmax over the ``num_experts`` logits, the ``top_k`` largest
    probabilities selected with their expert indices, the selected probabilities
    renormalized to sum 1 in fp32, cast back to the logits dtype. Returns
    ``(topk_weights, topk_indices)``: float ``[num_tokens, top_k]`` weights of
    ``router_logits.dtype`` and int ``[num_tokens, top_k]`` ``indices_type``
    indices, both contiguous.

    Selection order contract: descending value, ascending index. Equal probabilities
    are ordered by index, so the selection can differ from ``torch.topk`` when a tie
    straddles the ``top_k`` boundary.

    ``router_logits`` is bf16 or fp16 ``[num_tokens, num_experts]`` with unit
    column stride, ``1 <= num_experts <= 4096``; rows may be strided. ``top_k``
    is an int in ``[1, num_experts]``. Non-finite logits are outside the
    contract. Autograd is unsupported.
    """
    _require_inference("moe_router_topk", router_logits)
    if router_logits.ndim != 2 or router_logits.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("router_logits must be a bf16/fp16 [num_tokens, num_experts] tensor")
    if router_logits.stride(1) != 1:
        raise ValueError("router_logits must have unit column stride")
    num_experts = router_logits.shape[1]
    if not 1 <= num_experts <= _INT32_INDEX_LIMIT:
        raise ValueError(f"num_experts must lie in [1, {_INT32_INDEX_LIMIT}]")
    # Row offsets are int32 in the kernels; int64 offsets multiply the compile time of the
    # [R, BLOCK_E] tiles by more than two orders of magnitude on this backend.
    if router_logits.shape[0] * router_logits.shape[1] >= 2**31:
        raise ValueError(
            "router_logits must hold at most 2**31 elements: row offsets are int32 in the kernels"
        )
    if not isinstance(top_k, int) or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be an int in [1, num_experts]")
    if indices_type not in (torch.int32, torch.int64):
        raise ValueError("indices_type must be torch.int32 or torch.int64")
    forward, _ = load_impl("moe_router_topk", implementation)
    return forward(router_logits, top_k, indices_type)
