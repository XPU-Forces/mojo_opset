# SPDX-License-Identifier: Apache-2.0
"""Public fused MoE gate for sigmoid routing (Kimi-K3 ``KimiMoEGate``)."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64)


def _check_inputs(hidden_states, weight, correction_bias, top_k):
    for name, tensor in (
        ("hidden_states", hidden_states),
        ("weight", weight),
        ("correction_bias", correction_bias),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
    if hidden_states.ndim < 1:
        raise ValueError("hidden_states must have at least one dimension")
    if weight.ndim != 2:
        raise ValueError("weight must be a 2D [num_experts, hidden_size] tensor")
    if hidden_states.shape[-1] != weight.shape[1]:
        raise ValueError(
            "hidden_states and weight disagree on hidden_size: "
            f"{hidden_states.shape[-1]} vs {weight.shape[1]}"
        )
    if hidden_states.shape[-1] == 0:
        # A zero-width hidden axis produces no logits, and the Triton providers
        # cannot even flatten it (``reshape(-1, 0)`` is ambiguous).
        raise ValueError("hidden_states must have a non-empty hidden_size")
    if hidden_states.dtype != weight.dtype:
        raise ValueError("hidden_states and weight must share a dtype")
    if hidden_states.device != weight.device or hidden_states.device != correction_bias.device:
        raise ValueError("hidden_states, weight and correction_bias must be on the same device")
    if correction_bias.ndim != 1:
        raise ValueError("correction_bias must be a 1D [num_experts] tensor")
    if correction_bias.numel() != weight.shape[0]:
        raise ValueError("correction_bias must hold one entry per expert")
    if not correction_bias.is_floating_point():
        raise ValueError("correction_bias must be a floating-point tensor")
    if hidden_states.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"fused_moe_gate does not support {hidden_states.dtype}; "
            "use float32, bfloat16, float16 or float64"
        )
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an int")
    if not 1 <= top_k <= weight.shape[0]:
        raise ValueError(
            f"top_k must be in [1, num_experts={weight.shape[0]}], got {top_k}"
        )


def fused_moe_gate(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    implementation: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full Kimi-K3 MoE gate: ``linear`` + ``sigmoid`` + bias-corrected top-k.

    ``logits = hidden_states @ weight.T`` is accumulated in fp32 and scored with
    ``sigmoid``; experts are ranked by ``scores + correction_bias`` while the
    returned weights are the *unbiased* scores at the selected indices.  With
    ``top_k > 1`` and ``renormalize`` the weights sum to one, then they are
    multiplied by ``routed_scaling_factor``.

    ``hidden_states`` is ``[..., hidden_size]``, ``weight`` is
    ``[num_experts, hidden_size]`` and ``correction_bias`` is a floating-point
    ``[num_experts]``.  Returns ``(topk_idx, topk_weight)`` of shape
    ``[..., top_k]``; the indices are int64 and the weights keep the input
    dtype.  The Triton providers accept float32/bfloat16/float16; float64 only
    runs on the ``torch`` reference.
    """
    _check_inputs(hidden_states, weight, correction_bias, top_k)
    _require_inference("fused_moe_gate", hidden_states, weight, correction_bias)
    forward, _ = load_impl("fused_moe_gate", implementation)
    return forward(
        hidden_states,
        weight,
        correction_bias,
        top_k,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
    )
