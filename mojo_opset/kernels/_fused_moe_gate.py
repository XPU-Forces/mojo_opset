# SPDX-License-Identifier: Apache-2.0
"""Shared driver for the NPU ``fused_moe_gate`` providers.

The public operator is the whole Kimi-K3 gate:

1. ``logits = hidden_states @ weight.T`` with an fp32 accumulator,
2. ``scores = sigmoid(logits)`` (fp32),
3. rank by ``scores + correction_bias`` and keep ``top_k``,
4. gather the *unbiased* ``scores``, renormalize and apply the scaling factor,
5. cast the returned weights back to the input dtype and the leading shape.

Two providers share this module: the router kernel lives in each provider's
private ``_fused_sigmoid_topk_bias`` module, while the linear is the shared
persistent cube GEMM in ``_moe_gate_linear``.  ``router_impl`` is injected so
this module stays provider-agnostic.

The two stages run back to back on the current stream.  Splitting them into
chunks on separate streams was measured earlier, but it makes the router read
the fp32 logits buffer across a stream boundary; on this runtime the second
call in a process then observes partially written logits.  Keeping the gate on
one stream is both correct and simpler, and the Cube GEMM dominates the
runtime at every Kimi-K3 token count anyway.
"""

from typing import Callable

import torch

from ._moe_gate_linear import moe_gate_linear

_TORCH_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _linear(hidden2d: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    """Write ``hidden2d @ weight.T`` into the fp32 ``out`` tile in place."""
    if hidden2d.dtype in (torch.bfloat16, torch.float16):
        moe_gate_linear(hidden2d, weight, out)
        return
    # fp32 operands are not a native Cube dtype; the vendor GEMM is faster than
    # a Triton dot with fp32 inputs and is used as the fallback.
    out.copy_(torch.nn.functional.linear(hidden2d, weight))


def run_fused_moe_gate(
    router_impl: Callable,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run linear + sigmoid + bias top-k and restore the caller's shape."""
    out_dtype = hidden_states.dtype
    if out_dtype not in _TORCH_DTYPES:
        raise TypeError(
            "fused_moe_gate Triton providers support float32/bfloat16/float16, "
            f"got {out_dtype}"
        )

    shape = hidden_states.shape
    hidden_size = shape[-1]
    num_experts = weight.shape[0]
    hidden2d = hidden_states.reshape(-1, hidden_size)
    if not hidden2d.is_contiguous():
        hidden2d = hidden2d.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    num_tokens = hidden2d.shape[0]
    out_shape = (*shape[:-1], top_k)
    logits = torch.empty(
        (num_tokens, num_experts), dtype=torch.float32, device=hidden_states.device
    )
    if num_tokens == 0:
        return (
            torch.empty(out_shape, dtype=torch.int64, device=hidden_states.device),
            torch.empty(out_shape, dtype=out_dtype, device=hidden_states.device),
        )

    _linear(hidden2d, weight, logits)
    index, gate_weight = router_impl(
        logits,
        correction_bias,
        top_k,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        out_dtype=out_dtype,
    )
    return index.reshape(out_shape), gate_weight.reshape(out_shape)
