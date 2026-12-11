from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    residual: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Depthwise causal convolution over ``[batch, time, channels]``; forward only.

    ``weight`` is ``[channels, width]``. ``initial_state`` is ``[batch, channels, width]``
    where slot 0 is padding and slots ``1..width-1`` hold the tokens before ``x``.
    The output is contiguous with the input shape and dtype.
    """
    if x.ndim != 3 or weight.ndim != 2 or x.shape[-1] != weight.shape[0]:
        raise ValueError("x must be [batch, time, channels] and weight must be [channels, width]")
    if weight.shape[1] < 1:
        raise ValueError("convolution width must be positive")
    if activation not in (None, "silu", "swish"):
        raise ValueError("activation must be None, 'silu', or 'swish'")
    if bias is not None and bias.shape != (x.shape[-1],):
        raise ValueError("bias must have shape [channels]")
    if residual is not None and residual.shape != x.shape:
        raise ValueError("residual must have the same shape as x")
    if cu_seqlens is not None and (cu_seqlens.ndim != 1 or x.shape[0] != 1):
        raise ValueError("varlen inputs require x [1, tokens, channels] and 1D cu_seqlens")
    batches = x.shape[0] if cu_seqlens is None else cu_seqlens.numel() - 1
    if initial_state is not None and initial_state.shape != (batches, x.shape[-1], weight.shape[1]):
        raise ValueError("initial_state must have shape [batch, channels, width]")
    _require_inference("causal_conv1d_fwd", x, weight, bias, residual, initial_state)
    forward, _ = load_impl("causal_conv1d_fwd", implementation)
    return forward(x, weight, bias, residual, initial_state, activation, cu_seqlens)
