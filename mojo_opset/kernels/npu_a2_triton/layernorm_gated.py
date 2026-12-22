"""Gated LayerNorm / RMSNorm forward (``layer_norm_gated``) for Ascend A2/A3.

Tiling constants come from the detected platform (UB capacity and vector core
count), so this binding shares one implementation with the A5 one. The kernel is
exposed to torch.compile through a ``torch.library.custom_op``; the eager path
stays a plain call so an explicit ``out`` keeps its identity.
"""

from typing import Optional

import torch

from mojo_opset.kernels._layernorm_gated_impl import layer_norm_gated_fwd as _impl
from mojo_opset.kernels._layernorm_gated_impl import layer_norm_gated_tensors

__all__ = ["layer_norm_gated_fwd"]

_NAMESPACE = "mojo_npu_triton_a2"


@torch.library.custom_op(f"{_NAMESPACE}::layer_norm_gated", mutates_args=())
def _layer_norm_gated_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    eps: float,
    z: Optional[torch.Tensor],
    group_size: Optional[int],
    norm_before_gate: bool,
    is_rms_norm: bool,
    activation: str,
    quant_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return layer_norm_gated_tensors(
        x,
        weight,
        bias,
        eps,
        z=z,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
        activation=activation,
        quant_heads=quant_heads,
    )


@_layer_norm_gated_op.register_fake
def _layer_norm_gated_fake(x, weight, bias, eps, z, group_size, norm_before_gate, is_rms_norm, activation, quant_heads):
    del weight, bias, eps, z, norm_before_gate, activation
    rows, width = x.shape[-2], x.shape[-1]
    groups = 1 if group_size in (None, 0) else width // group_size
    stats_count = groups * rows
    if quant_heads:
        y = torch.empty((0,), dtype=x.dtype, device=x.device)
        quant = torch.empty(
            (rows // quant_heads, quant_heads * width), dtype=torch.float8_e4m3fn, device=x.device
        )
        scale = torch.empty((rows // quant_heads, 1), dtype=torch.float32, device=x.device)
    else:
        y = torch.empty_like(x)
        quant = torch.empty((0,), dtype=torch.float8_e4m3fn, device=x.device)
        scale = torch.empty((0,), dtype=torch.float32, device=x.device)
    mean = (
        torch.empty((0,), dtype=torch.float32, device=x.device)
        if is_rms_norm
        else torch.empty((stats_count,), dtype=torch.float32, device=x.device)
    )
    rstd = torch.empty((stats_count,), dtype=torch.float32, device=x.device)
    return y, mean, rstd, quant, scale


def layer_norm_gated_fwd(
    x,
    weight,
    bias,
    eps,
    z=None,
    out=None,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation="swish",
    quant_heads=0,
):
    """Forward of the gated normalization; mirrors sglang's ``_layer_norm_fwd``."""
    if out is not None:
        # Keep the caller's buffer (and its identity) for the eager ``out=`` path.
        return _impl(
            x, weight, bias, eps, z=z, out=out, group_size=group_size,
            norm_before_gate=norm_before_gate, is_rms_norm=is_rms_norm,
            activation=activation, quant_heads=quant_heads,
        )
    if not torch.compiler.is_compiling():
        return _impl(
            x, weight, bias, eps, z=z, out=None, group_size=group_size,
            norm_before_gate=norm_before_gate, is_rms_norm=is_rms_norm,
            activation=activation, quant_heads=quant_heads,
        )
    y, mean, rstd, quant, scale = _layer_norm_gated_op(
        x, weight, bias, float(eps), z, group_size if group_size is not None else 0,
        bool(norm_before_gate), bool(is_rms_norm), activation, int(quant_heads),
    )
    result_mean = None if is_rms_norm else mean
    if quant_heads:
        return (quant, scale), result_mean, rstd
    return y, result_mean, rstd
