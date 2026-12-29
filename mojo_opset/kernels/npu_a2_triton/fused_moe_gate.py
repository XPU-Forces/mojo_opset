# SPDX-License-Identifier: Apache-2.0
"""Triton-Ascend fused MoE gate for Ascend 910B3.

``linear`` runs on the Cube and the sigmoid/bias top-k router on the Vector
cores; see ``mojo_opset.kernels._fused_moe_gate`` for the shared driver.
"""

import torch

from mojo_opset.kernels._fused_moe_gate import run_fused_moe_gate

from ._fused_sigmoid_topk_bias import fused_sigmoid_topk_bias_impl


@torch.library.custom_op("mojo_npu_triton_a2::fused_moe_gate_fwd", mutates_args=())
def fused_moe_gate_fwd(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.npu.device(hidden_states.device):
        return run_fused_moe_gate(
            fused_sigmoid_topk_bias_impl,
            hidden_states,
            weight,
            correction_bias,
            top_k,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
        )


@fused_moe_gate_fwd.register_fake
def _fused_moe_gate_fwd_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = (*hidden_states.shape[:-1], top_k)
    return (
        torch.empty(out_shape, dtype=torch.int64, device=hidden_states.device),
        torch.empty(out_shape, dtype=hidden_states.dtype, device=hidden_states.device),
    )
