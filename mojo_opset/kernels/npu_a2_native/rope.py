"""Standalone AscendC RoPE; extension launchers submit through the NPU queue."""

import torch

from ._extension import define
from ._extension import register_lazy

define("rope_fwd(Tensor q, Tensor k, Tensor cos, Tensor sin, int unsqueeze_dim) -> (Tensor, Tensor)")
define("rope_bwd(Tensor q, Tensor k, Tensor cos, Tensor sin, int unsqueeze_dim) -> (Tensor, Tensor)")


@torch.library.register_fake("mojo_npu_native_a2::rope_fwd")
def _fake_fwd(q, k, cos, sin, unsqueeze_dim):
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
    )


@torch.library.register_fake("mojo_npu_native_a2::rope_bwd")
def _fake_bwd(q, k, cos, sin, unsqueeze_dim):
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
    )


rope_fwd = register_lazy("rope_fwd")
rope_bwd = register_lazy("rope_bwd")
