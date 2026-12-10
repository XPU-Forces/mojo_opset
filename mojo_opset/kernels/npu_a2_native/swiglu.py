"""Queue-submitted SwiGLU with FP32 scaling and input-dtype outputs."""

import torch

from ._extension import define
from ._extension import register_lazy

define("swiglu_fwd(Tensor a, Tensor b, Tensor? scales=None) -> Tensor")
define("swiglu_bwd(Tensor grad, Tensor a, Tensor b, Tensor? scales=None) -> (Tensor, Tensor, Tensor?)")


@torch.library.register_fake("mojo_npu_native_a2::swiglu_fwd")
def _fake_fwd(a, b, scales=None):
    return torch.empty_like(a, memory_format=torch.contiguous_format)


@torch.library.register_fake("mojo_npu_native_a2::swiglu_bwd")
def _fake_bwd(grad, a, b, scales=None):
    return (
        torch.empty_like(a, memory_format=torch.contiguous_format),
        torch.empty_like(b, memory_format=torch.contiguous_format),
        None if scales is None else torch.empty_like(scales, memory_format=torch.contiguous_format),
    )


swiglu_fwd = register_lazy("swiglu_fwd")
swiglu_bwd = register_lazy("swiglu_bwd")
