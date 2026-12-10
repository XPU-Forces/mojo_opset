import torch

from ._extension import define
from ._extension import register_lazy

define(
    "varlen_fa_infer(Tensor q, Tensor k, Tensor v, Tensor cu_q_lens, Tensor cu_k_lens, "
    "bool is_causal, float softmax_scale, bool gqa_interleave) -> Tensor"
)


@torch.library.register_fake("mojo_npu_native_a2::varlen_fa_infer")
def _fake(q, k, v, cu_q_lens, cu_k_lens, is_causal, softmax_scale, gqa_interleave):
    return torch.empty_like(q)


varlen_fa_infer_fwd = register_lazy("varlen_fa_infer")
