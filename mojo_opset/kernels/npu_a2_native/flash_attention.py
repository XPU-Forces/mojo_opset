"""Deterministic packed A2 FA with an FP32 backward cache."""

import torch

from ._extension import define
from ._extension import register_lazy

define(
    "flash_attention_fwd(Tensor q, Tensor k, Tensor v, Tensor cu_q_lens, Tensor cu_k_lens, "
    "SymInt max_q_len, SymInt max_k_len, float softmax_scale, bool causal) -> (Tensor, Tensor, Tensor, Tensor)"
)
define(
    "flash_attention_bwd(Tensor grad, Tensor q, Tensor k, Tensor v, Tensor output, "
    "Tensor softmax_max, Tensor softmax_sum, Tensor cu_q_lens, Tensor cu_k_lens, "
    "float softmax_scale, bool causal) -> (Tensor, Tensor, Tensor)"
)


@torch.library.register_fake("mojo_npu_native_a2::flash_attention_fwd")
def _forward_fake(q, k, v, cu_q_lens, cu_k_lens, max_q_len, max_k_len, softmax_scale, causal):
    stats = (q.shape[0], q.shape[1], 8)
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(q, dtype=torch.float32, memory_format=torch.contiguous_format),
        q.new_empty(stats, dtype=torch.float32),
        q.new_empty(stats, dtype=torch.float32),
    )


@torch.library.register_fake("mojo_npu_native_a2::flash_attention_bwd")
def _backward_fake(grad, q, k, v, output, softmax_max, softmax_sum, cu_q_lens, cu_k_lens, softmax_scale, causal):
    return tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in (q, k, v))


_forward = register_lazy("flash_attention_fwd")
_backward = register_lazy("flash_attention_bwd")


def flash_attention_fwd(
    q, k, v, attention_mask, cu_q_lens, cu_k_lens, max_q_len, max_k_len, dropout_p, softmax_scale, causal, deterministic
):
    if dropout_p != 0.0 or attention_mask is not None:
        raise NotImplementedError("native flash_attention requires dropout_p=0 and attention_mask=None")
    # Only deterministic backward is compiled, including for legacy callers
    # passing deterministic=False. No process-wide setting is changed.
    return _forward(q, k, v, cu_q_lens, cu_k_lens, max_q_len, max_k_len, softmax_scale, causal)


def flash_attention_bwd(
    grad,
    q,
    k,
    v,
    attention_mask,
    output,
    softmax_max,
    softmax_sum,
    cu_q_lens,
    cu_k_lens,
    max_q_len,
    max_k_len,
    dropout_p,
    softmax_scale,
    causal,
    deterministic,
):
    return _backward(grad, q, k, v, output, softmax_max, softmax_sum, cu_q_lens, cu_k_lens, softmax_scale, causal)
