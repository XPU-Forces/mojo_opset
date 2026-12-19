"""CATLASS Python ``flash_attention_score_grad`` provider wrapper."""

from typing import Optional

import torch

from ._fa_bwd_host import run_backward

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)


@torch.library.custom_op("mojo_npu_catlass_a5::flash_attention_score_grad_fwd", mutates_args=())
def flash_attention_score_grad_fwd(
    dy: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_in: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    scale_value: float,
    head_num: int,
    input_layout: int,
    sparse_mode: int,
    keep_prob: float,
    atten_mask: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if input_layout not in (0, 1):
        raise ValueError(f"input_layout must be BNSD (0) or BSND (1), got {input_layout}")
    if sparse_mode not in (0, 3):
        raise ValueError(f"sparse_mode must be 0 or 3, got {sparse_mode}")
    if float(keep_prob) != 1.0:
        raise ValueError("keep_prob must be 1.0")
    if atten_mask is not None and (
        tuple(atten_mask.shape) != (2048, 2048) or atten_mask.dtype not in (torch.bool, torch.uint8)
    ):
        raise ValueError("sparse_mode=3 requires a 2048 x 2048 bool or uint8 causal mask")
    if query.ndim != 4 or any(t.ndim != 4 for t in (key, value, dy, attention_in)):
        raise ValueError("query, key, value, dy and attention_in must be rank-4 tensors")
    if query.dtype not in _SUPPORTED_DTYPES or any(t.dtype != query.dtype for t in (key, value, dy, attention_in)):
        raise ValueError("all attention tensors must share float16 or bfloat16 dtype")
    if query.device.type != "npu" or any(t.device != query.device for t in (key, value, dy, attention_in)):
        raise ValueError("CATLASS Python flash_attention_score_grad requires matching NPU tensors")
    if softmax_max.dtype != torch.float32 or softmax_sum.dtype != torch.float32:
        raise ValueError("softmax_max and softmax_sum must be float32")
    if softmax_max.device != query.device or softmax_sum.device != query.device:
        raise ValueError("softmax_max and softmax_sum must be on the query device")
    if any(size == 0 for size in (*query.shape, *key.shape)):
        raise ValueError("flash_attention_score_grad does not support empty dimensions")
    if dy.shape != query.shape or attention_in.shape != query.shape or key.shape != value.shape:
        raise ValueError("dy/attention_in must match query and value must match key")
    if key.shape[0] != query.shape[0] or key.shape[-1] != query.shape[-1]:
        raise ValueError("query and key must share batch size and head_dim")
    head_dim = int(query.shape[-1])
    if head_dim % 16:
        raise ValueError(f"head_dim must be a multiple of 16, got {head_dim}")
    if head_dim > 128:
        raise ValueError(f"head_dim must be at most 128, got {head_dim}")
    if int(head_num) <= 0:
        raise ValueError("head_num must be positive")
    expected_stats_shape = (
        int(query.shape[0]),
        int(query.shape[1] if input_layout == 0 else query.shape[2]),
        int(query.shape[2] if input_layout == 0 else query.shape[1]),
        8,
    )
    if tuple(softmax_max.shape) != expected_stats_shape or tuple(softmax_sum.shape) != expected_stats_shape:
        raise ValueError(f"softmax_max and softmax_sum must have shape {expected_stats_shape}")

    return run_backward(
        query,
        key,
        value,
        dy,
        softmax_max,
        softmax_sum,
        attention_in,
        float(scale_value),
        float(keep_prob),
        int(input_layout),
        int(sparse_mode),
    )


@flash_attention_score_grad_fwd.register_fake
def _flash_attention_score_grad_fwd_fake(
    dy: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_in: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    scale_value: float,
    head_num: int,
    input_layout: int,
    sparse_mode: int,
    keep_prob: float,
    atten_mask: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)
