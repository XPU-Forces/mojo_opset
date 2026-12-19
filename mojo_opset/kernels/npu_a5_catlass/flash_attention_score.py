"""CATLASS Python ``flash_attention_score`` forward provider wrapper."""

from typing import Optional

import torch

from ._fa_fwd_host import run_forward

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)


@torch.library.custom_op("mojo_npu_catlass_a5::flash_attention_score_fwd", mutates_args=())
def flash_attention_score_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    atten_mask: Optional[torch.Tensor],
    scale_value: float,
    head_num: int,
    input_layout: int,
    sparse_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if atten_mask is not None:
        raise ValueError("flash_attention_score does not accept atten_mask; only sparse_mode 0/3 is supported")
    if input_layout not in (0, 3):
        raise ValueError(f"input_layout must be BNSD (0) or BSND (3), got {input_layout}")
    if sparse_mode not in (0, 3):
        raise ValueError(f"sparse_mode must be 0 or 3, got {sparse_mode}")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key and value must be rank-4 tensors")
    if query.dtype not in _SUPPORTED_DTYPES or key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("query, key and value must share float16 or bfloat16 dtype")
    if query.device.type != "npu" or key.device != query.device or value.device != query.device:
        raise ValueError("CATLASS Python flash_attention_score requires matching NPU tensors")
    if any(size == 0 for size in (*query.shape, *key.shape, *value.shape)):
        raise ValueError("flash_attention_score does not support empty dimensions")
    if key.shape != value.shape:
        raise ValueError("key and value must have identical shapes")
    if query.shape[-1] != key.shape[-1] or query.shape[-1] > 128:
        raise ValueError("head_dim must match and be at most 128")
    if head_num <= 0:
        raise ValueError("head_num must be positive")

    return run_forward(query, key, value, float(scale_value), int(head_num), int(input_layout), int(sparse_mode))


@flash_attention_score_fwd.register_fake
def _flash_attention_score_fwd_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    atten_mask: Optional[torch.Tensor],
    scale_value: float,
    head_num: int,
    input_layout: int,
    sparse_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = int(query.shape[0])
    seq_len = int(query.shape[1] if input_layout == 3 else query.shape[2])
    stats = torch.empty((batch, int(head_num), seq_len, 8), dtype=torch.float32, device=query.device)
    return torch.empty_like(query), stats, torch.empty_like(stats)
