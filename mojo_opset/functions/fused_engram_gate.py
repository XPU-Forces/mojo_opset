"""Fused Engram n-gram gate: RMS/dot gating with residual value injection."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _check_tensor(name, tensor, dtype_ok=True):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if dtype_ok and tensor.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"{name} must be FP16, BF16 or FP32, got {tensor.dtype}")


def fused_engram_gate(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor,
    eps: float,
    rotation: Optional[torch.Tensor] = None,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Fuse the DeepSeek V4.1 post-wkv Engram gate and residual injection.

    ``hidden`` is ``[num_tokens, hc_mult, hidden_size]`` (mHC residual
    streams) and ``kv`` is the wkv projection ``[num_tokens,
    (hc_mult + 1) * hidden_size]``: the first ``hc_mult * hidden_size``
    channels are per-branch keys and the last ``hidden_size`` channels are
    the shared value. ``q_weight``/``k_weight`` are ``[hc_mult,
    hidden_size]``. In FP32 the output is::

        dot[t, m] = sum_d original[t, m, d] * (q[m, d] * k[m, d]) * key[t, m, d]
                    * rsqrt(mean(original[t, m]^2) + eps)
                    * rsqrt(mean(key[t, m]^2) + eps) / sqrt(hidden_size)
        gate[t, m] = sigmoid(copysign(sqrt(clamp(|dot|, 1e-6)), dot))
        out[t, m]  = hidden[t, m] + gate[t, m] * value[t]          (masked tokens)
        out[t, m]  = hidden[t, m]                                  (masked-out tokens)

    ``token_mask`` is a ``[num_tokens]`` boolean tensor; masked-out tokens
    keep ``hidden`` bit-exactly (V4.1 excludes image tokens from the n-gram
    branch). ``rotation`` optionally restores the original hidden basis of
    rotated checkpoints: a square ``[block, block]`` QuaRot diagonal block
    with ``hidden_size % block == 0``. The gate statistics read the
    inverse-rotated hidden while the residual keeps the rotated basis; the
    value projection already includes the forward rotation. With
    ``rotation=None`` (native A5 checkpoints) the gate reads ``hidden``
    directly. The output is a contiguous tensor with ``hidden``'s dtype.
    Inference only; there is no backward.
    """

    _require_inference("fused_engram_gate", hidden, kv, q_weight, k_weight, token_mask, rotation)
    _check_tensor("hidden", hidden)
    _check_tensor("kv", kv)
    _check_tensor("q_weight", q_weight)
    _check_tensor("k_weight", k_weight)
    if not isinstance(token_mask, torch.Tensor):
        raise TypeError(f"token_mask must be a torch.Tensor, got {type(token_mask)}")
    if token_mask.dtype != torch.bool:
        raise TypeError(f"token_mask must be bool, got {token_mask.dtype}")

    if hidden.ndim != 3:
        raise ValueError(f"hidden must be [num_tokens, hc_mult, hidden_size], got {tuple(hidden.shape)}")
    num_tokens, hc_mult, hidden_size = hidden.shape
    if kv.ndim != 2 or tuple(kv.shape) != (num_tokens, (hc_mult + 1) * hidden_size):
        raise ValueError(
            f"kv shape {tuple(kv.shape)} must be {(num_tokens, (hc_mult + 1) * hidden_size)} "
            "([num_tokens, (hc_mult + 1) * hidden_size])"
        )
    for name, tensor in (("q_weight", q_weight), ("k_weight", k_weight)):
        if tensor.ndim != 2 or tuple(tensor.shape) != (hc_mult, hidden_size):
            raise ValueError(f"{name} shape {tuple(tensor.shape)} must be {(hc_mult, hidden_size)}")
    if tuple(token_mask.shape) != (num_tokens,):
        raise ValueError(f"token_mask shape {tuple(token_mask.shape)} must be {(num_tokens,)}")
    if token_mask.device != hidden.device:
        raise ValueError("token_mask must be on the hidden device")
    for name, tensor in (("kv", kv), ("q_weight", q_weight), ("k_weight", k_weight), ("rotation", rotation)):
        if tensor is not None and tensor.device != hidden.device:
            raise ValueError(f"{name} must be on the hidden device")

    try:
        eps = float(eps)
    except (TypeError, ValueError):
        raise TypeError(f"eps must be a real number, got {eps!r}") from None
    if not eps > 0 or eps != eps:
        raise ValueError(f"eps must be a positive finite number, got {eps}")

    if rotation is not None:
        _check_tensor("rotation", rotation)
        if rotation.ndim != 2 or rotation.shape[0] != rotation.shape[1]:
            raise ValueError(f"rotation must be a square [block, block] matrix, got {tuple(rotation.shape)}")
        if rotation.numel() == 0 or hidden_size % rotation.shape[0]:
            raise ValueError(
                f"rotation block {0 if rotation.numel() == 0 else rotation.shape[0]} must divide "
                f"hidden_size {hidden_size}"
            )

    forward, _ = load_impl("fused_engram_gate", implementation)
    return forward(hidden, kv, q_weight, k_weight, token_mask, eps, rotation)
