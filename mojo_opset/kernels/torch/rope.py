"""Half-split RoPE with FP32 arithmetic and input-dtype outputs/gradients."""

from typing import Optional, Union

import torch


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _inverse_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x2, -x1), dim=-1)


def _apply_one(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    is_bwd: bool,
    inverse: bool,
) -> torch.Tensor:
    rope_dim = cos.shape[-1]
    nope_dim = x.shape[-1] - rope_dim
    x_nope, x_rope = torch.split(x, [nope_dim, rope_dim], dim=-1) if nope_dim else (None, x)
    x_rope_float = x_rope.float()
    sin_eff = -sin.float() if inverse else sin.float()
    if is_bwd:
        rotated = x_rope_float * cos.float() + _inverse_rotate_half(x_rope_float * sin_eff)
    else:
        rotated = x_rope_float * cos.float() + _rotate_half(x_rope_float) * sin_eff
    rotated = rotated.to(x.dtype)
    return (torch.cat((x_nope, rotated), dim=-1) if x_nope is not None else rotated).contiguous()


def rope_fwd(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int,
    inverse: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_out = _apply_one(q, cos, sin, is_bwd=False, inverse=inverse)
    if k is None:
        return q_out
    return q_out, _apply_one(k, cos, sin, is_bwd=False, inverse=inverse)


rope_fwd.supports_single_and_inverse = True


def rope_bwd(
    grad_q: torch.Tensor,
    grad_k: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int,
    inverse: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    dq = _apply_one(grad_q, cos, sin, is_bwd=True, inverse=inverse)
    if grad_k is None:
        return dq
    return dq, _apply_one(grad_k, cos, sin, is_bwd=True, inverse=inverse)
