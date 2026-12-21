from typing import Optional, Union

import torch

from torch.autograd.function import once_differentiable

from ._dispatch import load_impl


def _normalize_rope_tables(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if isinstance(unsqueeze_dim, bool):
        raise TypeError("unsqueeze_dim must be an integer dimension, not a bool layout flag.")
    if q.ndim == 3 and cos.ndim == 3:
        if cos.shape[0] != 1 or sin.shape[0] != 1:
            raise ValueError(
                f"3D RoPE input with 3D cos/sin requires leading batch size 1, got {tuple(cos.shape)} and {tuple(sin.shape)}."
            )
        if unsqueeze_dim in (0, -3):
            eff_unsqueeze = 0
        elif unsqueeze_dim in (1, 2, -2):
            eff_unsqueeze = 1
        else:
            raise ValueError(
                f"unsqueeze_dim must be 0/-3 (head-first) or 1/2/-2 (sequence-first) for 3D input with 3D cos/sin, got {unsqueeze_dim}."
            )
        return cos.squeeze(0), sin.squeeze(0), eff_unsqueeze
    return cos, sin, unsqueeze_dim


class RoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, unsqueeze_dim, inverse, implementation):
        forward, backward = load_impl("rope", implementation, require_backward=True)
        if inverse and not getattr(forward, "supports_single_and_inverse", False):
            raise NotImplementedError("RoPE inverse=True is currently supported on A5 Triton and Torch")
        ctx.backward_kernel = backward
        ctx.unsqueeze_dim = unsqueeze_dim
        ctx.inverse = inverse
        ctx.save_for_backward(cos, sin)
        if inverse:
            return forward(q, k, cos, sin, unsqueeze_dim, True)
        return forward(q, k, cos, sin, unsqueeze_dim)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k):
        cos, sin = ctx.saved_tensors
        gq, gk = grad_q.contiguous(), grad_k.contiguous()
        if ctx.inverse:
            grad_q, grad_k = ctx.backward_kernel(gq, gk, cos, sin, ctx.unsqueeze_dim, True)
        else:
            grad_q, grad_k = ctx.backward_kernel(gq, gk, cos, sin, ctx.unsqueeze_dim)
        return grad_q, grad_k, None, None, None, None, None


class RoPESingleFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, cos, sin, unsqueeze_dim, inverse, implementation):
        forward, backward = load_impl("rope", implementation, require_backward=True)
        if not getattr(forward, "supports_single_and_inverse", False):
            raise NotImplementedError("Single-tensor RoPE (k=None) is currently supported on A5 Triton and Torch")
        ctx.backward_kernel = backward
        ctx.unsqueeze_dim = unsqueeze_dim
        ctx.inverse = inverse
        ctx.save_for_backward(cos, sin)
        return forward(q, None, cos, sin, unsqueeze_dim, inverse)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q):
        cos, sin = ctx.saved_tensors
        grad_q = ctx.backward_kernel(grad_q.contiguous(), None, cos, sin, ctx.unsqueeze_dim, ctx.inverse)
        return grad_q, None, None, None, None, None


def rope(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    unsqueeze_dim: int = 1,
    inverse: bool = False,
    implementation: Optional[str] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Rotate Q/K (or single tensor Q when ``k=None``) using supplied cos/sin.

    Partial RoPE rotates the trailing ``cos.shape[-1]`` channels out-of-place.
    ``inverse=True`` negates ``sin`` in the forward rotation (and transposes its
    Jacobian in backward).
    """
    if not isinstance(inverse, bool):
        raise TypeError("inverse must be a bool.")
    cos, sin, eff_unsqueeze = _normalize_rope_tables(q, cos, sin, unsqueeze_dim)
    if k is None:
        return RoPESingleFunction.apply(q, cos, sin, eff_unsqueeze, inverse, implementation)
    return RoPEFunction.apply(q, k, cos, sin, eff_unsqueeze, inverse, implementation)
