"""Log-softmax over the last dimension with exact provider dispatch."""

from typing import Optional

import torch

from torch.autograd.function import once_differentiable

from ._dispatch import load_impl


class LogSoftmaxFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, implementation):
        forward, backward = load_impl("log_softmax", implementation, require_backward=True)
        output = forward(x)
        ctx.backward_kernel = backward
        # The kernel backward consumes the saved output: dx = g - exp(y) * sum(g).
        ctx.save_for_backward(output)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (output,) = ctx.saved_tensors
        return ctx.backward_kernel(output, grad_output), None


def log_softmax(x: torch.Tensor, dim: int = -1, *, implementation: Optional[str] = None) -> torch.Tensor:
    """Log-softmax over the last dimension with a training backward pass.

    Only ``dim=-1`` (equivalently ``x.dim() - 1``) is supported; any other
    reduction dimension raises ``ValueError``. The output keeps ``x.dtype`` and
    the input gradient keeps the dtype of ``y``.
    """

    if x.dim() < 1:
        raise ValueError("log_softmax requires at least one dimension.")
    if dim not in (-1, x.dim() - 1):
        raise ValueError(f"log_softmax supports the last dimension only, got dim={dim} for a {x.dim()}-D input.")
    if x.shape[-1] == 0:
        raise ValueError("log_softmax requires a non-empty last dimension.")
    return LogSoftmaxFunction.apply(x, implementation)
