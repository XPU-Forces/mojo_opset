"""Batch-invariant mean over one inner axis of a 3-D tensor."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def reduce_mean(x: torch.Tensor, axis: int, *, implementation: Optional[str] = None) -> torch.Tensor:
    """Return the mean of ``x`` along ``axis`` with the batch axis preserved; forward-only.

    ``x`` must be ``[batch, m, n]`` and ``axis`` must be 1 or 2. The result
    matches ``torch.mean(x, dim=axis)`` in shape and dtype. The CATLASS
    implementation produces each output element from a single row (``axis=2``)
    or a single batch element (``axis=1``) with a fixed reduction order, so the
    result does not depend on how the data is grouped into batches. That
    implementation additionally requires ``n <= 16384`` when ``axis=2``.
    """

    if x.ndim != 3:
        raise ValueError(f"reduce_mean requires a rank-3 [batch, m, n] input, got rank {x.ndim}.")
    if not isinstance(axis, int) or isinstance(axis, bool):
        raise TypeError(f"reduce_mean requires an integer axis, got {type(axis).__name__}.")
    if axis not in (1, 2):
        raise ValueError(f"reduce_mean supports axis 1 or 2 (the batch axis is never reduced), got {axis}.")
    if any(int(dim) <= 0 for dim in x.shape):
        raise ValueError(f"reduce_mean requires every dimension of x to be non-empty, got {tuple(x.shape)}.")
    _require_inference("reduce_mean", x)
    forward, _ = load_impl("reduce_mean", implementation)
    return forward(x, axis)
