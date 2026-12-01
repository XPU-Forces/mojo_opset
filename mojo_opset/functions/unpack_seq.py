from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def _check_lengths(lengths: torch.Tensor, device: torch.device) -> None:
    if lengths.ndim != 1:
        raise ValueError("lengths must be 1-D")
    if lengths.numel() == 0:
        raise ValueError("lengths must contain at least one entry")
    if lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("lengths must be int32 or int64")
    if lengths.device != device:
        raise ValueError("lengths must be on the same device as the input")
    if bool((lengths < 0).any().item()):
        raise ValueError("lengths must be non-negative")


def unpack_seq(
    packed_tensor: torch.Tensor,
    lengths: torch.Tensor,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Unpack ``[B, Lmax, ...]`` to ``[N, ...]`` with ``N == lengths.sum()``.

    ``lengths`` is a 1-D integer tensor of ``B`` non-negative sequence lengths,
    each bounded by ``packed_tensor.shape[1]``.  Autograd is unsupported.
    """
    _require_inference("unpack_seq", packed_tensor)
    if packed_tensor.ndim < 3:
        raise ValueError("packed_tensor must be at least 3-D ([B, Lmax, ...])")
    _check_lengths(lengths, packed_tensor.device)
    if packed_tensor.shape[0] != lengths.numel():
        raise ValueError("packed_tensor.shape[0] must equal lengths.numel()")
    if int(lengths.max().item()) > packed_tensor.shape[1]:
        raise ValueError("lengths must not exceed packed_tensor.shape[1] (Lmax)")

    forward, _ = load_impl("unpack_seq", implementation)
    return forward(packed_tensor, lengths)
