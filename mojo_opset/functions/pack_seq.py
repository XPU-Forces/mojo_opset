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


def pack_seq(
    x: torch.Tensor,
    lengths: torch.Tensor,
    pad_value: float | int = -float("inf"),
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Pack ``x`` ``[N, ...]`` into ``[B, Lmax, ...]`` with ``N == lengths.sum()``.

    ``lengths`` is a 1-D integer tensor of ``B`` non-negative sequence lengths.
    Rows past ``lengths[b]`` are filled with ``pad_value`` (default ``-inf``;
    uint8 inputs require an integer pad in ``[0, 255]``).  Autograd is unsupported.
    """
    _require_inference("pack_seq", x)
    if x.ndim < 2:
        raise ValueError("x must be at least 2-D ([N, ...])")
    _check_lengths(lengths, x.device)
    if int(lengths.sum().item()) != x.shape[0]:
        raise ValueError("lengths.sum() must equal x.shape[0]")
    if x.dtype == torch.uint8 and not (isinstance(pad_value, int) and 0 <= pad_value <= 255):
        raise ValueError("uint8 pack requires an integer pad in [0, 255]")

    forward, _ = load_impl("pack_seq", implementation)
    return forward(x, lengths, pad_value)
