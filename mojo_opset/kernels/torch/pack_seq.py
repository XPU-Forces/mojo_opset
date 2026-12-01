"""Torch reference for pack_seq."""

import torch


def pack_seq_fwd(
    x: torch.Tensor,
    lengths: torch.Tensor,
    pad_value: float | int = -float("inf"),
) -> torch.Tensor:
    original_shape = x.shape
    x_2d = x.reshape(original_shape[0], -1) if x.ndim > 2 else x

    lens = lengths.tolist()
    B = len(lens)
    Lmax = max(lens)
    out = torch.full((B, Lmax, x_2d.shape[1]), pad_value, device=x.device, dtype=x.dtype)

    offset = 0
    for b, length in enumerate(lens):
        out[b, :length] = x_2d[offset : offset + length]
        offset += length

    if x.ndim > 2:
        out = out.reshape((B, Lmax) + original_shape[1:])
    return out
