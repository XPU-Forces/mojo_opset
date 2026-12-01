"""Torch reference for unpack_seq."""

import torch


def unpack_seq_fwd(
    packed_tensor: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    original_shape = packed_tensor.shape
    if packed_tensor.ndim > 3:
        packed_2d = packed_tensor.reshape(original_shape[0], original_shape[1], -1)
    else:
        packed_2d = packed_tensor

    lens = lengths.tolist()
    N = int(sum(lens))
    out = torch.empty((N, packed_2d.shape[2]), device=packed_tensor.device, dtype=packed_tensor.dtype)

    offset = 0
    for b, length in enumerate(lens):
        out[offset : offset + length] = packed_2d[b, :length]
        offset += length

    if packed_tensor.ndim > 3:
        out = out.reshape((N,) + original_shape[2:])
    return out
