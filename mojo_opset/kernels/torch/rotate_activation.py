"""The original NPU Indexer used this device-independent Torch Hadamard formula."""

import torch


def rotate_activation_fwd(x):
    dim = x.shape[-1]
    padded_dim = 1 << (dim - 1).bit_length()
    rows = x.reshape(-1, dim)
    if dim != padded_dim:
        rows = torch.nn.functional.pad(rows, (0, padded_dim - dim))
    compute_dtype = torch.promote_types(x.dtype, torch.float32)
    hadamard = x.new_ones((1, 1), dtype=compute_dtype)
    for _ in range(padded_dim.bit_length() - 1):
        hadamard = torch.cat((torch.cat((hadamard, hadamard), 1), torch.cat((hadamard, -hadamard), 1)), 0)
    output = (torch.nn.functional.linear(rows.to(compute_dtype), hadamard).to(x.dtype) * dim**-0.5).to(x.dtype)
    return output[..., :dim].reshape(x.shape)
