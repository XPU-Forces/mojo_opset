"""``reduce_mean`` compiled from a batch-invariant CATLASS Python kernel."""

import torch

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@torch.library.custom_op("mojo_npu_catlass_a5::reduce_mean_fwd", mutates_args=())
def reduce_mean_fwd(x: torch.Tensor, axis: int) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError("reduce_mean expects x with shape [batch, m, n]")
    if axis not in (1, 2):
        raise ValueError("reduce_mean supports axis 1 or 2; the batch axis is never reduced")
    if any(int(dim) <= 0 for dim in x.shape):
        raise ValueError("reduce_mean requires every dimension of x to be non-empty")
    if x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError("reduce_mean supports float16, bfloat16 and float32")

    from ._reduce_mean_host import run

    return run(x, int(axis))


@reduce_mean_fwd.register_fake
def _reduce_mean_fwd_fake(x: torch.Tensor, axis: int) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError("reduce_mean expects x with shape [batch, m, n]")
    if axis not in (1, 2):
        raise ValueError("reduce_mean supports axis 1 or 2; the batch axis is never reduced")
    reduced = x.shape[2] if axis == 1 else x.shape[1]
    return torch.empty(x.shape[0], reduced, dtype=x.dtype, device=x.device)
