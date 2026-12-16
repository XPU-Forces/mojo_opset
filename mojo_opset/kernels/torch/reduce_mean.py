import torch


def reduce_mean_fwd(x: torch.Tensor, axis: int) -> torch.Tensor:
    return torch.mean(x, dim=axis)
