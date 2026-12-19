import torch


def log_softmax_fwd(x: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(x, dim=-1)


def log_softmax_bwd(y: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    return grad - torch.exp(y) * grad.sum(dim=-1, keepdim=True)
