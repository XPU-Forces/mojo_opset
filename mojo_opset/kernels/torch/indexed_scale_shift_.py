"""PyTorch reference for in-place indexed affine modulation."""


def indexed_scale_shift__fwd(x, shift, scale, indices):
    if x.numel() == 0:
        return
    bias = shift.index_select(0, indices).float()
    gain = 1.0 + scale.index_select(0, indices).float()
    x.copy_(x.float() * gain + bias)
