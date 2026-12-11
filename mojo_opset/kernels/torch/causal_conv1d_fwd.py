from typing import Optional

import torch
import torch.nn.functional as torch_f


def _causal_conv1d_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    initial_state: Optional[torch.Tensor],
    activation: Optional[str],
) -> torch.Tensor:
    """x [B, T, D], weight [D, W]; initial_state [B, D, W] with slot 0 as padding."""
    # Accumulate at least in float32; float64 inputs stay float64 for the CPU golden reference.
    compute_dtype = torch.promote_types(x.dtype, torch.float32)
    x_channels_first = x.transpose(1, 2).to(compute_dtype)
    if initial_state is None:
        convolution_input, padding = x_channels_first, weight.shape[1] - 1
    else:
        convolution_input = torch.cat((initial_state[:, :, 1:].to(compute_dtype), x_channels_first), dim=-1)
        padding = 0

    output = torch_f.conv1d(
        convolution_input,
        weight.to(compute_dtype).unsqueeze(1),
        None if bias is None else bias.to(compute_dtype),
        padding=padding,
        groups=weight.shape[0],
    )[..., : x.shape[1]]
    if activation is not None:
        output = torch_f.silu(output)
    # Like the kernel, add the residual in float32 and round only once: rounding the convolution
    # output first would lose up to half a float16 ulp of a value that may be much larger.
    output = output.transpose(1, 2)
    if residual is not None:
        output = output + residual.to(compute_dtype)
    return output.to(x.dtype)


def causal_conv1d_fwd_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    initial_state: Optional[torch.Tensor],
    activation: Optional[str],
    cu_seqlens: Optional[torch.Tensor],
) -> torch.Tensor:
    if cu_seqlens is None:
        return _causal_conv1d_reference(x, weight, bias, residual, initial_state, activation)

    offsets = cu_seqlens.detach().cpu().tolist()
    outputs = []
    for batch, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        outputs.append(
            _causal_conv1d_reference(
                x[:, start:end],
                weight,
                bias,
                None if residual is None else residual[:, start:end],
                None if initial_state is None else initial_state[batch : batch + 1],
                activation,
            )
        )
    return torch.cat(outputs, dim=1)
