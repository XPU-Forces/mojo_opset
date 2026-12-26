"""PyTorch reference for paged single-token KDA."""

import torch
import torch.nn.functional as F


def fused_recurrent_kda_infer_fwd(
    q,
    k,
    v,
    g,
    beta,
    *,
    A_log,
    dt_bias,
    initial_state,
    scale,
    cu_seqlens,
    ssm_state_indices,
    use_qk_l2norm_in_kernel,
    use_gate_in_kernel,
    lower_bound,
):
    dtype = v.dtype
    q, k, v, g, beta = (x[0].float() for x in (q, k, v, g, beta))
    if use_qk_l2norm_in_kernel:
        q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    if use_gate_in_kernel:
        if dt_bias is not None:
            g = g + dt_bias.view(g.shape[1:])
        a = A_log.exp()[:, None]
        g = -a * F.softplus(g) if lower_bound is None else lower_bound * torch.sigmoid(a * g)

    # The packed contract has exactly one token for each selected slot.
    slots = ssm_state_indices.long()
    state = initial_state.index_select(0, slots) * g.exp().unsqueeze(-1)
    residual = v - (state * k.unsqueeze(-1)).sum(-2)
    state = state + (beta.unsqueeze(-1) * k).unsqueeze(-1) * residual.unsqueeze(-2)
    initial_state.index_copy_(0, slots, state)
    q = q * (q.size(-1) ** -0.5 if scale is None else scale)
    with torch.autocast(device_type=q.device.type, enabled=False):
        output = torch.einsum("bhk,bhkv->bhv", q, state)
    return output.unsqueeze(0).to(dtype), initial_state
