"""Independent, token-by-token reference for Kimi Delta Attention."""

import torch
import torch.nn.functional as F


def _tokens(q, k, v, decay, beta, state):
    outputs = []
    for qt, kt, vt, at, bt in zip(*(x.unbind(1) for x in (q, k, v, decay, beta)), strict=True):
        state = state * at.unsqueeze(-1)
        delta = vt - (state * kt.unsqueeze(-1)).sum(-2)
        state = state + (bt.unsqueeze(-1) * kt).unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * qt.unsqueeze(-1)).sum(-2))
    return torch.stack(outputs, dim=1), state


class _Block(torch.autograd.Function):
    """Keep one state per block and replay its short recurrence to compute the VJP."""

    @staticmethod
    def forward(ctx, *inputs):
        ctx.save_for_backward(*inputs)
        return _tokens(*inputs)

    @staticmethod
    def backward(ctx, do, dstate):
        # Block boundaries limit live O(T * H * D**2) intermediates in CPU tests.
        with torch.enable_grad():
            leaves = tuple(x.detach().requires_grad_(True) for x in ctx.saved_tensors)
            out, state = _tokens(*leaves)
        return torch.autograd.grad((out, state), leaves, (do, dstate))


chunk_kda_bwd = _Block.backward


def _normalize(x, dtype):
    t = x.to(dtype)
    return (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype).to(dtype)


def chunk_kda_fwd(q, k, v, g, beta, **options):
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    batch, time, heads, dim = q.shape
    if options["use_qk_l2norm_in_kernel"]:
        q, k = _normalize(q, dtype), _normalize(k, dtype)
    if options["use_beta_sigmoid_in_kernel"]:
        factor = 2.0 if options["allow_neg_eigval"] else 1.0
        beta = (factor * beta.to(dtype).sigmoid()).to(beta.dtype)

    g = g.to(dtype)
    if options["use_gate_in_kernel"]:
        a = options["A_log"].to(dtype).reshape(heads, 1).exp()
        if options["dt_bias"] is not None:
            g = g + options["dt_bias"].to(dtype).reshape(heads, dim)
        if options["safe_gate"]:
            g = options["lower_bound"] * torch.sigmoid(a * g)
        else:
            g = -a * F.softplus(g)

    offsets = options["cu_seqlens_cpu"]
    if offsets is None:
        offsets = options["cu_seqlens"]
    bounds = [0, time] if offsets is None else offsets.tolist()
    lengths = [end - start for start, end in zip(bounds, bounds[1:])]
    if bounds[0] != 0 or bounds[-1] != time or min(lengths) <= 0:
        raise ValueError("cu_seqlens must strictly increase from 0 to T.")
    initial = options["initial_state"]
    if initial is not None and options["state_v_first"]:
        initial = initial.transpose(-1, -2)
    scale = options["scale"]
    q = q.to(dtype) * (dim**-0.5 if scale is None else scale)
    inputs = (q, k.to(dtype), v.to(dtype), g.exp(), beta.to(dtype))
    outputs, states = [], []
    # Split once so packed backward concatenates gradients once per input.
    sequences = zip(*(t.split(lengths, dim=1) for t in inputs), strict=True)
    initial_states = (None,) * len(lengths) if initial is None else initial.to(dtype).split(batch)
    for seq, state in zip(sequences, initial_states, strict=True):
        if state is None:
            state = q.new_zeros(batch, heads, dim, dim)
        blocks = zip(*(x.split(options["chunk_size"], dim=1) for x in seq), strict=True)
        for block in blocks:
            out, state = _Block.apply(*block, state)
            outputs.append(out)
        if options["output_final_state"]:
            states.append(state)
    final = torch.cat(states) if states else None
    if final is not None and options["state_v_first"]:
        final = final.transpose(-1, -2).contiguous()
    return torch.cat(outputs, dim=1).to(v.dtype), final


@torch.no_grad()
def chunk_kda_infer_fwd(q, k, v, g, beta, **options):
    return chunk_kda_fwd(q, k, v, g, beta, **options)
