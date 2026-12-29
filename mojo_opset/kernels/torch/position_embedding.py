"""Original inference position-embedding semantics, without backend dispatch."""

import torch


def _rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def rope_infer_fwd(q, k, cos, sin, head_first, keep_cos_sin_dtype, inverse=False):
    if not keep_cos_sin_dtype:
        cos = cos.to(q.dtype)
        sin = sin.to(q.dtype)
    cos = cos.unsqueeze(-3 if head_first else -2)
    sin = sin.unsqueeze(-3 if head_first else -2)
    sin_eff = -sin if inverse else sin
    dim = cos.shape[-1]

    def _rot(x):
        tail = x[..., -dim:]
        rotated = (tail * cos + _rotate_half(tail) * sin_eff).to(x.dtype)
        return torch.cat((x[..., :-dim], rotated), dim=-1) if dim < x.shape[-1] else rotated

    if k is None:
        return _rot(q)
    return _rot(q), _rot(k)


rope_infer_fwd.supports_single_and_inverse = True


def vision_rope_2d_infer_fwd(q, k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return tuple((x.float() * cos + _rotate_half(x.float()) * sin).to(x.dtype) for x in (q, k))
