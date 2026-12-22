"""torch_npu QK RMSNorm + RoPE composition (upstream _npu_qk_norm_rope, half-split only)."""

import torch

from mojo_opset.kernels.npu_torch_npu.normalization import rms_norm_infer_fwd
from mojo_opset.kernels.npu_torch_npu.position_embedding import _rotary_mul


def qk_norm_rope_fwd(q, k, q_weight, k_weight, rope_table, eps, interleaved):
    if interleaved:
        raise NotImplementedError("torch_npu qk_norm_rope supports the half-split layout only")
    # Match Triton tile contract: RMSNorm -> BF16 round before rotary; rotate in FP32;
    # cast once to the activation dtype on store (no second BF16 round after rotation).
    rotary_dim = rope_table.shape[-1]
    half = rotary_dim // 2
    out_dtype = q.dtype
    outputs = []
    for x, weight in ((q, q_weight), (k, k_weight)):
        x_norm = rms_norm_infer_fwd(x, weight, eps).to(torch.bfloat16)
        x_rot, x_pass = x_norm[..., :rotary_dim], x_norm[..., rotary_dim:]
        cos = rope_table[..., :half].to(torch.float32).unsqueeze(0).unsqueeze(2).repeat(1, 1, 1, 2)
        sin = rope_table[..., half:].to(torch.float32).unsqueeze(0).unsqueeze(2).repeat(1, 1, 1, 2)
        x_rot = _rotary_mul(x_rot.to(torch.float32).unsqueeze(0), cos, sin, None).squeeze(0)
        out = torch.cat((x_rot, x_pass.to(torch.float32)), dim=-1).to(out_dtype)
        outputs.append(out)
    return tuple(outputs)


# Module / function APIs dispatch through ``qk_norm_rope_infer``; keep both ids.
qk_norm_rope_infer_fwd = qk_norm_rope_fwd
