"""Device-independent inference normalization semantics."""

import torch
import torch.nn.functional as F


def indexed_gate_rms_norm_scale_shift_infer_fwd(residual, gate, branch, weight, shift, scale, indices, eps):
    updated = (residual.float() + gate.index_select(0, indices).float() * branch.float()).to(torch.bfloat16)
    values = updated.float()
    variance = (values * values).mean(dim=-1, keepdim=True)
    normalized = values * torch.rsqrt(variance + eps) * weight.float()
    modulated = normalized * (1.0 + scale.index_select(0, indices).float()) + shift.index_select(0, indices).float()
    return updated.contiguous(), modulated.to(torch.bfloat16).contiguous()


def layer_norm_infer_fwd(x, weight, bias, eps):
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps).to(x.dtype).contiguous()


def rms_norm_infer_fwd(x, weight, eps, weight_bf16=False):
    if weight_bf16 and weight is not None and weight.dtype != torch.bfloat16:
        compute_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        w_eff = weight.to(torch.bfloat16).to(compute_dtype)
        return F.rms_norm(x.to(compute_dtype), (x.shape[-1],), w_eff, eps).to(x.dtype).contiguous()
    return F.rms_norm(x, (x.shape[-1],), weight, eps).to(x.dtype).contiguous()


rms_norm_infer_fwd.supports_weight_bf16 = True


def group_rms_norm_infer_fwd(input_groups, weight, eps):
    return [
        F.rms_norm(x, (x.shape[-1],), None if weight is None else weight[i], eps).to(x.dtype).contiguous()
        for i, x in enumerate(input_groups)
    ]


def residual_add_layer_norm_infer_fwd(x, residual, weight, bias, eps):
    # Preserve the original core operator: add in input dtype, then normalize.
    # Do not silently replace this with norm(x.float() + residual.float()).
    summed = x + residual
    return layer_norm_infer_fwd(summed, weight, bias, eps), summed


def residual_add_rms_norm_infer_fwd(x, residual, weight, eps, weight_bf16=False, out_dtype=None):
    # Match MojoResidualAddRMSNorm's rounding boundary before normalization.
    if not weight_bf16 and out_dtype is None and x.dtype == residual.dtype:
        summed = x + residual
        return rms_norm_infer_fwd(summed, weight, eps), summed
    res_dtype = residual.dtype
    resolved_out_dtype = res_dtype if out_dtype is None else out_dtype
    add_dtype = torch.float64 if (x.dtype == torch.float64 or res_dtype == torch.float64) else torch.float32
    summed = (residual.to(add_dtype) + x.to(add_dtype)).to(res_dtype).contiguous()
    compute_dtype = torch.float32 if res_dtype in (torch.float16, torch.bfloat16) else res_dtype
    values = summed.to(compute_dtype)
    rstd = torch.rsqrt(values.pow(2).mean(dim=-1, keepdim=True) + eps)
    w_eff = (
        weight.to(torch.bfloat16).to(compute_dtype)
        if (weight_bf16 and weight.dtype != torch.bfloat16)
        else weight.to(compute_dtype)
    )
    normed = (values * rstd * w_eff).to(resolved_out_dtype).contiguous()
    return normed, summed


residual_add_rms_norm_infer_fwd.supports_mixed_precision = True
