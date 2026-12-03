"""Reference SDPA formulas, independent of hardware."""

import torch


def sdpa_infer_fwd(query, key, value, attn_mask, scale, enable_gqa):
    compute_dtype = torch.promote_types(query.dtype, torch.float32)
    mask = attn_mask.to(compute_dtype) if attn_mask is not None and attn_mask.is_floating_point() else attn_mask
    out = torch.nn.functional.scaled_dot_product_attention(
        query.to(compute_dtype),
        key.to(compute_dtype),
        value.to(compute_dtype),
        mask,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
        enable_gqa=enable_gqa,
    )
    return out.to(query.dtype)


def diffusion_attention_fwd(query, key, value, mask, scale, enable_gqa):
    acc_dtype = torch.promote_types(query.dtype, torch.float32)
    output = sdpa_infer_fwd(query, key, value, mask, scale, enable_gqa)
    # Reference backward recomputes the graph; these two fields are only saved metadata.
    return output, output.to(acc_dtype), query.new_empty(query.shape[:-1], dtype=acc_dtype)


def diffusion_attention_bwd(output_fp32, grad_output, query, key, value, lse, mask, scale, enable_gqa):
    with torch.enable_grad():
        inputs = [x.detach().requires_grad_(True) for x in (query, key, value)]
        output = sdpa_infer_fwd(*inputs, mask, scale, enable_gqa)
        return torch.autograd.grad(output, inputs, grad_output)
