"""Striped FP32 reference for grouped FlexAttention, including prepared dropout."""

import torch

from mojo_opset.utils.attention_dropout import _dropout_keep

from .flex_attention import _active_kv_selector
from .flex_attention import _block_mask_to_dense
from .flex_attention import flex_attention_fwd


def _dropout_attention(q, k, v, visible, keep, scale, drop_scale):
    acc_dtype = torch.promote_types(q.dtype, torch.float32)
    group = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
    scores = (q.to(acc_dtype) @ k.to(acc_dtype).transpose(-1, -2)) * scale
    scores = scores.masked_fill(~visible, -torch.inf)
    safe_scores = torch.where(visible.any(-1, keepdim=True), scores, 0)
    probabilities = safe_scores.softmax(-1).masked_fill(~visible, 0)
    # Preserve the undropped denominator; nominal drop scale is applied after PV.
    return ((probabilities * keep) @ v.to(acc_dtype)) * drop_scale, scores.logsumexp(-1)


def flex_attention_v2_fwd(q, k, v, block_mask, scale=None, *, dropout=None):
    if dropout is None:
        return flex_attention_fwd(q, k, v, block_mask, scale)
    acc_dtype = torch.promote_types(q.dtype, torch.float32)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    visible = _block_mask_to_dense(block_mask, q.shape[2], k.shape[2], q.device)
    saved = torch.empty((*q.shape[:3], v.shape[-1]), dtype=acc_dtype, device=q.device)
    lse = torch.empty(q.shape[:3], dtype=acc_dtype, device=q.device)
    for start in range(0, q.shape[2], 256):
        stop = min(start + 256, q.shape[2])
        saved[:, :, start:stop], lse[:, :, start:stop] = _dropout_attention(
            q[:, :, start:stop], k, v, visible[start:stop], _dropout_keep(dropout, start, stop), scale, dropout.scale
        )
    return saved.to(q.dtype), lse, saved


def _bwd_with_stats(grad_output, q, k, v, output, lse, block_mask, scale=None, *, delta=None):
    acc_dtype = torch.promote_types(q.dtype, torch.float32)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    mask = _block_mask_to_dense(block_mask, q.shape[2], k.shape[2])
    q_acc = q.to(acc_dtype)
    k_acc = k.to(acc_dtype)
    v_acc = v.to(acc_dtype)
    go_acc = grad_output.to(acc_dtype)
    out_acc = None if output is None else output.to(acc_dtype)
    lse_acc = lse.to(acc_dtype)
    delta_acc = None if delta is None else delta.to(acc_dtype)
    group = q.shape[1] // k.shape[1]
    b, kv_heads = k.shape[0], k.shape[1]
    dq = torch.zeros_like(q_acc)
    dk = torch.zeros_like(k_acc)
    dv = torch.zeros_like(v_acc)
    for start in range(0, q.shape[2], 256):
        stop = min(start + 256, q.shape[2])
        m_stripe = mask[start:stop]
        sel = _active_kv_selector(m_stripe)
        if sel is None:
            continue
        dev_sel = sel if isinstance(sel, slice) else sel.to(q.device)
        vis = m_stripe[:, sel].to(q.device)
        q_s = q_acc[:, :, start:stop]
        go_s = go_acc[:, :, start:stop]
        lse_s = lse_acc[:, :, start:stop].unsqueeze(-1)
        k_s = k_acc[:, :, dev_sel]
        v_s = v_acc[:, :, dev_sel]
        if group > 1:
            k_s = k_s.repeat_interleave(group, dim=1)
            v_s = v_s.repeat_interleave(group, dim=1)
        scores = torch.matmul(q_s, k_s.transpose(-1, -2)) * scale
        valid_lse = ~torch.isneginf(lse_s)
        safe_lse = torch.where(valid_lse, lse_s, 0.0)
        probs = torch.exp(torch.where(vis & valid_lse, scores - safe_lse, -torch.inf))
        dp = torch.matmul(go_s, v_s.transpose(-1, -2))
        if delta_acc is not None:
            delta_s = delta_acc[:, :, start:stop].unsqueeze(-1)
        else:
            delta_s = (go_s * out_acc[:, :, start:stop]).sum(dim=-1, keepdim=True)
        ds = probs * (dp - delta_s) * scale
        dq[:, :, start:stop] = torch.matmul(ds, k_s)
        dk_s = torch.matmul(ds.transpose(-1, -2), q_s)
        dv_s = torch.matmul(probs.transpose(-1, -2), go_s)
        if group > 1:
            dk_s = dk_s.reshape(b, kv_heads, group, dk_s.shape[2], dk_s.shape[3]).sum(dim=2)
            dv_s = dv_s.reshape(b, kv_heads, group, dv_s.shape[2], dv_s.shape[3]).sum(dim=2)
        if isinstance(dev_sel, slice):
            dk[:, :, dev_sel] += dk_s
            dv[:, :, dev_sel] += dv_s
        else:
            dk.index_add_(2, dev_sel, dk_s)
            dv.index_add_(2, dev_sel, dv_s)
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


def flex_attention_v2_bwd(grad_output, q, k, v, output, lse, block_mask, scale=None, *, dropout=None, delta=None):
    if dropout is None:
        return _bwd_with_stats(grad_output, q, k, v, output, lse, block_mask, scale, delta=delta)
    acc_dtype = torch.promote_types(q.dtype, torch.float32)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    visible = _block_mask_to_dense(block_mask, q.shape[2], k.shape[2], q.device)
    dq, dk, dv = (torch.zeros_like(x, dtype=acc_dtype) for x in (q, k, v))
    for start in range(0, q.shape[2], 256):
        stop = min(start + 256, q.shape[2])
        with torch.enable_grad():
            qg = q[:, :, start:stop].detach().to(acc_dtype).requires_grad_(True)
            kg, vg = (x.detach().to(acc_dtype).requires_grad_(True) for x in (k, v))
            out, _ = _dropout_attention(
                qg, kg, vg, visible[start:stop], _dropout_keep(dropout, start, stop), scale, dropout.scale
            )
        grads = torch.autograd.grad(out, (qg, kg, vg), grad_output[:, :, start:stop].to(acc_dtype))
        dq[:, :, start:stop] = grads[0]
        dk += grads[1]
        dv += grads[2]
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


flex_attention_v2_fwd.supports_dropout = True
flex_attention_v2_fwd.create_block_mask = flex_attention_fwd.create_block_mask
flex_attention_v2_bwd.supports_delta = True
__all__ = ["flex_attention_v2_fwd", "flex_attention_v2_bwd"]
