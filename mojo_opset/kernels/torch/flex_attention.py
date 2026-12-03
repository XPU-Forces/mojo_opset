"""Bounded-memory FP32/FP64 attention reference with sparse KV slicing and analytic backward."""

import torch

from mojo_opset.utils.flex_attention_mask import create_flex_block_mask


def _block_mask_to_dense(block_mask, query_length: int, kv_length: int, device=None) -> torch.Tensor:
    """Expand a ``BlockMask`` into a ``[query_length, kv_length]`` boolean mask without device sync loops."""
    query_block_size, kv_block_size = block_mask.BLOCK_SIZE
    kv_num_blocks = block_mask.kv_num_blocks.detach().cpu()
    kv_indices = block_mask.kv_indices.detach().cpu()
    if kv_num_blocks.shape[0] != 1 or kv_num_blocks.shape[1] != 1:
        raise NotImplementedError(
            "FlexAttention reference supports only batch/head-independent BlockMask tensors with leading shape [1, 1]"
        )
    num_query_blocks = kv_num_blocks.shape[2]
    full_kv_num_blocks = getattr(block_mask, "full_kv_num_blocks", None)
    full_kv_indices = getattr(block_mask, "full_kv_indices", None)
    dense_mask = getattr(block_mask, "dense_mask", None)
    packed_partial_mask = getattr(block_mask, "packed_partial_mask", None)
    partial_block_table = getattr(block_mask, "partial_block_table", None)
    if dense_mask is None and (packed_partial_mask is None or partial_block_table is None):
        raise NotImplementedError(
            "FlexAttention reference needs either block_mask.dense_mask or the packed partial-mask attributes "
            "to expand partial blocks"
        )
    full_kv_num_blocks = None if full_kv_num_blocks is None else full_kv_num_blocks.detach().cpu()
    full_kv_indices = None if full_kv_indices is None else full_kv_indices.detach().cpu()
    dense_mask = None if dense_mask is None else dense_mask.detach().cpu()
    packed_partial_mask = None if packed_partial_mask is None else packed_partial_mask.detach().cpu()
    partial_block_table = None if partial_block_table is None else partial_block_table.detach().cpu()

    mask = torch.zeros((num_query_blocks * query_block_size, kv_length), dtype=torch.bool)
    for query_block in range(num_query_blocks):
        query_slice = slice(query_block * query_block_size, (query_block + 1) * query_block_size)
        if full_kv_num_blocks is not None and full_kv_indices is not None:
            for entry in range(int(full_kv_num_blocks[0, 0, query_block])):
                kv_block = int(full_kv_indices[0, 0, query_block, entry])
                kv_slice = slice(kv_block * kv_block_size, min((kv_block + 1) * kv_block_size, kv_length))
                mask[query_slice, kv_slice] = True
        for entry in range(int(kv_num_blocks[0, 0, query_block])):
            kv_block = int(kv_indices[0, 0, query_block, entry])
            kv_stop = min((kv_block + 1) * kv_block_size, kv_length)
            kv_slice = slice(kv_block * kv_block_size, kv_stop)
            width = kv_stop - kv_block * kv_block_size
            packed_index = -1
            if packed_partial_mask is not None and partial_block_table is not None:
                packed_index = int(partial_block_table[query_block, kv_block])
            if packed_index >= 0:
                tile = packed_partial_mask[packed_index][:, :width]
            elif dense_mask is not None:
                tile = dense_mask[0, 0, query_slice, kv_slice]
            else:
                continue
            mask[query_slice, kv_slice] = tile.to(torch.bool)
    result = mask[:query_length, :kv_length]
    return result if device is None else result.to(device)


def _active_kv_selector(mask_stripe: torch.Tensor):
    """Return a slice or 1-D index tensor of KV columns active in ``mask_stripe``, or None."""
    active_cols = mask_stripe.any(dim=0)
    if not bool(active_cols.any()):
        return None
    col_idx = active_cols.nonzero(as_tuple=False).squeeze(-1)
    first = int(col_idx[0].item())
    last = int(col_idx[-1].item())
    if last - first + 1 == col_idx.numel():
        return slice(first, last + 1)
    return col_idx


def _stripe_probs(q_s: torch.Tensor, k_s: torch.Tensor, m_s: torch.Tensor, scale: float):
    scores = torch.matmul(q_s, k_s.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~m_s, -torch.inf)
    has_valid = m_s.any(dim=-1, keepdim=True)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(has_valid, probs, torch.zeros_like(probs))
    return probs, torch.logsumexp(scores, dim=-1)


def flex_attention_fwd(q, k, v, block_mask, scale=None):
    acc_dtype = torch.promote_types(q.dtype, torch.float32)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    mask = _block_mask_to_dense(block_mask, q.shape[2], k.shape[2])
    q_acc = q.to(acc_dtype)
    k_acc = k.to(acc_dtype)
    v_acc = v.to(acc_dtype)
    group = q.shape[1] // k.shape[1]
    output = q.new_zeros((*q.shape[:3], v.shape[-1]))
    lse = torch.full(q.shape[:3], -torch.inf, dtype=acc_dtype, device=q.device)
    for start in range(0, q.shape[2], 256):
        stop = min(start + 256, q.shape[2])
        m_stripe = mask[start:stop]
        sel = _active_kv_selector(m_stripe)
        if sel is None:
            continue
        dev_sel = sel if isinstance(sel, slice) else sel.to(q.device)
        k_s = k_acc[:, :, dev_sel]
        v_s = v_acc[:, :, dev_sel]
        if group > 1:
            k_s = k_s.repeat_interleave(group, dim=1)
            v_s = v_s.repeat_interleave(group, dim=1)
        probs, logsumexp = _stripe_probs(q_acc[:, :, start:stop], k_s, m_stripe[:, sel].to(q.device), scale)
        output[:, :, start:stop] = (probs @ v_s).to(q.dtype)
        lse[:, :, start:stop] = logsumexp
    return output, lse


def flex_attention_bwd(grad_output, q, k, v, output, lse, block_mask, scale=None):
    del output, lse
    acc_dtype = torch.promote_types(q.dtype, torch.float32)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    mask = _block_mask_to_dense(block_mask, q.shape[2], k.shape[2])
    q_acc = q.to(acc_dtype)
    k_acc = k.to(acc_dtype)
    v_acc = v.to(acc_dtype)
    go_acc = grad_output.to(acc_dtype)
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
        q_s = q_acc[:, :, start:stop]
        go_s = go_acc[:, :, start:stop]
        k_s = k_acc[:, :, dev_sel]
        v_s = v_acc[:, :, dev_sel]
        if group > 1:
            k_s = k_s.repeat_interleave(group, dim=1)
            v_s = v_s.repeat_interleave(group, dim=1)
        probs, _ = _stripe_probs(q_s, k_s, m_stripe[:, sel].to(q.device), scale)
        dp = torch.matmul(go_s, v_s.transpose(-1, -2))
        delta = (dp * probs).sum(dim=-1, keepdim=True)
        ds = probs * (dp - delta) * scale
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


flex_attention_fwd.create_block_mask = create_flex_block_mask
