"""Original Mojo SWA arithmetic with bounded-memory query chunks.

QK and unnormalized PV matmuls retain the input dtype. Softmax statistics,
normalization and backward pointwise arithmetic use FP32, as in Mojo core.
"""

from typing import Optional

import torch


def _bmm_contract(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if a.device.type == "cpu" and a.dtype in (torch.float16, torch.bfloat16) and b.dtype in (torch.float16, torch.bfloat16):
        return torch.bmm(a.float(), b.float()).to(out_dtype)
    if a.dtype == b.dtype:
        return torch.bmm(a, b).to(out_dtype)
    compute_dtype = torch.promote_types(a.dtype, b.dtype)
    return torch.bmm(a.to(compute_dtype), b.to(compute_dtype)).to(out_dtype)


def _generate_window_mask_chunk(
    q_start: int,
    q_end: int,
    kv_seq_len: int,
    kv_computed_len: int,
    local_window_size: Optional[int] = None,
    global_window_size: Optional[int] = None,
    device=None,
) -> torch.Tensor:
    q_arange = torch.arange(q_start, q_end, device=device)
    kv_arange = torch.arange(0, kv_seq_len, device=device)
    causal_mask = (q_arange[:, None] + kv_computed_len) >= kv_arange[None, :]
    if local_window_size is not None or global_window_size is not None:
        local_window_mask = (
            (q_arange[:, None] + kv_computed_len <= kv_arange[None, :] + local_window_size)
            if local_window_size is not None
            else False
        )
        global_window_mask = (kv_arange < global_window_size)[None, :] if global_window_size is not None else False
        mask = causal_mask & (local_window_mask | global_window_mask)
    else:
        mask = causal_mask
    return mask


def _swa_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    is_causal: bool = True,
    local_window_size: Optional[int] = None,
    global_window_size: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    gqa_interleave: bool = False,
    q_chunk_size: int = 1024,
    softcap: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    total_q_len, n_q_heads, head_dim = q.shape
    n_kv_heads = k.shape[1]
    if softmax_scale is None:
        softmax_scale = 1.0 / (head_dim**0.5)

    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    o_f32 = torch.empty_like(q, dtype=acc_dtype)
    softmax_lse = torch.empty((n_q_heads, total_q_len), dtype=acc_dtype, device=q.device)
    bsz = cu_q_lens.shape[0] - 1

    for i in range(bsz):
        q_batch_start = cu_q_lens[i].item()
        q_batch_end = cu_q_lens[i + 1].item()
        kv_batch_start = cu_k_lens[i].item()
        kv_batch_end = cu_k_lens[i + 1].item()
        q_seq_len = q_batch_end - q_batch_start
        kv_seq_len = kv_batch_end - kv_batch_start
        kv_computed_len = kv_seq_len - q_seq_len

        k_i = k[kv_batch_start:kv_batch_end]
        v_i = v[kv_batch_start:kv_batch_end]

        k_i_T = k_i.permute(1, 2, 0)
        if n_q_heads != n_kv_heads:
            if gqa_interleave:
                k_i_T = k_i_T.repeat((n_q_heads // n_kv_heads, 1, 1))
            else:
                k_i_T = k_i_T.repeat_interleave(n_q_heads // n_kv_heads, dim=0)

        v_i_perm = v_i.permute(1, 0, 2)
        if n_q_heads != n_kv_heads:
            if gqa_interleave:
                v_i_perm = v_i_perm.repeat((n_q_heads // n_kv_heads, 1, 1))
            else:
                v_i_perm = v_i_perm.repeat_interleave(n_q_heads // n_kv_heads, dim=0)

        for qc_start in range(0, q_seq_len, q_chunk_size):
            qc_end = min(qc_start + q_chunk_size, q_seq_len)

            q_chunk = q[q_batch_start + qc_start : q_batch_start + qc_end].permute(1, 0, 2)

            s_chunk = _bmm_contract(q_chunk, k_i_T, q.dtype).to(acc_dtype) * softmax_scale
            if softcap > 0.0:
                s_chunk = softcap * torch.tanh(s_chunk / softcap)

            if is_causal:
                s_mask = _generate_window_mask_chunk(
                    qc_start,
                    qc_end,
                    kv_seq_len,
                    kv_computed_len,
                    local_window_size,
                    global_window_size,
                    device=s_chunk.device,
                )
                s_chunk = torch.where(s_mask, s_chunk, float("-inf"))

            m_chunk = torch.max(s_chunk, dim=-1, keepdim=True).values
            safe_m = torch.where(torch.isneginf(m_chunk), torch.zeros_like(m_chunk), m_chunk)
            s_chunk = s_chunk - safe_m
            p_chunk = torch.exp(s_chunk)
            l_chunk = torch.sum(p_chunk, dim=-1, keepdim=True)
            p_chunk = p_chunk.to(v.dtype)

            o_chunk = _bmm_contract(p_chunk, v_i_perm, v.dtype).to(acc_dtype)
            o_chunk = torch.where(l_chunk > 0, o_chunk / l_chunk, torch.zeros_like(o_chunk))
            o_chunk = o_chunk.permute(1, 0, 2)
            o_f32[q_batch_start + qc_start : q_batch_start + qc_end] = o_chunk

            lse_chunk = torch.where(
                l_chunk > 0, safe_m + torch.log(l_chunk), torch.full_like(m_chunk, float("-inf"))
            )
            softmax_lse[:, q_batch_start + qc_start : q_batch_start + qc_end] = lse_chunk.squeeze(-1)

    o = o_f32.to(q.dtype)
    return o, softmax_lse, o_f32


def swa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: float,
    gqa_interleave: bool,
    output_f32: bool = False,
    *,
    dropout_p: float = 0.0,
    dropout_mask: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    return_lse: bool = False,
):
    if dropout_p:
        raise NotImplementedError("Torch reference swa does not implement dropout_p > 0")
    del dropout_mask, return_lse
    output, softmax_lse, output_cache = _swa_forward(
        q,
        k,
        v,
        cu_q_lens,
        cu_k_lens,
        is_causal,
        local_window_size,
        global_window_size,
        softmax_scale,
        gqa_interleave,
        softcap=softcap,
    )
    return output, softmax_lse, output_cache if output_f32 else None


def native_swa_infer_fwd(
    q, k, v, cu_q_lens, cu_k_lens, is_causal, local_window_size, global_window_size, softmax_scale, gqa_interleave
):
    return _dense_attention_forward(
        q, k, v, cu_q_lens, cu_k_lens, is_causal, local_window_size,
        global_window_size, softmax_scale, gqa_interleave,
    )[0]



def swa_infer_fwd(
    q, k, v, cu_q_lens, cu_k_lens, is_causal, local_window_size, global_window_size, softmax_scale, gqa_interleave,
    *, softcap: float = 0.0,
):
    return _swa_forward(
        q, k, v, cu_q_lens, cu_k_lens, is_causal, local_window_size,
        global_window_size, softmax_scale, gqa_interleave, softcap=softcap,
    )[0]


def swa_bwd(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    output_f32: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    is_causal: bool = True,
    local_window_size: Optional[int] = None,
    global_window_size: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    gqa_interleave: bool = False,
    q_chunk_size: int = 1024,
    *,
    dropout_p: float = 0.0,
    dropout_mask: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    dlse: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dropout_p:
        raise NotImplementedError("Torch reference swa does not implement dropout_p > 0")
    del dropout_mask
    _, n_q_heads, head_dim = q.shape
    n_kv_heads = k.shape[1]
    if softmax_scale is None:
        softmax_scale = 1.0 / (head_dim**0.5)

    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    delta = torch.sum(output_f32.to(acc_dtype) * grad_output.to(acc_dtype), dim=-1)
    if dlse is not None:
        delta = delta - dlse.to(acc_dtype).transpose(0, 1)
    bsz = cu_q_lens.shape[0] - 1
    group_size = n_q_heads // n_kv_heads if n_q_heads != n_kv_heads else 1

    for i in range(bsz):
        q_batch_start = cu_q_lens[i].item()
        q_batch_end = cu_q_lens[i + 1].item()
        kv_batch_start = cu_k_lens[i].item()
        kv_batch_end = cu_k_lens[i + 1].item()
        q_seq_len = q_batch_end - q_batch_start
        kv_seq_len = kv_batch_end - kv_batch_start
        kv_computed_len = kv_seq_len - q_seq_len

        k_i = k[kv_batch_start:kv_batch_end]
        v_i = v[kv_batch_start:kv_batch_end]

        k_i_perm = k_i.permute(1, 0, 2)
        if n_q_heads != n_kv_heads:
            if gqa_interleave:
                k_i_expanded = k_i_perm.repeat((group_size, 1, 1))
            else:
                k_i_expanded = k_i_perm.repeat_interleave(group_size, dim=0)
        else:
            k_i_expanded = k_i_perm

        v_i_perm = v_i.permute(1, 0, 2)
        if n_q_heads != n_kv_heads:
            if gqa_interleave:
                v_i_expanded = v_i_perm.repeat((group_size, 1, 1))
            else:
                v_i_expanded = v_i_perm.repeat_interleave(group_size, dim=0)
        else:
            v_i_expanded = v_i_perm

        dk_dtype = torch.float32 if k.dtype in (torch.float16, torch.bfloat16) else k.dtype
        dv_dtype = torch.float32 if v.dtype in (torch.float16, torch.bfloat16) else v.dtype
        dk_i = torch.zeros((kv_seq_len, n_kv_heads, head_dim), dtype=dk_dtype, device=k.device)
        dv_i = torch.zeros((kv_seq_len, n_kv_heads, head_dim), dtype=dv_dtype, device=v.device)

        for qc_start in range(0, q_seq_len, q_chunk_size):
            qc_end = min(qc_start + q_chunk_size, q_seq_len)

            q_chunk = q[q_batch_start + qc_start : q_batch_start + qc_end].permute(1, 0, 2)
            do_chunk = grad_output[q_batch_start + qc_start : q_batch_start + qc_end].permute(1, 0, 2)

            s_chunk = _bmm_contract(q_chunk, k_i_expanded.mT, q.dtype).to(acc_dtype) * softmax_scale
            if softcap > 0.0:
                t_chunk = torch.tanh(s_chunk / softcap)
                s_chunk = softcap * t_chunk
                cap_deriv = 1.0 - t_chunk * t_chunk
            else:
                cap_deriv = None

            if is_causal:
                s_mask = _generate_window_mask_chunk(
                    qc_start,
                    qc_end,
                    kv_seq_len,
                    kv_computed_len,
                    local_window_size,
                    global_window_size,
                    device=s_chunk.device,
                )
                s_chunk = torch.where(s_mask, s_chunk, float("-inf"))

            lse_chunk = softmax_lse[:, q_batch_start + qc_start : q_batch_start + qc_end]
            safe_lse = torch.where(torch.isneginf(lse_chunk), torch.zeros_like(lse_chunk), lse_chunk)
            p_chunk = torch.exp(s_chunk - safe_lse.unsqueeze(-1))

            dp_chunk = _bmm_contract(do_chunk, v_i_expanded.mT, do_chunk.dtype).to(acc_dtype)
            delta_chunk = delta[q_batch_start + qc_start : q_batch_start + qc_end].permute(1, 0).unsqueeze(-1)
            ds_chunk = p_chunk * (dp_chunk - delta_chunk)
            if cap_deriv is not None:
                ds_chunk = ds_chunk * cap_deriv
            ds_chunk = ds_chunk * softmax_scale
            ds_chunk = ds_chunk.to(do_chunk.dtype)
            p_chunk = p_chunk.to(do_chunk.dtype)

            dq_chunk = _bmm_contract(ds_chunk, k_i_expanded, dq.dtype)
            dq[q_batch_start + qc_start : q_batch_start + qc_end] = dq_chunk.permute(1, 0, 2)

            if n_q_heads != n_kv_heads:
                if gqa_interleave:
                    ds_reduced = ds_chunk.unflatten(0, (group_size, n_kv_heads)).permute(1, 0, 2, 3)
                    q_reduced = q_chunk.unflatten(0, (group_size, n_kv_heads)).permute(1, 0, 2, 3)
                    p_reduced = p_chunk.unflatten(0, (group_size, n_kv_heads)).permute(1, 0, 2, 3)
                    do_reduced = do_chunk.unflatten(0, (group_size, n_kv_heads)).permute(1, 0, 2, 3)
                else:
                    ds_reduced = ds_chunk.unflatten(0, (n_kv_heads, group_size))
                    q_reduced = q_chunk.unflatten(0, (n_kv_heads, group_size))
                    p_reduced = p_chunk.unflatten(0, (n_kv_heads, group_size))
                    do_reduced = do_chunk.unflatten(0, (n_kv_heads, group_size))

                ds_reduced = ds_reduced.flatten(1, 2)
                q_reduced = q_reduced.flatten(1, 2)
                p_reduced = p_reduced.flatten(1, 2)
                do_reduced = do_reduced.flatten(1, 2)
            else:
                ds_reduced = ds_chunk
                q_reduced = q_chunk
                p_reduced = p_chunk
                do_reduced = do_chunk

            # Keep the original low-precision dS/P operands, but defer rounding
            # the reduction over queries until every chunk has contributed.
            # Casting a low-precision bmm result afterwards would already have
            # lost small contributions within each chunk.
            with torch.autocast(device_type=q.device.type, enabled=False):
                dk_i += torch.bmm(ds_reduced.to(dk_dtype).mT, q_reduced.to(dk_dtype)).permute(1, 0, 2)
                dv_i += torch.bmm(p_reduced.to(dv_dtype).mT, do_reduced.to(dv_dtype)).permute(1, 0, 2)

        dk[kv_batch_start:kv_batch_end] = dk_i
        dv[kv_batch_start:kv_batch_end] = dv_i

    return dq, dk, dv


# The temporary native SWA inference interface retains its existing FP32 reference.
def _expand_kv_heads(tensor: torch.Tensor, num_q_heads: int, interleaved: bool) -> torch.Tensor:
    num_kv_heads = tensor.shape[1]
    if num_q_heads == num_kv_heads:
        return tensor
    repeats = num_q_heads // num_kv_heads
    tensor = tensor.permute(1, 0, 2)
    if interleaved:
        tensor = tensor.repeat((repeats, 1, 1))
    else:
        tensor = tensor.repeat_interleave(repeats, dim=0)
    return tensor.permute(1, 0, 2)


def _window_mask(
    q_length: int,
    kv_length: int,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    device: torch.device,
) -> torch.Tensor:
    cached_length = kv_length - q_length
    query_positions = torch.arange(q_length, device=device) + cached_length
    key_positions = torch.arange(kv_length, device=device)
    mask = query_positions[:, None] >= key_positions[None, :]
    if local_window_size is not None or global_window_size is not None:
        local = (
            query_positions[:, None] <= key_positions[None, :] + local_window_size
            if local_window_size is not None
            else False
        )
        global_tokens = key_positions[None, :] < global_window_size if global_window_size is not None else False
        mask = mask & (local | global_tokens)
    return mask


def _dense_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: float,
    gqa_interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    acc_dtype = torch.promote_types(q.dtype, torch.float32)
    q_offsets = cu_q_lens.detach().cpu().tolist()
    k_offsets = cu_k_lens.detach().cpu().tolist()
    outputs = []
    outputs_f32 = []
    lse_parts = []
    for q_start, q_end, k_start, k_end in zip(q_offsets[:-1], q_offsets[1:], k_offsets[:-1], k_offsets[1:]):
        q_seq_len = q_end - q_start
        kv_seq_len = k_end - k_start
        # Expand in high precision so autograd reduces shared-head gradients before
        # casting once to the KV input dtype.
        k_part = _expand_kv_heads(k[k_start:k_end].to(acc_dtype), q.shape[1], gqa_interleave).permute(1, 0, 2)
        v_part = _expand_kv_heads(v[k_start:k_end].to(acc_dtype), q.shape[1], gqa_interleave).permute(1, 0, 2)
        k_part_T = k_part.transpose(1, 2)
        seq_out_f32 = []
        seq_out = []
        seq_lse = []
        for qc_start in range(0, q_seq_len, 1024):
            qc_end = min(qc_start + 1024, q_seq_len)
            q_chunk = q[q_start + qc_start : q_start + qc_end].permute(1, 0, 2).to(acc_dtype)
            scores = torch.bmm(q_chunk, k_part_T) * softmax_scale
            if is_causal:
                mask = _generate_window_mask_chunk(
                    qc_start,
                    qc_end,
                    kv_seq_len,
                    kv_seq_len - q_seq_len,
                    local_window_size,
                    global_window_size,
                    device=q.device,
                )
                scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
            lse = torch.logsumexp(scores, dim=-1)
            safe_lse = torch.where(torch.isneginf(lse), torch.zeros_like(lse), lse)
            probabilities = torch.exp(scores - safe_lse.unsqueeze(-1))
            out_chunk_f32 = torch.bmm(probabilities, v_part).permute(1, 0, 2)
            seq_out_f32.append(out_chunk_f32)
            seq_out.append(out_chunk_f32.to(q.dtype))
            seq_lse.append(lse)
        outputs_f32.append(torch.cat(seq_out_f32, dim=0))
        outputs.append(torch.cat(seq_out, dim=0))
        lse_parts.append(torch.cat(seq_lse, dim=1))
    return torch.cat(outputs), torch.cat(lse_parts, dim=1), torch.cat(outputs_f32)


def flash_attention_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    max_q_len: int,
    max_k_len: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del max_q_len, max_k_len, deterministic
    if attention_mask is not None:
        raise NotImplementedError("flash_attention does not yet support an explicit attention mask")
    if dropout_p != 0.0:
        raise NotImplementedError("flash_attention currently supports dropout_p=0 only")
    scale = 1.0 / (q.shape[-1] ** 0.5) if softmax_scale is None else softmax_scale
    return _dense_attention_forward(
        q,
        k,
        v,
        cu_q_lens,
        cu_k_lens,
        is_causal=causal,
        local_window_size=None,
        global_window_size=None,
        softmax_scale=scale,
        gqa_interleave=False,
    )


def flash_attention_infer_fwd(
    q, k, v, attention_mask, cu_q_lens, cu_k_lens, max_q_len, max_k_len, dropout_p, softmax_scale, causal, deterministic
):
    return flash_attention_fwd(
        q,
        k,
        v,
        attention_mask,
        cu_q_lens,
        cu_k_lens,
        max_q_len,
        max_k_len,
        dropout_p,
        softmax_scale,
        causal,
        deterministic,
    )[0]


def flash_attention_bwd(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    softmax_lse: torch.Tensor,
    output_f32: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    max_q_len: int,
    max_k_len: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del max_q_len, max_k_len, deterministic
    if attention_mask is not None:
        raise NotImplementedError("flash_attention does not yet support an explicit attention mask")
    if dropout_p != 0.0:
        raise NotImplementedError("flash_attention currently supports dropout_p=0 only")
    del output_f32, softmax_lse
    q_grad = q.detach().clone().requires_grad_(True)
    k_grad = k.detach().clone().requires_grad_(True)
    v_grad = v.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        out = _dense_attention_forward(
            q_grad,
            k_grad,
            v_grad,
            cu_q_lens,
            cu_k_lens,
            is_causal=causal,
            local_window_size=None,
            global_window_size=None,
            softmax_scale=softmax_scale,
            gqa_interleave=False,
        )[0]
    dq, dk, dv = torch.autograd.grad(out, (q_grad, k_grad, v_grad), grad_output.to(out.dtype))
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)
