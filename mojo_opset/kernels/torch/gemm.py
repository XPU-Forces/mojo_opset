"""Executable references for the original Mojo GEMM semantics."""

import torch


def _group_bounds(group_list: torch.Tensor, group_list_type: str, m_cap: int) -> list[tuple[int, int]]:
    values = group_list.detach().cpu().tolist()
    if group_list_type == "counts":
        if any(int(size) < 0 for size in values) or sum(int(size) for size in values) != m_cap:
            raise ValueError("group_list must contain nonnegative row counts summing to M")
        bounds = []
        start = 0
        for size in values:
            end = start + int(size)
            bounds.append((start, end))
            start = end
        return bounds
    if group_list_type == "prefix":
        bounds = []
        start = 0
        for end in values:
            end_i = int(end)
            if end_i < start:
                raise ValueError(f"expert_prefix must be non-decreasing, got {end_i} after {start}")
            bounds.append((start, end_i))
            start = end_i
        if bounds and bounds[-1][1] > m_cap:
            raise ValueError(f"expert_prefix[-1] ({bounds[-1][1]}) exceeds input.shape[0] ({m_cap})")
        return bounds
    raise ValueError(f"group_list_type must be 'counts' or 'prefix', got {group_list_type!r}")


def group_gemm_fwd(input, weight, group_list, trans_weight, group_list_type="counts", out_buf=None):
    m_cap = input.shape[0]
    n = weight.shape[1 if trans_weight else 2]
    if out_buf is not None:
        out = out_buf[:m_cap] if out_buf.shape[0] > m_cap else out_buf
    else:
        out = input.new_empty((m_cap, n))
    if m_cap == 0 or n == 0:
        if group_list_type == "counts":
            _group_bounds(group_list, group_list_type, m_cap)
        return out
    bounds = _group_bounds(group_list, group_list_type, m_cap)
    if weight.shape[0] == 0 or input.shape[1] == 0:
        if out_buf is None:
            out.zero_()
        return out
    valid = bounds[-1][1] if bounds else 0
    if out_buf is None and valid < m_cap:
        out[valid:].zero_()
    compute_dtype = (
        torch.float32
        if input.device.type == "cpu" and input.dtype in (torch.float16, torch.bfloat16)
        else input.dtype
    )
    for g, (s, e) in enumerate(bounds):
        if e <= s:
            continue
        wg = weight[g].transpose(0, 1) if trans_weight else weight[g]
        out[s:e].copy_((input[s:e].to(compute_dtype) @ wg.to(compute_dtype)).to(input.dtype))
    return out


group_gemm_fwd._supports_prefix_and_out = True


def group_gemm_wgrad_fwd(
    input,
    grad_output,
    group_list,
    trans_weight=False,
    group_list_type="counts",
    out=None,
    accumulate=False,
    output_dtype=None,
):
    lhs, rhs = (grad_output, input) if trans_weight else (input, grad_output)
    m_cap = lhs.shape[0]
    e, m, n = group_list.shape[0], lhs.shape[1], rhs.shape[1]
    resolved_dtype = out.dtype if out is not None else (input.dtype if output_dtype is None else output_dtype)
    if out is None:
        if m_cap == 0 and e > 0 and m > 0 and n > 0:
            if group_list_type == "counts":
                _group_bounds(group_list, group_list_type, m_cap)
            return input.new_zeros((e, m, n), dtype=resolved_dtype)
        out = input.new_empty((e, m, n), dtype=resolved_dtype)
    if e == 0 or m == 0 or n == 0:
        if group_list_type == "counts" and e > 0:
            _group_bounds(group_list, group_list_type, m_cap)
        return out
    if m_cap == 0:
        if group_list_type == "counts":
            _group_bounds(group_list, group_list_type, m_cap)
        if not accumulate:
            out.zero_()
        return out
    bounds = _group_bounds(group_list, group_list_type, m_cap)
    compute_dtype = torch.float32 if input.dtype in (torch.float16, torch.bfloat16) else input.dtype
    for g, (s, end) in enumerate(bounds):
        if end <= s:
            if not accumulate:
                out[g].zero_()
            continue
        prod = lhs[s:end].to(compute_dtype).transpose(0, 1) @ rhs[s:end].to(compute_dtype)
        if accumulate:
            out[g].add_(prod.to(out.dtype))
        else:
            out[g].copy_(prod.to(out.dtype))
    return out


group_gemm_wgrad_fwd._supports_prefix_and_out = True


def group_gemm_bwd(
    grad, input, weight, group_list, trans_weight, need_input, need_weight, group_list_type="counts"
):
    dx = group_gemm_fwd(grad, weight, group_list, not trans_weight, group_list_type) if need_input else None
    dw = (
        group_gemm_wgrad_fwd(
            input,
            grad,
            group_list,
            trans_weight=trans_weight,
            group_list_type=group_list_type,
            out=None,
            accumulate=False,
            output_dtype=weight.dtype,
        )
        if need_weight
        else None
    )
    return dx, dw


def quant_gemm_fwd(input, weight, input_scale, weight_scale, output_dtype, trans_weight):
    weight = weight if trans_weight else weight.mT
    # Match the original INT32-products / FP32-sum reference without allocating
    # its full [M,N,K] intermediate for the inherited large GEMM cases.
    rows = []
    for start in range(0, input.shape[0], 4):
        products = input[start : start + 4].int().unsqueeze(-2) * weight.int()
        rows.append(products.float().sum(dim=-1))
    out = torch.cat(rows) if rows else input.new_empty((0, weight.shape[0]), dtype=torch.float32)
    return (out * input_scale.reshape(-1, 1).float() * weight_scale.float()).to(output_dtype)


def quant_batch_gemm_reduce_sum_fwd(input, weight, x1_scale, x2_scale, trans_weight):
    if trans_weight:
        weight = weight.transpose(1, 2).contiguous()
    out = torch.bmm(input.float(), weight.float())
    out = x2_scale.to(torch.bfloat16)[None, None, :] * out
    out = x1_scale[:, :, None] * out
    reduced = out.new_zeros(out.shape[1:], dtype=torch.bfloat16)
    for batch in out:
        reduced += batch.to(torch.bfloat16)
    return reduced
