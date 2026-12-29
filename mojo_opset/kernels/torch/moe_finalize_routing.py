"""FP32 reference math for MoE finalize routing."""

import torch


def moe_finalize_routing_fwd(
    expanded_x: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    x1: torch.Tensor | None,
    x2: torch.Tensor | None,
    bias: torch.Tensor | None,
    scales: torch.Tensor | None,
    expert_idx: torch.Tensor | None,
    x: torch.Tensor | None,
    alpha1: torch.Tensor | None,
    alpha2: torch.Tensor | None,
    v: torch.Tensor | None,
    drop_pad_mode: int,
    k: int,
    zero_start: int,
    zero_end: int,
    copy_start: int,
    copy_end: int,
    const_start: int,
    const_end: int,
) -> torch.Tensor:
    hidden_size = expanded_x.shape[-1]
    # FP32 math for low-precision payloads; promote_types keeps FP32 for
    # FP16/BF16/FP32 inputs while letting a +1-tier FP64 golden (upcast
    # inputs) actually compute in FP64, per the accuracy standard.
    compute = torch.promote_types(expanded_x.dtype, torch.float32)
    expanded_2d = expanded_x.reshape(-1, hidden_size)
    num_expanded_rows = expanded_2d.shape[0]
    num_rows = scales.shape[0] if scales is not None else expanded_row_idx.numel() // k
    topk = scales.shape[1] if scales is not None else k
    out = torch.empty(num_rows, hidden_size, dtype=expanded_x.dtype, device=expanded_x.device)
    if num_rows == 0 or hidden_size == 0:
        return out

    rows = torch.arange(num_rows, device=expanded_x.device)
    routes = torch.arange(topk, device=expanded_x.device)
    if drop_pad_mode in (0, 1):
        positions = (routes[:, None] * num_rows + rows[None, :]).reshape(-1)
        token_ids = rows.repeat(topk)
        route_ids = routes.repeat_interleave(num_rows)
    else:
        positions = (rows[:, None] * topk + routes[None, :]).reshape(-1)
        token_ids = rows.repeat_interleave(topk)
        route_ids = routes.repeat(num_rows)

    indices = expanded_row_idx.index_select(0, positions).to(torch.int64)
    valid = (indices >= 0) & (indices < num_expanded_rows)
    safe_indices = indices.clamp_(0, num_expanded_rows - 1)
    values = expanded_2d.index_select(0, safe_indices).to(compute)

    expert = None
    if expert_idx is not None:
        expert = expert_idx.reshape(-1)[token_ids * topk + route_ids].to(torch.int64)
        if bias is not None:
            valid &= (expert >= 0) & (expert < bias.shape[0])

    has_special = x is not None and (
        zero_end > zero_start or copy_end > copy_start or const_end > const_start
    )
    if has_special:
        in_zero = (expert >= zero_start) & (expert < zero_end)
        in_copy = (expert >= copy_start) & (expert < copy_end)
        in_const = (expert >= const_start) & (expert < const_end)
        valid &= ~in_zero
        gather_valid = valid & ~in_copy & ~in_const
        values = torch.where(gather_valid[:, None], values, torch.zeros_like(values))
        x_rows = x.index_select(0, token_ids).to(compute)
        values = torch.where(in_copy[:, None], x_rows, values)
        if alpha1 is not None and const_end > const_start:
            const_rows = max(0, const_end - const_start)
            local = (expert - const_start).clamp_(0, max(const_rows - 1, 0))
            a1 = alpha1.index_select(0, local).to(compute)
            a2 = alpha2.index_select(0, local).to(compute)
            v_rows = v.index_select(0, local).to(compute)
            const_values = a1 * x_rows + a2 * v_rows
            values = torch.where(in_const[:, None], const_values, values)
    else:
        values = torch.where(valid[:, None], values, torch.zeros_like(values))

    if bias is not None:
        bias_rows = bias.index_select(0, expert.clamp_(0, bias.shape[0] - 1)).to(compute)
        values = values + torch.where(valid[:, None], bias_rows, torch.zeros_like(bias_rows))

    if scales is not None:
        weights = scales.reshape(-1)[token_ids * topk + route_ids].to(compute)
        contribution = torch.where(valid[:, None], values * weights[:, None], torch.zeros_like(values))
    else:
        contribution = torch.where(valid[:, None], values, torch.zeros_like(values))

    if drop_pad_mode in (0, 1):
        reduced = contribution.view(topk, num_rows, hidden_size).sum(dim=0)
    else:
        reduced = contribution.view(num_rows, topk, hidden_size).sum(dim=1)

    if x1 is not None:
        reduced = reduced + x1.to(compute)
    if x2 is not None:
        reduced = reduced + x2.to(compute)
    return reduced.to(expanded_x.dtype)
