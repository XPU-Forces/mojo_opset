import torch


def topk_infer_fwd(
    input,
    topk,
    sorted,
    end,
    indices_type,
    sorted_index,
    output_idx,
    output_idx_offset,
    idx_oob_fill_value,
    value_oob_fill_value,
    return_value,
    abort_when_nan_found,
):
    def aligned_output(dtype, alignment):
        return torch.empty_strided(
            (input.shape[0], topk),
            ((topk + alignment - 1) // alignment * alignment, 1),
            device=input.device,
            dtype=dtype,
        )

    if input.ndim != 2 or input.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("topk_infer requires 2D BF16 or FP32 rows")
    if not 1 <= topk <= 4096:
        raise ValueError("topk must be in [1,4096]")

    batch, width = input.shape
    lengths = end if end is not None else torch.full((batch,), width, device=input.device, dtype=torch.int32)
    valid = torch.arange(width, device=input.device)[None, :] < lengths[:, None]
    nan_rows = (input.isnan() & valid).any(dim=-1)
    if abort_when_nan_found and bool(nan_rows.any()):
        raise RuntimeError("topk_infer: NaN in a valid input row")

    # Use FP32 argsort to avoid CANN 9.1.T103 TopK overruns on tied BF16 scores
    # and keep valid -inf entries ahead of the masked suffix when values tie.
    scores = input.float().masked_fill(~valid, float("-inf"))
    selected = scores.argsort(dim=-1, descending=True, stable=True)[:, :min(topk, width)]
    index = torch.full((batch, topk), idx_oob_fill_value, device=input.device, dtype=torch.int64)
    index[:, :selected.shape[1]] = selected

    columns = torch.arange(topk, device=input.device, dtype=torch.int64)[None, :]
    short_rows = (lengths <= topk)[:, None]
    if not sorted:
        index = torch.where(short_rows, columns, index)
    selected_valid = columns < lengths[:, None]
    index = torch.where(selected_valid, index, idx_oob_fill_value)

    values = None
    if return_value:
        values = torch.full((batch, topk), value_oob_fill_value, device=input.device, dtype=input.dtype)
        if width:
            gathered = input.gather(1, index.clamp(0, width - 1))
            values = torch.where(selected_valid, gathered, values)

    if output_idx_offset is not None:
        index = torch.where(selected_valid, index + output_idx_offset[:, None].long(), index)

    if sorted_index:
        ordered, permutation = index.sort(dim=-1)
        long_rows = (lengths > topk)[:, None]
        index = torch.where(long_rows, ordered, index)
        if return_value:
            values = torch.where(long_rows, values.gather(1, permutation), values)

    index = torch.where(nan_rows[:, None], 0x3f3f3f3f, index)
    if return_value:
        values = torch.where(nan_rows[:, None], float("nan"), values)

    idx_align = 4 if indices_type == torch.int64 else 8
    indices = output_idx if output_idx is not None else aligned_output(indices_type, idx_align)
    indices.copy_(index.to(indices_type))
    if return_value:
        result = aligned_output(input.dtype, 32 // input.element_size())
        result.copy_(values)
        values = result
    return values, indices
