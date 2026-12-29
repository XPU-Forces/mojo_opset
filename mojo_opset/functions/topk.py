import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def topk_infer(
    input,
    topk,
    sorted=False,
    begin=None,
    end=None,
    indices_type=torch.int32,
    sorted_index=False,
    hint=None,
    output_idx=None,
    output_idx_offset=None,
    idx_oob_fill_value=2147483647,
    value_oob_fill_value=float("-inf"),
    return_value=True,
    abort_when_nan_found=True,
    *,
    implementation=None,
):
    """Forward-only TopK for BF16 and FP32 rows.

    BF16 supports K=1..4096, N<2**21, stride(1)=1, 32-byte-aligned row strides,
    sorted=False, and int32 indices.

    FP32 supports K=1..4096, N<2**21, stride(1)=1, indices_type in
    {int32, int64}, sorted (descending by value; requires return_value=True) or
    sorted_index (ascending by index; mutually exclusive with sorted), end[B],
    output_idx_offset[B], return_value=False, and K>N with padding.
    Small-axis FP32 (N=1..1024, K=1..min(N,32), sorted=True, int64 indices,
    return_value=True, without end/offsets/sorted_index) uses a specialized
    rescan path that does not require 32-byte input row alignment and breaks
    ties by smaller index. Other FP32 shapes/options require 32-byte-aligned
    input row strides and do not guarantee smaller-index tie-breaking.

    Outputs have 32-byte-aligned row strides and may be noncontiguous. With
    end[B], callers must ensure 0 <= end <= N. Short rows retain input order
    when sorted=False (or descending value order when sorted=True) and are
    padded; offsets apply only to valid indices. Autograd is unsupported.
    NaNs in the valid range abort the native kernel by default; False writes
    index sentinel 0x3f3f3f3f for the entire affected row; its values are
    unspecified.
    """
    _require_inference("topk_infer", input)
    if begin is not None or hint is not None:
        raise NotImplementedError("topk_infer does not support begin or hint")
    if sorted and sorted_index:
        raise NotImplementedError("topk_infer does not support sorted=True with sorted_index=True")
    if sorted and not return_value:
        raise NotImplementedError("topk_infer requires return_value=True when sorted=True")
    if input.dtype == torch.float32:
        if input.ndim != 2 or not 0 <= input.shape[1] < 2**21 or not 1 <= topk <= 4096:
            raise ValueError("FP32 topk_infer requires [B,N], N<2**21 and K=1..4096")
        if indices_type not in (torch.int32, torch.int64):
            raise NotImplementedError("FP32 topk_infer requires int32 or int64 indices")
    elif sorted or indices_type != torch.int32:
        raise NotImplementedError("topk_infer currently requires sorted=False and int32 indices for BF16")
    forward, _ = load_impl("topk_infer", implementation)
    return forward(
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
    )
