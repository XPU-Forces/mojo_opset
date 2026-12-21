"""MoE finalize routing: combine routed expert outputs with residual and bias."""

import operator

from typing import List
from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# FP64 is a reference-path-only dtype: the explicit CPU torch implementation
# accepts it for +1-tier golden accuracy checks (the standard maps FP32
# operators to an FP64 golden); accelerator kernels stay FP16/BF16/FP32.
_GOLDEN_DTYPE = torch.float64


def _normalize_range(name, value):
    if value is None:
        return -1, -1
    if len(value) != 2:
        raise ValueError(f"{name} must contain [start, end), got {value!r}")
    try:
        start, end = (operator.index(item) for item in value)
    except TypeError:
        raise TypeError(f"{name} values must be integers") from None
    # The reference treats [-1, -1] and empty/inverted ranges as "no such
    # experts"; keep that sentinel behavior instead of rejecting the call.
    if start < 0 or end <= start:
        return -1, -1
    return start, end


def _check_optional_tensor(name, tensor, shape, dtype, device):
    if tensor is None:
        return
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor or None")
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} shape {tuple(tensor.shape)} must be {tuple(shape)}")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} dtype {tensor.dtype} must match expanded_x dtype {dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on the expanded_x device")


def moe_finalize_routing(
    expanded_x: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    x1: Optional[torch.Tensor] = None,
    x2: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
    expert_idx: Optional[torch.Tensor] = None,
    x: Optional[torch.Tensor] = None,
    alpha1: Optional[torch.Tensor] = None,
    alpha2: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    drop_pad_mode: int = 0,
    zero_expert_range: Optional[List[int]] = None,
    copy_expert_range: Optional[List[int]] = None,
    constant_expert_range: Optional[List[int]] = None,
    k: int = 1,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Fuse the MoE epilogue: gather routes, add residual/bias and reduce.

    ``expanded_x`` is the 2D drop-less grouped-GEMM output ``[NUM_ROWS*K, H]``
    or the 3D drop-pad layout ``[E, C, H]`` for ``drop_pad_mode`` 1/3.
    ``expanded_row_idx`` is an INT32 route map; modes 0/1 index it as
    ``[k * NUM_ROWS + row]`` (column-major), modes 2/3 as
    ``[row * K + k]`` (row-major). Mode 1/3 skips ``-1`` dropped slots.

    The output follows the AscendC ``MoeFinalizeRoutingV2`` formula::

        out = x1 + x2
              + sum_k scales[row, k]
                    * (expanded_x[expanded_row_idx] + bias[expert_idx[row, k]])

    ``x1``/``x2`` are optional shared-expert residuals, ``bias`` requires
    ``expert_idx``. V4 special experts are supported: ``zero_expert_range``
    skips a route, ``copy_expert_range`` replaces the gathered row with
    ``x[row]`` and ``constant_expert_range`` uses
    ``alpha1 * x[row] + alpha2 * v``. Ranges are ``[start, end)`` and may not
    overlap. ``scales`` is optional; without it ``k`` gives the unweighted
    Top-K size. Inference only; there is no backward.

    ``drop_pad_mode`` is 0..3, ``scales`` may use a different floating dtype
    from ``expanded_x``, and the output is a contiguous ``[NUM_ROWS, H]``
    tensor with ``expanded_x``'s dtype. FP64 payloads are accepted only by
    the explicit CPU ``torch`` reference (+1-tier golden checks); accelerator
    kernels support FP16/BF16/FP32.
    """

    _require_inference(
        "moe_finalize_routing", expanded_x, expanded_row_idx, x1, x2, bias, scales,
        expert_idx, x, alpha1, alpha2, v,
    )
    if not isinstance(expanded_x, torch.Tensor) or not isinstance(expanded_row_idx, torch.Tensor):
        raise TypeError("expanded_x and expanded_row_idx must be torch.Tensor")
    if expanded_x.dtype not in _SUPPORTED_DTYPES and not (
        expanded_x.dtype is _GOLDEN_DTYPE and implementation == "torch"
    ):
        raise TypeError(f"expanded_x must be FP16, BF16 or FP32, got {expanded_x.dtype}")
    if expanded_row_idx.dtype != torch.int32:
        raise TypeError(f"expanded_row_idx must be int32, got {expanded_row_idx.dtype}")
    if expanded_row_idx.device != expanded_x.device:
        raise ValueError("expanded_row_idx must be on the expanded_x device")
    if expanded_row_idx.ndim != 1:
        raise ValueError(f"expanded_row_idx must be 1D, got {tuple(expanded_row_idx.shape)}")

    drop_pad_mode = 0 if drop_pad_mode is None else drop_pad_mode
    k = 1 if k is None else k
    try:
        drop_pad_mode = operator.index(drop_pad_mode)
        k = operator.index(k)
    except TypeError:
        raise TypeError("drop_pad_mode and k must be integers") from None
    if drop_pad_mode not in (0, 1, 2, 3):
        raise ValueError(f"drop_pad_mode must be in [0, 3], got {drop_pad_mode}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    drop_pad = drop_pad_mode in (1, 3)
    if drop_pad:
        if expanded_x.ndim != 3:
            raise ValueError(f"expanded_x must be 3D [E, C, H] for drop_pad_mode={drop_pad_mode}")
        num_experts, capacity, hidden_size = expanded_x.shape
        num_expanded_rows = num_experts * capacity
    else:
        if expanded_x.ndim != 2:
            raise ValueError(f"expanded_x must be 2D [NUM_ROWS*K, H] for drop_pad_mode={drop_pad_mode}")
        num_expanded_rows, hidden_size = expanded_x.shape

    if scales is not None:
        if not isinstance(scales, torch.Tensor):
            raise TypeError("scales must be a torch.Tensor or None")
        if scales.ndim != 2:
            raise ValueError(f"scales must be 2D, got {tuple(scales.shape)}")
        if scales.dtype not in _SUPPORTED_DTYPES and not (
            scales.dtype is _GOLDEN_DTYPE and implementation == "torch"
        ):
            raise TypeError(f"scales must be FP16, BF16 or FP32, got {scales.dtype}")
        if scales.device != expanded_x.device:
            raise ValueError("scales must be on the expanded_x device")
        num_rows, topk = scales.shape
        if k > 1 and k != topk:
            raise ValueError(f"k({k}) must equal scales.shape[1]({topk})")
        if not 1 <= topk <= 512:
            raise ValueError(f"Top-K must be in [1, 512], got {topk}")
        if expanded_row_idx.numel() != num_rows * topk:
            raise ValueError(
                f"expanded_row_idx length {expanded_row_idx.numel()} must equal "
                f"NUM_ROWS * K = {num_rows * topk}"
            )
    else:
        topk = k
        if not 1 <= topk <= 512:
            raise ValueError(f"k must be in [1, 512], got {topk}")
        if expanded_row_idx.numel() % topk:
            raise ValueError(
                f"expanded_row_idx length {expanded_row_idx.numel()} must be divisible by k({topk})"
            )
        num_rows = expanded_row_idx.numel() // topk

    if num_rows and not num_expanded_rows:
        raise ValueError("expanded_x must have at least one row when NUM_ROWS > 0")
    if x2 is not None and x1 is None:
        raise ValueError("x2 requires x1")
    dtype, device = expanded_x.dtype, expanded_x.device
    _check_optional_tensor("x1", x1, (num_rows, hidden_size), dtype, device)
    _check_optional_tensor("x2", x2, (num_rows, hidden_size), dtype, device)
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError("bias must be a torch.Tensor or None")
        if bias.ndim != 2 or bias.shape[1] != hidden_size:
            raise ValueError(f"bias must be [E, {hidden_size}], got {tuple(bias.shape)}")
        if bias.dtype != dtype:
            raise TypeError("bias dtype must match expanded_x")
        if bias.device != device:
            raise ValueError("bias must be on the expanded_x device")
    if expert_idx is not None:
        if not isinstance(expert_idx, torch.Tensor):
            raise TypeError("expert_idx must be a torch.Tensor or None")
        if tuple(expert_idx.shape) != (num_rows, topk):
            raise ValueError(f"expert_idx shape {tuple(expert_idx.shape)} must be {(num_rows, topk)}")
        if expert_idx.dtype != torch.int32 or expert_idx.device != device:
            raise TypeError("expert_idx must be int32 on the expanded_x device")
    if bias is not None and expert_idx is None:
        raise ValueError("bias requires expert_idx")

    zero_start, zero_end = _normalize_range("zero_expert_range", zero_expert_range)
    copy_start, copy_end = _normalize_range("copy_expert_range", copy_expert_range)
    const_start, const_end = _normalize_range("constant_expert_range", constant_expert_range)
    ranges = ((zero_start, zero_end), (copy_start, copy_end), (const_start, const_end))
    for index, (left_start, left_end) in enumerate(ranges):
        if left_end <= left_start:
            continue
        for right_start, right_end in ranges[index + 1 :]:
            if right_end > right_start and max(left_start, right_start) < min(left_end, right_end):
                raise ValueError("zero/copy/constant expert ranges must not overlap")

    if any(end > start for start, end in ranges) and (x is None or expert_idx is None):
        raise ValueError("special expert ranges require x and expert_idx")
    _check_optional_tensor("x", x, (num_rows, hidden_size), dtype, device)
    const_rows = const_end - const_start if const_end > const_start else 0
    if const_rows:
        _check_optional_tensor("alpha1", alpha1, (const_rows, hidden_size), dtype, device)
        _check_optional_tensor("alpha2", alpha2, (const_rows, hidden_size), dtype, device)
        _check_optional_tensor("v", v, (const_rows, hidden_size), dtype, device)
        if alpha1 is None or alpha2 is None or v is None:
            raise ValueError("constant_expert_range requires alpha1, alpha2 and v")

    forward, _ = load_impl("moe_finalize_routing", implementation)
    return forward(
        expanded_x,
        expanded_row_idx,
        x1,
        x2,
        bias,
        scales,
        expert_idx,
        x,
        alpha1,
        alpha2,
        v,
        drop_pad_mode,
        k,
        zero_start,
        zero_end,
        copy_start,
        copy_end,
        const_start,
        const_end,
    )
