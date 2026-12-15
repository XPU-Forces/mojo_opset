"""Quantize index K rows to MXFP4 and write the strided A5 cache planes."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_INDEXER_WIDTH = 128
_GROUP_SIZE = 32
_GROUP_COUNT = _INDEXER_WIDTH // _GROUP_SIZE
_PACKED_WIDTH = _INDEXER_WIDTH // 2
_FOLDED_GROUP_ROWS = 8
_FOLDED_ROW_BYTES = _FOLDED_GROUP_ROWS * (_PACKED_WIDTH + _GROUP_COUNT)
_DENSE_HEADS = 32


def write_mxfp4_indexer_cache(
    x: torch.Tensor,
    slots: torch.Tensor,
    data_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    *,
    dense_query: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    folded: Optional[torch.Tensor] = None,
    implementation: Optional[str] = None,
):
    """Quantize ``x[T,128]`` and write the A5 cache planes in one launch.

    ``slots`` holds int32/int64 ``[T,2]`` page/row coordinates; negative entries
    are skipped. ``data_cache``/``scale_cache`` are uint8 ``[P,R,1,64]`` /
    ``[P,R,1,4]`` planes updated in place, and ``folded`` is the optional uint8
    ``[P,R//8,1,544]`` group view. ``dense_query=(sf, weights)`` formats the
    decode query when its layout matches the contract and returns
    ``(dense_sf, bf16_weights)``; otherwise the call returns ``None``.
    """
    if x.ndim != 2 or x.shape[1] != _INDEXER_WIDTH:
        raise ValueError(f"index K must be [T,{_INDEXER_WIDTH}], got {tuple(x.shape)}")
    if slots.shape != (x.shape[0], 2) or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"slots must be INT32/64[T,2], got {slots.dtype}{tuple(slots.shape)}")
    expected_data_tail = (1, _PACKED_WIDTH)
    expected_scale_tail = (1, _GROUP_COUNT)
    if data_cache.ndim != 4 or tuple(data_cache.shape[2:]) != expected_data_tail:
        raise ValueError(f"data cache must end in {expected_data_tail}, got {tuple(data_cache.shape)}")
    if scale_cache.ndim != 4 or tuple(scale_cache.shape[2:]) != expected_scale_tail:
        raise ValueError(f"scale cache must end in {expected_scale_tail}, got {tuple(scale_cache.shape)}")
    if data_cache.dtype != torch.uint8 or scale_cache.dtype != torch.uint8:
        raise ValueError("A5 index cache data and scale planes must be uint8")
    if folded is not None:
        pages, rows = data_cache.shape[:2]
        if rows % _FOLDED_GROUP_ROWS:
            raise ValueError("A5 index page size must be divisible by eight")
        expected_folded = (pages, rows // _FOLDED_GROUP_ROWS, 1, _FOLDED_ROW_BYTES)
        if (
            folded.shape != expected_folded
            or folded.stride(-1) != 1
            or folded.dtype != torch.uint8
            or folded.device != data_cache.device
        ):
            raise ValueError("A5 folded index cache requires a byte plane with eight K/scale pairs per group")
    heads = 0
    query_sf = weights = None
    if dense_query is not None:
        sf, w = dense_query
        if (
            w.shape == (x.shape[0], _DENSE_HEADS)
            and w.dtype == torch.float32
            and w.is_contiguous()
            and sf.shape in ((*w.shape, 2, 2), (*w.shape, 4))
            and sf.dtype == torch.uint8
            and sf.is_contiguous()
            and sf.storage_offset() % 4 == 0
        ):
            heads = w.shape[1]
            query_sf = sf.view(-1, 4).view(torch.int32)
            weights = w
    _require_inference("write_mxfp4_indexer_cache", x, weights)
    forward, _ = load_impl("write_mxfp4_indexer_cache", implementation)
    return forward(x, slots, data_cache, scale_cache, folded, query_sf, weights, heads)
