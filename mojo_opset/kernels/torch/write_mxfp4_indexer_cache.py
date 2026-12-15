"""Eager reference for the MXFP4 index-cache write and dense query formatting."""

import torch

from mojo_opset.kernels.torch.fold_indexer_cache_rows import FOLDED_GROUP_ROWS
from mojo_opset.kernels.torch.fold_indexer_cache_rows import INDEX_KEY_BYTES
from mojo_opset.kernels.torch.fold_indexer_cache_rows import INDEX_SCALE_BYTES

_MIN_AMAX = 6.0 * 2.0**-126
_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_GROUP_SIZE = 32
_INDEXER_WIDTH = 128
_GROUP_COUNT = _INDEXER_WIDTH // _GROUP_SIZE


def _e8m0_exponents(x_fp32):
    """``[..., 128]`` fp32 -> ``[..., 4]`` uint8 E8M0 exponent bytes."""
    groups = x_fp32.reshape(*x_fp32.shape[:-1], _GROUP_COUNT, _GROUP_SIZE)
    amax = groups.abs().amax(dim=-1)
    scale = torch.maximum(amax, torch.full_like(amax, _MIN_AMAX)) / 6.0
    bits = scale.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    exponent = exponent + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return exponent.clamp(1, 254).to(torch.uint8)


def _quantize_mxfp4(x):
    """``[T, 128]`` -> ``(data uint8 [T, 64], scale uint8 [T, 4])``."""
    xf = x.to(torch.float32)
    exponent = _e8m0_exponents(xf)
    e8m0 = (exponent.to(torch.int32) << 23).view(torch.float32)
    q = xf.reshape(*xf.shape[:-1], _GROUP_COUNT, _GROUP_SIZE) / e8m0.unsqueeze(-1)
    magnitude = q.abs().clamp(max=6.0)
    code = torch.zeros(magnitude.shape, dtype=torch.uint8, device=q.device)
    for threshold in _THRESHOLDS:
        code += (magnitude > threshold).to(torch.uint8)
    codes = (code | ((q < 0).to(torch.uint8) << 3)).reshape(*xf.shape[:-1], _INDEXER_WIDTH)
    pairs = codes.reshape(*xf.shape[:-1], _INDEXER_WIDTH // 2, 2)
    return (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous(), exponent.contiguous()


def write_mxfp4_indexer_cache_fwd(x, slots, data_cache, scale_cache, folded, query_sf, weights, heads):
    """Quantize ``x`` and scatter the packed rows into the cache planes."""
    data_row, scale_row = _quantize_mxfp4(x)
    for token, (page, slot) in enumerate(slots.cpu().tolist()):
        if page < 0 or slot < 0:
            continue
        data_cache[page, slot, 0] = data_row[token]
        scale_cache[page, slot, 0] = scale_row[token]
        if folded is not None:
            group, lane = divmod(slot, FOLDED_GROUP_ROWS)
            key_start = lane * INDEX_KEY_BYTES
            scale_start = FOLDED_GROUP_ROWS * INDEX_KEY_BYTES + lane * INDEX_SCALE_BYTES
            folded[page, group, 0, key_start : key_start + INDEX_KEY_BYTES] = data_row[token]
            folded[page, group, 0, scale_start : scale_start + INDEX_SCALE_BYTES] = scale_row[token]
    if not heads:
        return None
    words = query_sf.reshape(-1).to(torch.int32)
    low = (words & 0xFFFF).to(torch.int16)
    high = ((words >> 16) & 0xFFFF).to(torch.int16)
    numel = low.numel()
    dense_sf = torch.empty_strided((numel, 2), (1, numel), dtype=torch.int16, device=weights.device)
    dense_sf[:, 0] = low
    dense_sf[:, 1] = high
    return dense_sf, weights.to(torch.bfloat16).contiguous()
