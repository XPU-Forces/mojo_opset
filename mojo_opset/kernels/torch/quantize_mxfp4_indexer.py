"""Eager reference for the MXFP4 indexer query quantizer.

The reference follows the operator contract rather than the Triton kernel: each row of 128
values is split into four groups of 32, each group is scaled by
``ceil(log2(max(amax, 6*2^-126) / 6))`` expressed as an E8M0 exponent, and every value is
rounded to the E2M1 grid with a lower-code tie break (a value exactly on a threshold takes
the smaller code). Negative values keep a sign bit, including those rounded to zero.
"""

import torch

_INDEXER_WIDTH = 128
_GROUP_SIZE = 32
_GROUP_COUNT = _INDEXER_WIDTH // _GROUP_SIZE
_PACKED_WIDTH = _INDEXER_WIDTH // 2
_MIN_AMAX = 6.0 * 2.0**-126
_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _e8m0_exponents(x_fp32: torch.Tensor) -> torch.Tensor:
    groups = x_fp32.reshape(*x_fp32.shape[:-1], _GROUP_COUNT, _GROUP_SIZE)
    amax = groups.abs().amax(dim=-1)
    scale = torch.maximum(amax, torch.full_like(amax, _MIN_AMAX)) / 6.0
    bits = scale.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    exponent = exponent + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return exponent.clamp(1, 254).to(torch.uint8)


def _fp4_codes(q: torch.Tensor) -> torch.Tensor:
    magnitude = q.abs().clamp(max=6.0)
    code = torch.zeros(magnitude.shape, dtype=torch.uint8, device=q.device)
    for threshold in _THRESHOLDS:
        code += (magnitude > threshold).to(torch.uint8)
    return code | ((q < 0).to(torch.uint8) << 3)


def quantize_mxfp4_indexer_fwd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_fp32 = x.to(torch.float32).contiguous()
    exponent = _e8m0_exponents(x_fp32)
    e8m0 = (exponent.to(torch.int32) << 23).view(torch.float32)
    scaled = x_fp32.reshape(*x_fp32.shape[:-1], _GROUP_COUNT, _GROUP_SIZE) / e8m0.unsqueeze(-1)
    codes = _fp4_codes(scaled).reshape(*x_fp32.shape[:-1], _INDEXER_WIDTH)
    pairs = codes.reshape(*x_fp32.shape[:-1], _PACKED_WIDTH, 2)
    data = (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    return data, exponent.contiguous()
