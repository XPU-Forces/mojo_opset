"""Ascend A5 Triton: mask ``[B, T]`` -> ``cu_seqlens[B + 1]``.

Implements ``F.pad(lens.cumsum(0, dtype), (1, 0))`` with two kernels: the row-sum
kernel from :mod:`prepare_lens_from_mask`, then a single-program prefix sum over
the ``B`` lens. The scan is integer-exact; ``B`` is small for varlen attention
masks, so one program is enough. ``BLOCK_B`` is autotuned per ``B``.

The scan runs in int64 when the output is int64, so a total token count above
2^31 matches the upstream ``cumsum(dtype=int64)`` contract.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from .prepare_lens_from_mask import prepare_lens_from_mask_fwd

_CU_CONFIGS = [
    triton.Config({"BLOCK_B": block}, num_warps=4, num_stages=1)
    for block in [8, 16, 32, 64, 128, 256, 512, 1024]
]


@triton.autotune(configs=_CU_CONFIGS, key=["B"])
@triton.jit(do_not_specialize=["B"])
def _cu_seqlens_kernel(
    lens_ptr,   # *int32 [B]
    cu_ptr,     # *int32 / *int64 [B + 1]
    B,
    BLOCK_B: tl.constexpr,
    OUT_INT64: tl.constexpr,
):
    if OUT_INT64:
        carry = tl.zeros([1], dtype=tl.int64)
        for b0 in range(0, B, BLOCK_B):
            offs = b0 + tl.arange(0, BLOCK_B)
            keep = offs < B
            v = tl.load(lens_ptr + offs, mask=keep, other=0).to(tl.int64)
            cs = tl.cumsum(v, axis=0) + carry
            tl.store(cu_ptr + 1 + offs, cs, mask=keep)
            carry += tl.sum(v, axis=0)
    else:
        carry = tl.zeros([1], dtype=tl.int32)
        for b0 in range(0, B, BLOCK_B):
            offs = b0 + tl.arange(0, BLOCK_B)
            keep = offs < B
            v = tl.load(lens_ptr + offs, mask=keep, other=0)
            cs = tl.cumsum(v, axis=0) + carry
            tl.store(cu_ptr + 1 + offs, cs, mask=keep)
            carry += tl.sum(v, axis=0)
    tl.store(cu_ptr, 0)


def _prepare_cu_seqlens_from_mask_impl(
    mask: torch.Tensor,
    dtype: Optional[torch.dtype] = torch.int32,
) -> torch.Tensor:
    if dtype is None:
        dtype = torch.int32
    if dtype not in (torch.int32, torch.int64):
        raise ValueError("triton path supports int32/int64 output only")

    lens = prepare_lens_from_mask_fwd(mask).reshape(-1)
    B = lens.numel()
    cu = torch.empty(B + 1, device=mask.device, dtype=dtype)
    if B == 0:
        return cu.zero_()
    _cu_seqlens_kernel[(1,)](lens, cu, B, OUT_INT64=dtype == torch.int64)
    return cu


@torch.library.custom_op("mojo_npu_triton_a5::prepare_cu_seqlens_from_mask_fwd", mutates_args=())
def prepare_cu_seqlens_from_mask_fwd(
    mask: torch.Tensor,
    dtype: Optional[torch.dtype] = torch.int32,
) -> torch.Tensor:
    """Return ``cu_seqlens[B + 1]`` with a leading zero."""
    return _prepare_cu_seqlens_from_mask_impl(mask, dtype)


@prepare_cu_seqlens_from_mask_fwd.register_fake
def _(mask: torch.Tensor, dtype: Optional[torch.dtype] = torch.int32) -> torch.Tensor:
    out_dtype = torch.int32 if dtype is None else dtype
    return torch.empty((mask.shape[0] + 1,), dtype=out_dtype, device=mask.device)
