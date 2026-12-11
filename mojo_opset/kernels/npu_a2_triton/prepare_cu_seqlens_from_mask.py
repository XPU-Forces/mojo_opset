"""Ascend A2 Triton: mask ``[B, T]`` -> ``cu_seqlens[B + 1]``.

Upstream is ``F.pad(lens.cumsum(0, dtype), (1, 0))``. Two scan strategies:

* ``B <= 256``: one program scans the whole vector in a single launch.
* ``B > 256``: a block scan with ``BLOCK=256``. Programs write local cumsums and
  one block sum each; a second launch adds the exclusive prefix of block sums.
  ``tl.cumsum`` is scalarised on Ascend, so a 256-lane block is much cheaper
  than a 1024-lane one (B=4096: 8.6us vs 18.3us; single program: 63.0us).

The scan runs in int64 when the output is int64, so a total token count above
2^31 matches the upstream ``cumsum(dtype=int64)`` contract.
"""

import torch
import triton
import triton.language as tl

from .prepare_lens_from_mask import prepare_lens_from_mask_fwd

_SINGLE_MAX_B = 256
_SCAN_BLOCK = 256


@triton.jit(do_not_specialize=["B"])
def _prepend_scan_single_kernel(
    lens_ptr,   # *int32 [B]
    out_ptr,    # *int32 / *int64 [B + 1]
    B,
    BLOCK: tl.constexpr,
    OUT_INT64: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    vals = tl.load(lens_ptr + offs, mask=offs < B, other=0)
    if OUT_INT64:
        csum = tl.cumsum(vals.to(tl.int64), 0)
        tl.store(out_ptr + 1 + offs, csum, mask=offs < B)
    else:
        csum = tl.cumsum(vals, 0)
        tl.store(out_ptr + 1 + offs, csum, mask=offs < B)
    tl.store(out_ptr, 0)


@triton.jit(do_not_specialize=["B"])
def _scan_local_kernel(
    lens_ptr,       # *int32 [B]
    local_ptr,      # *int32 / *int64 [B], local cumsum
    block_sum_ptr,  # *int32 / *int64 [nblocks]
    B,
    BLOCK: tl.constexpr,
    OUT_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(lens_ptr + offs, mask=offs < B, other=0)
    if OUT_INT64:
        vals64 = vals.to(tl.int64)
        tl.store(local_ptr + offs, tl.cumsum(vals64, 0), mask=offs < B)
        tl.store(block_sum_ptr + pid, tl.sum(vals64, 0))
    else:
        tl.store(local_ptr + offs, tl.cumsum(vals, 0), mask=offs < B)
        tl.store(block_sum_ptr + pid, tl.sum(vals, 0))


@triton.jit(do_not_specialize=["B", "NBLK"])
def _scan_block_offset_kernel(
    local_ptr,      # *int32 / *int64 [B]
    block_sum_ptr,  # *int32 / *int64 [nblocks]
    out_ptr,        # *int32 / *int64 [B + 1]
    B,
    NBLK,
    BLOCK: tl.constexpr,
    NBLK_MAX: tl.constexpr,
    OUT_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(local_ptr + offs, mask=offs < B, other=0)

    j = tl.arange(0, NBLK_MAX)
    prev = tl.load(block_sum_ptr + j, mask=j < pid, other=0)
    base = tl.sum(prev, 0)

    tl.store(out_ptr + 1 + offs, vals + base, mask=offs < B)
    if pid == 0:
        tl.store(out_ptr, 0)


def _prepare_cu_seqlens_from_mask_impl(
    mask: torch.Tensor,
    dtype: torch.dtype | None = torch.int32,
) -> torch.Tensor:
    if dtype is None:
        dtype = torch.int32
    if dtype not in (torch.int32, torch.int64):
        raise ValueError("triton path supports int32/int64 output only")

    lens = prepare_lens_from_mask_fwd(mask).reshape(-1)
    B = lens.numel()
    out = torch.empty(B + 1, device=mask.device, dtype=dtype)
    if B == 0:
        return out.zero_()

    out_int64 = dtype == torch.int64
    if B <= _SINGLE_MAX_B:
        block = max(16, 1 << (B - 1).bit_length())
        _prepend_scan_single_kernel[(1,)](
            lens,
            out,
            B,
            BLOCK=block,
            OUT_INT64=out_int64,
            num_warps=1,
        )
        return out

    nblk = triton.cdiv(B, _SCAN_BLOCK)
    nblk_max = 1 << (nblk - 1).bit_length()
    if out_int64:
        local = torch.empty(B, device=mask.device, dtype=torch.int64)
        block_sum = torch.empty(nblk, device=mask.device, dtype=torch.int64)
    else:
        local = lens
        block_sum = torch.empty(nblk, device=mask.device, dtype=torch.int32)

    _scan_local_kernel[(nblk,)](
        lens,
        local,
        block_sum,
        B,
        BLOCK=_SCAN_BLOCK,
        OUT_INT64=out_int64,
        num_warps=1,
    )
    _scan_block_offset_kernel[(nblk,)](
        local,
        block_sum,
        out,
        B,
        nblk,
        BLOCK=_SCAN_BLOCK,
        NBLK_MAX=nblk_max,
        OUT_INT64=out_int64,
        num_warps=1,
    )
    return out


@torch.library.custom_op("mojo_npu_triton_a2::prepare_cu_seqlens_from_mask_fwd", mutates_args=())
def prepare_cu_seqlens_from_mask_fwd(
    mask: torch.Tensor,
    dtype: torch.dtype | None = torch.int32,
) -> torch.Tensor:
    """Return ``cu_seqlens[B + 1]`` with a leading zero."""
    return _prepare_cu_seqlens_from_mask_impl(mask, dtype)


@prepare_cu_seqlens_from_mask_fwd.register_fake
def _(mask: torch.Tensor, dtype: torch.dtype | None = torch.int32) -> torch.Tensor:
    out_dtype = torch.int32 if dtype is None else dtype
    return torch.empty((mask.shape[0] + 1,), dtype=out_dtype, device=mask.device)
