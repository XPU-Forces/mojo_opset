"""Ascend A2 Triton: mask ``[B, T]`` -> ``cu_seqlens[B + 1]``.

Upstream is ``F.pad(lens.cumsum(0, dtype), (1, 0))``. Two scan strategies:

* ``B <= 256``: one program scans the whole vector in a single launch.
* ``B > 256``: a block scan with ``BLOCK=256``. Programs write local cumsums and
  one block sum each; a second launch adds the exclusive prefix of block sums.
  ``tl.cumsum`` is scalarised on Ascend, so a 256-lane block is much cheaper
  than a 1024-lane one (B=4096: 8.6us vs 18.3us; single program: 63.0us).

Both paths write ``cu_seqlens[1 : B + 1]`` directly and emit the leading zero,
so no ``F.pad`` copy is needed.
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
    csum = tl.cumsum(vals, 0)
    if OUT_INT64:
        tl.store(out_ptr + 1 + offs, csum.to(tl.int64), mask=offs < B)
    else:
        tl.store(out_ptr + 1 + offs, csum, mask=offs < B)
    tl.store(out_ptr, 0)


@triton.jit(do_not_specialize=["B"])
def _scan_local_kernel(
    lens_ptr,       # *int32 [B], overwritten with the local cumsum
    block_sum_ptr,  # *int32 [nblocks]
    B,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(lens_ptr + offs, mask=offs < B, other=0)
    tl.store(lens_ptr + offs, tl.cumsum(vals, 0), mask=offs < B)
    tl.store(block_sum_ptr + pid, tl.sum(vals, 0))


@triton.jit(do_not_specialize=["B", "NBLK"])
def _scan_block_offset_kernel(
    local_ptr,      # *int32 [B]
    block_sum_ptr,  # *int32 [nblocks]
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

    if OUT_INT64:
        tl.store(out_ptr + 1 + offs, (vals + base).to(tl.int64), mask=offs < B)
    else:
        tl.store(out_ptr + 1 + offs, vals + base, mask=offs < B)
    if pid == 0:
        tl.store(out_ptr, 0)


def prepare_cu_seqlens_from_mask_fwd(
    mask: torch.Tensor,
    dtype: torch.dtype | None = torch.int32,
) -> torch.Tensor:
    """Return ``cu_seqlens[B + 1]`` with a leading zero."""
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
    block_sum = torch.empty(nblk, device=mask.device, dtype=torch.int32)
    nblk_max = 1 << (nblk - 1).bit_length()

    _scan_local_kernel[(nblk,)](
        lens,
        block_sum,
        B,
        BLOCK=_SCAN_BLOCK,
        num_warps=1,
    )
    _scan_block_offset_kernel[(nblk,)](
        lens,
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
