"""A2 Triton pack: ``[N, ...]`` + ``lengths[B]`` -> ``[B, Lmax, ...]``."""

import torch
import triton
import triton.language as tl


def _pick_block(total: int) -> int:
    """Deterministic tile size for A2.

    A2 has a large kernel dispatch gap that the autotuner's timing loop counts
    as kernel time, so short rows pick the wrong tile.  Derive BLOCK from the
    row length instead: one wide program for short rows, then a fixed 16384
    up to 32768 elements and 8192 above it.
    """
    if total <= 8192:
        return max(64, 1 << (total - 1).bit_length())
    if total <= 32768:
        return 16384
    return 8192


@triton.jit(do_not_specialize=["D", "Lmax", "B"])
def _pack_seq_kernel(
    x_ptr,
    out_ptr,
    lengths_ptr,
    starts_ptr,
    D,
    Lmax,
    B,
    PAD_VALUE: tl.constexpr,
    PAD_IS_UINT8: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid = tl.program_id(1)

    off = pid * BLOCK + tl.arange(0, BLOCK)
    in_start = tl.load(starts_ptr + pid_b)
    seq_len = tl.load(lengths_ptr + pid_b)

    total = Lmax * D
    n_valid = seq_len * D
    keep = off < total
    copy = off < n_valid

    vals = tl.load(x_ptr + in_start * D + off, mask=copy, other=0)
    if PAD_IS_UINT8:
        pad_vals = tl.full([BLOCK], PAD_VALUE, tl.uint8)
    else:
        pad_vals = tl.full([BLOCK], PAD_VALUE, tl.float32)
    out_vals = tl.where(copy, vals, pad_vals)

    tl.store(out_ptr + pid_b * total + off, out_vals, mask=keep)


def pack_seq_fwd(
    x: torch.Tensor,
    lengths: torch.Tensor,
    pad_value: float | int = -float("inf"),
) -> torch.Tensor:
    """Pack ``x`` ``[N, ...]`` into ``[B, Lmax, ...]`` with ``N == lengths.sum()``."""
    is_uint8 = x.dtype == torch.uint8
    pad_constexpr: int | float = int(pad_value) if is_uint8 else float(pad_value)

    original_shape = x.shape
    x_2d = x.flatten(1)
    D = x_2d.shape[1]
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    B = lengths.numel()
    Lmax = int(lengths.max().item())
    # The kernel reads lengths linearly, so a strided view must be densified.
    lengths_i = lengths.to(torch.int32).contiguous()
    starts = torch.cumsum(lengths_i, 0, dtype=torch.int32) - lengths_i

    out = torch.empty((B, Lmax, D), device=x.device, dtype=x.dtype)

    # A2 rejects a grid dimension of 0, so skip the launch when there is no work.
    if Lmax > 0 and D > 0:
        blk = _pick_block(Lmax * D)
        grid = (B, triton.cdiv(Lmax * D, blk))
        _pack_seq_kernel[grid](
            x_2d,
            out,
            lengths_i,
            starts,
            D,
            Lmax,
            B,
            PAD_VALUE=pad_constexpr,
            PAD_IS_UINT8=is_uint8,
            BLOCK=blk,
            num_warps=4,
            num_stages=2,
        )

    if x.ndim > 2:
        out = out.reshape((B, Lmax) + original_shape[1:])
    return out
