"""A5 Triton pack: ``[N, ...]`` + ``lengths[B]`` -> ``[B, Lmax, ...]``."""

import torch
import triton
import triton.language as tl

# One program owns a contiguous BLOCK slice of a sequence's Lmax * D slab.
_PACK_CONFIGS = [triton.Config({"BLOCK": block}, num_warps=4, num_stages=2) for block in (512, 1024, 2048, 4096, 8192)]


@triton.autotune(configs=_PACK_CONFIGS, key=["B", "D", "Lmax"])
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

        def grid(meta):
            return (B, triton.cdiv(Lmax * D, meta["BLOCK"]))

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
        )

    if x.ndim > 2:
        out = out.reshape((B, Lmax) + original_shape[1:])
    return out
