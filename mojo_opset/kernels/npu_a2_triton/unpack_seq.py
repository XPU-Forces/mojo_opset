"""A2 Triton unpack: ``[B, Lmax, ...]`` + ``lengths[B]`` -> ``[N, ...]``."""

import torch
import triton
import triton.language as tl


def _pick_block(total: int) -> int:
    """Deterministic tile size for A2 (see ``pack_seq._pick_block``)."""
    if total <= 8192:
        return max(64, 1 << (total - 1).bit_length())
    if total <= 32768:
        return 16384
    return 8192


@triton.jit(do_not_specialize=["Lmax", "D", "B"])
def _unpack_seq_kernel(
    packed_ptr,
    out_ptr,
    lengths_ptr,
    starts_ptr,
    Lmax,
    D,
    B,
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid = tl.program_id(1)

    off = pid * BLOCK + tl.arange(0, BLOCK)
    in_start = tl.load(starts_ptr + pid_b)
    seq_len = tl.load(lengths_ptr + pid_b)

    n_valid = seq_len * D
    keep = off < n_valid

    vals = tl.load(packed_ptr + pid_b * Lmax * D + off, mask=keep, other=0)
    tl.store(out_ptr + in_start * D + off, vals, mask=keep)


def unpack_seq_fwd(
    packed_tensor: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Unpack ``[B, Lmax, ...]`` to ``[N, ...]`` with ``N == lengths.sum()``."""
    original_shape = packed_tensor.shape
    packed_2d = packed_tensor.flatten(2)
    D = packed_2d.shape[2]
    if not packed_2d.is_contiguous():
        packed_2d = packed_2d.contiguous()

    B, Lmax = packed_2d.shape[0], packed_2d.shape[1]
    # The kernel reads lengths linearly, so a strided view must be densified.
    lengths_i = lengths.to(torch.int32).contiguous()
    N = int(lengths_i.sum().item())
    starts = torch.cumsum(lengths_i, 0, dtype=torch.int32) - lengths_i

    out = torch.empty((N, D), device=packed_tensor.device, dtype=packed_tensor.dtype)

    # A2 rejects a grid dimension of 0, so skip the launch when there is no work.
    if Lmax > 0 and D > 0:
        blk = _pick_block(Lmax * D)
        grid = (B, triton.cdiv(Lmax * D, blk))
        _unpack_seq_kernel[grid](
            packed_2d,
            out,
            lengths_i,
            starts,
            Lmax,
            D,
            B,
            BLOCK=blk,
            num_warps=4,
            num_stages=2,
        )

    if packed_tensor.ndim > 3:
        out = out.reshape((N,) + original_shape[2:])
    return out
