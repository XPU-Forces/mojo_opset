"""Ascend A5 Triton: mask ``[..., T]`` -> per-row valid lengths ``[...]`` (int32).

Implements ``mask.sum(dim=-1, dtype=torch.int32)``. One program owns ``ROWS``
consecutive rows and streams ``BLOCK_T`` columns into a ``[ROWS, BLOCK_T]``
int32 accumulator, then reduces along ``axis=1``. The 2-D tile amortises the
per-program fixed cost and vectorises the reduction across rows.

``ROWS`` and ``BLOCK_T`` are autotuned per ``(B, T)``. ``ROWS * BLOCK_T <=
32768`` keeps the int32 accumulator plus the multibuffered load tile inside the
216 KiB UB.
"""

import torch
import triton
import triton.language as tl

_LENS_CONFIGS = [
    triton.Config({"ROWS": rows, "BLOCK_T": block}, num_warps=4, num_stages=2)
    for rows in [1, 2, 4, 8]
    for block in [1024, 2048, 4096, 8192]
    if rows * block <= 32768
]


@triton.autotune(configs=_LENS_CONFIGS, key=["B", "T"])
@triton.jit(do_not_specialize=["T", "B"])
def _prepare_lens_kernel(
    mask_ptr,   # [B, T] contiguous; uint8 view of bool, or int dtype
    lens_ptr,   # *int32 [B]
    T,
    B,
    ROWS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = rows < B

    acc = tl.zeros([ROWS, BLOCK_T], dtype=tl.int32)
    for t0 in range(0, T, BLOCK_T):
        offs = t0 + tl.arange(0, BLOCK_T)
        kmask = offs < T
        v = tl.load(
            mask_ptr + rows[:, None] * T + offs[None, :],
            mask=rmask[:, None] & kmask[None, :],
            other=0,
        )
        acc += v.to(tl.int32)

    s = tl.sum(acc, axis=1)
    tl.store(lens_ptr + rows, s, mask=rmask)


def _prepare_lens_from_mask_impl(mask: torch.Tensor) -> torch.Tensor:
    m = mask.contiguous()
    if m.dtype == torch.bool:
        m = m.view(torch.uint8)

    T = m.shape[-1]
    if T == 0:
        return torch.zeros(m.shape[:-1], device=m.device, dtype=torch.int32)
    B = m.numel() // T
    lens = torch.empty(m.shape[:-1], device=m.device, dtype=torch.int32)
    if B == 0:
        return lens

    def grid(meta):
        return (triton.cdiv(B, meta["ROWS"]),)

    _prepare_lens_kernel[grid](m, lens, T, B)
    return lens


@torch.library.custom_op("mojo_npu_triton_a5::prepare_lens_from_mask_fwd", mutates_args=())
def prepare_lens_from_mask_fwd(mask: torch.Tensor) -> torch.Tensor:
    """Return ``lens`` (int32) with the last dim of ``mask`` reduced."""
    return _prepare_lens_from_mask_impl(mask)


@prepare_lens_from_mask_fwd.register_fake
def _(mask: torch.Tensor) -> torch.Tensor:
    return torch.empty(mask.shape[:-1], dtype=torch.int32, device=mask.device)
