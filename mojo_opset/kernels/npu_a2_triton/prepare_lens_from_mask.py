"""Ascend A2 Triton: mask ``[..., T]`` -> per-row valid lengths ``[...]`` (int32).

Two kernels implement ``mask.sum(dim=-1, dtype=torch.int32)``:

* ``_lens_packed_kernel`` - bool masks with ``T % 4 == 0``. Four bool bytes are
  loaded as one int32 word; ``word * 0x01010101`` places the byte sum in byte 3,
  so one multiply replaces four byte adds. The shift is deferred to the end
  while the byte-3 accumulator stays below 256 (at most 63 loop iterations).
* ``_lens_generic_kernel`` - uint8/int32/int64 masks and ``T % 4 != 0``.

Each program owns ``ROWS`` rows and streams ``BLOCK`` elements. ``ROWS=32`` and
``BLOCK<=256`` measured fastest on A2 (1024x16384: 10.2us vs 20.3us for the
two-stage SWAR variant).
"""

import torch
import triton
import triton.language as tl

_ROWS = 32
_BLOCK = 256


def _pick_tile(T: int, packed: bool) -> tuple[int, int]:
    """Return ``(ROWS, BLOCK)``; ``BLOCK`` counts loaded elements."""
    units = T // 4 if packed else T
    block = max(16, 1 << max(0, units - 1).bit_length()) if units <= _BLOCK else _BLOCK
    return _ROWS, block


@triton.jit(do_not_specialize=["B", "T4"])
def _lens_packed_kernel(
    mask_ptr,  # *int32 [B, T4], four bool bytes per word
    out_ptr,   # *int32 [B]
    B,
    T4,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    FUSE_SHIFT: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)

    acc = tl.zeros([ROWS, BLOCK], dtype=tl.int32)
    for start in range(0, T4, BLOCK):
        offs = start + cols
        addr = rows.to(tl.int64)[:, None] * T4 + offs[None, :]
        keep = (rows < B)[:, None] & (offs < T4)[None, :]
        word = tl.load(mask_ptr + addr, mask=keep, other=0)
        # bool bytes are 0/1, so the byte sum lands in byte 3
        prod = word * 0x01010101
        acc += prod if FUSE_SHIFT else prod >> 24

    if FUSE_SHIFT:
        # byte 3 may have the sign bit set; drop the arithmetic-shift ones
        acc = (acc >> 24) & 0xFF
    tl.store(out_ptr + rows, tl.sum(acc, 1), mask=rows < B)


@triton.jit(do_not_specialize=["B", "T"])
def _lens_generic_kernel(
    mask_ptr,  # *uint8 / *int32 / *int64 [B, T]
    out_ptr,   # *int32 [B]
    B,
    T,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)

    acc = tl.zeros([ROWS, BLOCK], dtype=tl.int32)
    for start in range(0, T, BLOCK):
        offs = start + cols
        addr = rows.to(tl.int64)[:, None] * T + offs[None, :]
        keep = (rows < B)[:, None] & (offs < T)[None, :]
        vals = tl.load(mask_ptr + addr, mask=keep, other=0)
        acc += vals.to(tl.int32)

    tl.store(out_ptr + rows, tl.sum(acc, 1), mask=rows < B)


def _prepare_lens_from_mask_impl(mask: torch.Tensor) -> torch.Tensor:
    shape = mask.shape
    lead = 1
    for dim in shape[:-1]:
        lead *= dim
    T = shape[-1]

    out = torch.empty(shape[:-1], device=mask.device, dtype=torch.int32)
    if lead == 0:
        return out
    if T == 0:
        return out.zero_()

    mask_2d = mask.reshape(lead, T)
    if not mask_2d.is_contiguous():
        mask_2d = mask_2d.contiguous()
    out_1d = out.reshape(lead)

    packed = mask.dtype == torch.bool and T % 4 == 0
    rows, block = _pick_tile(T, packed)
    grid = (triton.cdiv(lead, rows),)

    if packed:
        t4 = T // 4
        # deferring the shift is valid while byte 3 accumulates at most
        # 4 per word and stays below 256, i.e. at most 63 iterations
        fuse_shift = triton.cdiv(t4, block) * 4 < 256
        _lens_packed_kernel[grid](
            mask_2d.view(torch.int32),
            out_1d,
            lead,
            t4,
            ROWS=rows,
            BLOCK=block,
            FUSE_SHIFT=fuse_shift,
            num_warps=1,
        )
    else:
        _lens_generic_kernel[grid](
            mask_2d,
            out_1d,
            lead,
            T,
            ROWS=rows,
            BLOCK=block,
            num_warps=1,
        )
    return out


@torch.library.custom_op("mojo_npu_triton_a2::prepare_lens_from_mask_fwd", mutates_args=())
def prepare_lens_from_mask_fwd(mask: torch.Tensor) -> torch.Tensor:
    """Return ``lens`` (int32) with the last dim of ``mask`` reduced."""
    return _prepare_lens_from_mask_impl(mask)


@prepare_lens_from_mask_fwd.register_fake
def _(mask: torch.Tensor) -> torch.Tensor:
    return torch.empty(mask.shape[:-1], dtype=torch.int32, device=mask.device)
