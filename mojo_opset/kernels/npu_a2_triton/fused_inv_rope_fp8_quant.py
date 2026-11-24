"""Ascend A2 (910B) Triton inverse RoPE (+ optional FP8 quantisation, unsupported).

The rotation itself is arch-neutral. A2 has no FP8 (the DAV_2201 platform ini carries
no ``DT_FLOAT8_*`` and Triton's ``f32 -> fp8`` cast aborts in ``arith::TruncFOp``
lowering), so ``quantize=True`` fails fast on the host; ``quantize=False`` keeps
the FP8-free epilogue and runs here with a bf16/fp16 ``o``. A float8_e4m3fn ``o``
fails fast as well: the no-quantize path stores in the dtype of ``o``, which
would need the same cast.

Tiling: one program per ``[8 tokens x 8 heads x head_dim]`` tile, i.e. one group of the DSv4.1
geometry. The NoPE run and the rope run are loaded at their true widths, the GPT-J pairing
is a reshape/split/join on the rope tile, and cos/sin are gathered once per token for all
heads of the tile. A 16-token tile at 8 heads does not fit the 192 KB unified buffer.
The per-(token, head) kernel remains for the entry-accepted geometries the tile cannot
express: a zero-width NoPE run and a non-power-of-two pair count.
"""

import torch
import triton
import triton.language as tl


# Program tile: 8 tokens x 8 heads, i.e. one group of the DSv4.1 geometry. cos/sin are gathered once
# per token for all 8 heads; a 16-token tile does not fit the 192 KB unified buffer at this width.
_TPB = 8
_HPB = 8


@triton.jit(do_not_specialize=["num_tokens"])
def _fused_inv_rope_noquant_tile(
    o_ptr,
    positions_ptr,
    cos_sin_cache_ptr,
    out_ptr,
    num_tokens,
    heads_per_group: tl.constexpr,
    o_stride_token,
    o_stride_head,
    cache_stride_pos,
    out_stride_group,
    out_stride_token,
    HEAD_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    NPAIR: tl.constexpr,
    NP2: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    TPB: tl.constexpr,
    HPB: tl.constexpr,
    MASK_T: tl.constexpr,
):
    # Strides are int64: a 32-bit pid * stride can wrap past 2^31 on large prefill batches.
    pid_t = tl.program_id(0).to(tl.int64)
    pid_gh = tl.program_id(1).to(tl.int64)
    HEAD_BLOCKS: tl.constexpr = heads_per_group // HPB
    pid_g = pid_gh // HEAD_BLOCKS
    head_block = pid_gh % HEAD_BLOCKS
    o_stride_token = o_stride_token.to(tl.int64)
    o_stride_head = o_stride_head.to(tl.int64)
    cache_stride_pos = cache_stride_pos.to(tl.int64)
    out_stride_group = out_stride_group.to(tl.int64)
    out_stride_token = out_stride_token.to(tl.int64)

    toks = pid_t * TPB + tl.arange(0, TPB)
    hs = tl.arange(0, HPB)
    t_mask = toks < num_tokens
    in_base = (
        o_ptr
        + toks[:, None, None] * o_stride_token
        + (pid_g * heads_per_group + head_block * HPB + hs[None, :, None]) * o_stride_head
    )
    out_base = (
        out_ptr
        + pid_g * out_stride_group
        + toks[:, None, None] * out_stride_token
        + (head_block * HPB + hs[None, :, None]) * HEAD_DIM
    )
    m3 = t_mask[:, None, None]
    row_mask = m3 if MASK_T else None
    row_other = 0.0 if MASK_T else None

    # The NoPE run and the rope run are loaded at their true widths, so only the
    # token tail needs a mask.
    nope_off = tl.arange(0, NOPE_DIM)
    rope_off = tl.arange(0, ROPE_DIM)
    x_nope = tl.load(in_base + nope_off[None, None, :], mask=row_mask, other=row_other).to(tl.float32)
    x_rope = tl.load(in_base + NOPE_DIM + rope_off[None, None, :], mask=row_mask, other=row_other).to(tl.float32)

    # Inverse GPT-J rotation: adjacent (even, odd) pairs share one cos/sin value per token.
    pos = tl.load(positions_ptr + toks, mask=t_mask if MASK_T else None, other=0 if MASK_T else None)
    cb = cos_sin_cache_ptr + pos[:, None] * cache_stride_pos
    idx = tl.arange(0, NP2)
    if MASK_T:
        cs_mask = t_mask[:, None] & (idx < NPAIR)[None, :]
    elif NP2 != NPAIR:
        cs_mask = (idx < NPAIR)[None, :]
    else:
        cs_mask = None
    cos = tl.load(cb + idx[None, :], mask=cs_mask, other=1.0 if cs_mask is not None else None)
    sin = tl.load(cb + HALF_ROPE + idx[None, :], mask=cs_mask, other=0.0 if cs_mask is not None else None)
    a, b = tl.split(tl.reshape(x_rope, (TPB * HPB * NPAIR, 2)))
    a3 = tl.reshape(a, (TPB, HPB, NPAIR))
    b3 = tl.reshape(b, (TPB, HPB, NPAIR))
    cos3 = cos[:, None, :]
    sin3 = sin[:, None, :]
    rotated = tl.reshape(
        tl.join(a3 * cos3 + b3 * sin3, b3 * cos3 - a3 * sin3),
        (TPB, HPB, ROPE_DIM),
    )

    out_ty = out_ptr.dtype.element_ty
    tl.store(out_base + nope_off[None, None, :], x_nope.to(out_ty), mask=row_mask)
    tl.store(out_base + NOPE_DIM + rope_off[None, None, :], rotated.to(out_ty), mask=row_mask)


@triton.jit(do_not_specialize=["num_tokens"])
def _fused_inv_rope_fp8_quant_fp32(
    o_ptr,
    positions_ptr,
    cos_sin_cache_ptr,
    out_ptr,
    num_tokens,
    heads_per_group: tl.constexpr,
    o_stride_token,
    o_stride_head,
    cache_stride_pos,
    out_stride_group,
    out_stride_token,
    QUANT_GROUP_SIZE: tl.constexpr,
    CHUNKS_PER_HEAD: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
):
    # Strides are int64: a 32-bit pid * stride can wrap past 2^31 on large
    # prefill batches and fault.
    pid_token = tl.program_id(0).to(tl.int64)
    pid_gh = tl.program_id(1).to(tl.int64)
    o_stride_token = o_stride_token.to(tl.int64)
    o_stride_head = o_stride_head.to(tl.int64)
    cache_stride_pos = cache_stride_pos.to(tl.int64)
    out_stride_group = out_stride_group.to(tl.int64)
    out_stride_token = out_stride_token.to(tl.int64)
    if pid_token >= num_tokens:
        return

    g = pid_gh // heads_per_group
    head_in_group = pid_gh % heads_per_group
    qb_start = head_in_group * CHUNKS_PER_HEAD
    input_base = o_ptr + pid_token * o_stride_token + pid_gh * o_stride_head

    HEAD_DIM: tl.constexpr = CHUNKS_PER_HEAD * QUANT_GROUP_SIZE
    offsets = tl.arange(0, HEAD_DIM)
    x = tl.load(input_base + offsets).to(tl.float32)

    pos = tl.load(positions_ptr + pid_token)
    cache_base = cos_sin_cache_ptr + pos * cache_stride_pos
    is_rope = offsets >= NOPE_DIM
    rope_local = offsets - NOPE_DIM
    x_partner = tl.load(input_base + (offsets ^ 1), mask=is_rope, other=0.0).to(tl.float32)
    cs_idx = tl.maximum(rope_local >> 1, 0)
    cos_v = tl.load(cache_base + cs_idx, mask=is_rope, other=1.0)
    sin_v = tl.load(cache_base + HALF_ROPE + cs_idx, mask=is_rope, other=0.0)
    rotated = tl.where(
        (rope_local & 1) == 0,
        x * cos_v + x_partner * sin_v,
        x * cos_v - x_partner * sin_v,
    )
    x = tl.where(is_rope, rotated, x)

    out_base = (
        out_ptr
        + g * out_stride_group
        + pid_token * out_stride_token
        + qb_start * QUANT_GROUP_SIZE
    )
    tl.store(out_base + offsets, x)


def _tma_aligned(num_tokens, element_size=4):
    multiple = 16 // element_size
    return (num_tokens + multiple - 1) // multiple * multiple


def _fused_inv_rope_fp8_quant_impl(
    o,
    positions,
    cos_sin_cache,
    n_groups,
    heads_per_group,
    nope_dim,
    rope_dim,
    quant_group_size,
    tma_aligned_scales,
    quantize,
):
    if quantize:
        raise NotImplementedError(
            "fused_inv_rope_fp8_quant: 910B (A2/DAV_2201) has no FP8 support "
            "(no DT_FLOAT8_* cast); call with quantize=False on this arch"
        )
    if o.dtype == torch.float8_e4m3fn:
        # The no-quantize path stores in the dtype of o, so an fp8 o needs an
        # f32->fp8 cast before the store. 910B has no hardware cast for it and
        # building the kernel aborts in bishengir-compile; fail fast on the host,
        # as for quantize=True above.
        raise NotImplementedError(
            "fused_inv_rope_fp8_quant: 910B (A2/DAV_2201) has no FP8 support "
            "(no DT_FLOAT8_* cast); fp8 o input needs an f32->fp8 store cast, "
            "call with a bf16/fp16 o on this arch"
        )
    num_tokens, _, head_dim = o.shape
    d = heads_per_group * head_dim
    out_buf = torch.empty((n_groups, num_tokens, d), dtype=o.dtype, device=o.device)
    output = out_buf.transpose(0, 1)
    scales = torch.empty(0, dtype=torch.float32, device=o.device)
    if num_tokens == 0:
        return output, scales
    n_pairs = rope_dim // 2
    if nope_dim == 0 or n_pairs & (n_pairs - 1):
        # The tile kernel indexes the NoPE run at ``nope_dim`` and loads cos/sin at
        # ``next_power_of_2(n_pairs)``; a zero-width NoPE run or a non-power-of-two
        # pair count has no tile shape. The entry accepts both, so run them on the
        # per-(token, head) kernel instead of failing in the compiler.
        _fused_inv_rope_fp8_quant_fp32[(num_tokens, n_groups * heads_per_group)](
            o,
            positions,
            cos_sin_cache,
            out_buf,
            num_tokens,
            heads_per_group=heads_per_group,
            o_stride_token=o.stride(0),
            o_stride_head=o.stride(1),
            cache_stride_pos=cos_sin_cache.stride(0),
            out_stride_group=out_buf.stride(0),
            out_stride_token=out_buf.stride(1),
            QUANT_GROUP_SIZE=quant_group_size,
            CHUNKS_PER_HEAD=head_dim // quant_group_size,
            NOPE_DIM=nope_dim,
            HALF_ROPE=rope_dim // 2,
            num_stages=1,
            num_warps=1,
        )
        return output, scales
    tokens_per_block = min(_TPB, num_tokens)
    heads_per_block = min(_HPB, heads_per_group)
    while heads_per_group % heads_per_block:
        heads_per_block //= 2
    _fused_inv_rope_noquant_tile[(triton.cdiv(num_tokens, tokens_per_block), n_groups * (heads_per_group // heads_per_block))](
        o,
        positions,
        cos_sin_cache,
        out_buf,
        num_tokens,
        heads_per_group=heads_per_group,
        o_stride_token=o.stride(0),
        o_stride_head=o.stride(1),
        cache_stride_pos=cos_sin_cache.stride(0),
        out_stride_group=out_buf.stride(0),
        out_stride_token=out_buf.stride(1),
        HEAD_DIM=head_dim,
        NOPE_DIM=nope_dim,
        ROPE_DIM=rope_dim,
        NPAIR=n_pairs,
        NP2=triton.next_power_of_2(n_pairs),
        HALF_ROPE=rope_dim // 2,
        TPB=tokens_per_block,
        HPB=heads_per_block,
        MASK_T=(num_tokens % tokens_per_block) != 0,
    )
    return output, scales


@torch.library.custom_op("mojo_npu_triton_a2::fused_inv_rope_fp8_quant_fwd", mutates_args=())
def fused_inv_rope_fp8_quant_fwd(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    n_groups: int,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
    quant_group_size: int,
    tma_aligned_scales: bool,
    quantize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fused_inv_rope_fp8_quant_impl(
        o.contiguous(),
        positions.contiguous(),
        cos_sin_cache,
        n_groups,
        heads_per_group,
        nope_dim,
        rope_dim,
        quant_group_size,
        tma_aligned_scales,
        quantize,
    )


@fused_inv_rope_fp8_quant_fwd.register_fake
def _fused_inv_rope_fp8_quant_fake(
    o, positions, cos_sin_cache, n_groups, heads_per_group, nope_dim, rope_dim,
    quant_group_size, tma_aligned_scales, quantize,
):
    num_tokens, _, head_dim = o.shape
    d = heads_per_group * head_dim
    out_buf = o.new_empty((n_groups, num_tokens, d), dtype=o.dtype)
    return out_buf.transpose(0, 1), torch.empty(
        0, dtype=torch.float32, device=positions.device
    )
