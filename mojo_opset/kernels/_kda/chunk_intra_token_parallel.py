# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
#
# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/MIT
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Based on flash-linear-attention: https://github.com/fla-org/flash-linear-attention
#
# This file contains code copied and/or modified from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li


import torch
import triton
import triton.language as tl

from ._arch import is_arch35
from .cache import fla_cache_autotune
from .fla_utils import autotune_cache_kwargs
from .op import exp2
from .utils import prepare_chunk_indices


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BH": BH}, num_warps=num_warps)
        for BH in [1, 2, 4, 8]
        for num_warps in [1, 2, 4, 8]
    ],
    key=["K", "H"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T", "N"])
def chunk_kda_fwd_kernel_intra_token_parallel(
    q,
    k,
    g,
    beta,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    N,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BH: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_b, i_hg = tl.program_id(0), tl.program_id(1)

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_b).to(tl.int32)
        eos = tl.load(cu_seqlens + i_b + 1).to(tl.int32)
        T_local = eos - bos
    else:
        bos = i_b * T
        T_local = T

    if i_b >= N:
        return

    q += bos * H * K
    k += bos * H * K
    g += bos * H * K
    Aqk += bos * H * BT
    Akk += bos * H * BC
    beta += bos * H

    BK: tl.constexpr = triton.next_power_of_2(K)
    o_h = tl.arange(0, BH)
    o_k = tl.arange(0, BK)
    m_h = (i_hg * BH + o_h) < H
    m_k = o_k < K

    for i_t in range(T_local):
        i_c = i_t // BT
        i_s = (i_t % BT) // BC
        i_tc = i_c * BT
        i_ts = i_tc + i_s * BC

        p_q = tl.make_block_ptr(
            q + i_t * H * K, (H, K), (K, 1), (i_hg * BH, 0), (BH, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k + i_t * H * K, (H, K), (K, 1), (i_hg * BH, 0), (BH, BK), (1, 0)
        )
        p_g = tl.make_block_ptr(
            g + i_t * H * K, (H, K), (K, 1), (i_hg * BH, 0), (BH, BK), (1, 0)
        )
        p_beta = tl.make_block_ptr(
            beta + i_t * H, (H,), (1,), (i_hg * BH,), (BH,), (0,)
        )
        # [BH, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1)).to(tl.float32)
        b_k = tl.load(p_k, boundary_check=(0, 1)).to(tl.float32)
        b_g = tl.load(p_g, boundary_check=(0, 1)).to(tl.float32)
        b_k = b_k * tl.load(p_beta, boundary_check=(0,)).to(tl.float32)[:, None]

        for j in range(i_ts, min(i_t + 1, min(T_local, i_ts + BC))):
            p_kj = tl.make_block_ptr(
                k + j * H * K, (H, K), (K, 1), (i_hg * BH, 0), (BH, BK), (1, 0)
            )
            p_gj = tl.make_block_ptr(
                g + j * H * K, (H, K), (K, 1), (i_hg * BH, 0), (BH, BK), (1, 0)
            )
            # [BH, BK]
            b_kj = tl.load(p_kj, boundary_check=(0, 1)).to(tl.float32)
            b_gj = tl.load(p_gj, boundary_check=(0, 1)).to(tl.float32)

            b_kgj = b_kj * exp2(b_g - b_gj)

            b_kgj = tl.where(m_k[None, :], b_kgj, 0.0)
            # [BH]
            b_Aqk = tl.sum(b_q * b_kgj, axis=1) * scale
            b_Akk = tl.sum(b_k * b_kgj, axis=1) * tl.where(j < i_t, 1.0, 0.0)

            tl.store(
                Aqk + i_t * H * BT + (i_hg * BH + o_h) * BT + j % BT,
                b_Aqk.to(Aqk.dtype.element_ty),
                mask=m_h,
            )
            tl.store(
                Akk + i_t * H * BC + (i_hg * BH + o_h) * BC + j - i_ts,
                b_Akk.to(Akk.dtype.element_ty),
                mask=m_h,
            )


def _chunk_kda_fwd_intra_token_parallel_a2(
    q: torch.Tensor,
    k: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    sub_chunk_size: int = 16,
) -> None:
    """
    Token-parallel implementation: each batch gets its own thread block.
    Supports both fixed-length and variable-length sequences.
    Reduces wasted computation on padding.

    Writes directly to Aqk and Akk tensors (in-place).

    Args:
        q: [B, T, H, K]
        k: [B, T, H, K]
        gk: [B, T, H, K] cumsum of gates
        beta: [B, T, H]
        Aqk: [B, T, H, BT] output tensor to write to
        Akk: [B, T, H, BC] output tensor for diagonal blocks (fp32)
        scale: attention scale
        chunk_size: BT (default 64)
        sub_chunk_size: BC (default 16)
    """
    B, T, H, K = q.shape
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    BT = chunk_size
    BC = sub_chunk_size

    def grid(meta):
        return (N, triton.cdiv(H, meta["BH"]))

    chunk_kda_fwd_kernel_intra_token_parallel[grid](
        q=q,
        k=k,
        g=gk,
        beta=beta,
        Aqk=Aqk,
        Akk=Akk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        N=N,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
    )
    return Aqk, Akk


# ---------------------------------------------------------------------------
# A5 (arch3.5) variant of the token-parallel intra-chunk kernel: j-sliced
# vectorized variant with GVA (HV head mapping) support. Only used on
# arch3.5 hardware.
# ---------------------------------------------------------------------------


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@fla_cache_autotune(
    configs=[
        triton.Config({"BH": BH, "BL": BL})
        for BH, BL in [
            (2, 16),
            (4, 16),
            (8, 4),
            (16, 1),
            (32, 1),
        ]
    ],
    key=["K", "H", "HV"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T", "N"])
def chunk_kda_fwd_kernel_intra_token_parallel_a5(
    q,
    k,
    g,
    beta,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    N,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BH: tl.constexpr,
    BL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_sg, i_hg = tl.program_id(0), tl.program_id(1)

    # axis 0 enumerates BC sub-chunks: one program owns the whole causal
    # triangle of a sub-chunk, so its k/g j-blocks are loaded once and
    # reused by every causally-dependent token of the sub-chunk.
    if IS_VARLEN:
        # Sub-chunks are sequence-relative (i_ts aligned to BC inside the
        # sequence, so a sub-chunk never straddles a BT chunk boundary and
        # the Aqk column mapping i_s*BC + o_j stays consistent with the
        # chunk-relative layout expected by the consumers). The global
        # packed-timeline enumeration (t0 = i_sg*BC, i_ts = t0 - bos) used
        # before only worked when every cu_seqlens entry was BC-aligned;
        # unaligned sequence starts left the rows near the sequence head
        # unwritten (uninitialized Aqk/Akk -> NaN) and misplaced columns.
        NC: tl.constexpr = BT // BC
        i_c, i_s0 = i_sg // NC, i_sg % NC
        i_n = tl.load(chunk_indices + i_c * 2).to(tl.int32)
        i_cs = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
        i_ts = i_cs * BT + i_s0 * BC
        if i_ts >= T:
            return
    else:
        NS = (T + BC - 1) // BC
        bos = (i_sg // NS) * T
        i_ts = (i_sg % NS) * BC

    # sub-chunk index inside its BT chunk (Aqk column offset base)
    i_s = (i_ts % BT) // BC
    i_n_tok = min(BC, T - i_ts)

    G: tl.constexpr = HV // H

    q += bos * H * K
    k += bos * H * K
    g += bos * HV * K
    Aqk += bos * HV * BT
    Akk += bos * HV * BC
    beta += bos * HV

    BK: tl.constexpr = triton.next_power_of_2(K)
    # program owns BH qk-head slots; o_hv = slot*G + r iterates the G value
    # heads sharing each slot -> q/k rows are loaded once and reused across
    # the whole r loop (no G-fold row replication), G == 1 degenerates to
    # the plain head mapping.
    o_slot = i_hg * BH + tl.arange(0, BH)
    m_slot = o_slot < H
    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_sk = m_slot[:, None] & m_k[None, :]
    p_qk = o_slot[:, None] * K + o_k[None, :]

    # ---- j-slice -> GVA phase -> token loop over the sub-chunk triangle:
    # each slice's k/g j-blocks are loaded once and shared by every token
    # ii >= j0 of the sub-chunk (dominant fp32 g-j stream shrinks ~BC/2x
    # vs one program per token) ----
    o_l = tl.arange(0, BL)
    for j0 in range(0, i_n_tok, BL):
        o_j = j0 + o_l
        m_jl = o_j < i_n_tok

        # k rows of this j-slice: ONE [BL, BH, BK] load via qk-head rows,
        # shared by all G phases and all tokens of the sub-chunk
        p_kj = (
            k
            + (i_ts + o_j)[:, None, None] * H * K
            + o_slot[None, :, None] * K
            + o_k[None, None, :]
        )
        b_kj = tl.load(p_kj, mask=m_jl[:, None, None] & m_sk[None, :, :], other=0.0).to(
            tl.float32
        )

        for r in range(G):
            # value heads of this phase: slot*G + r (m_slot covers OOB)
            o_hv = o_slot * G + r

            # [BL, BH, BK] g rows of this j-slice for these heads
            p_gj = (
                g
                + (i_ts + o_j)[:, None, None] * HV * K
                + o_hv[None, :, None] * K
                + o_k[None, None, :]
            )
            b_gj = tl.load(
                p_gj, mask=m_jl[:, None, None] & m_sk[None, :, :], other=0.0
            ).to(tl.float32)

            for ii in range(j0, i_n_tok):
                i_tl = i_ts + ii

                # q/k/g/beta of the row token: [BH, BK] / [BH, BK] / [BH]
                b_q = tl.load(q + i_tl * H * K + p_qk, mask=m_sk, other=0).to(
                    tl.float32
                )
                b_kq = tl.load(k + i_tl * H * K + p_qk, mask=m_sk, other=0).to(
                    tl.float32
                )
                p_g = g + i_tl * HV * K + o_hv[:, None] * K + o_k[None, :]
                b_g = tl.load(p_g, mask=m_sk, other=0.0).to(tl.float32)
                b_beta = tl.load(beta + i_tl * HV + o_hv, mask=m_slot, other=0.0).to(
                    tl.float32
                )
                b_kb = b_kq * b_beta[:, None]

                # pairwise decay on kept pairs only (j <= ii: exponent
                # g_i - g_j <= 0, underflow-only); non-kept lanes are forced
                # to exponent 0 so exp2 never overflows (0*inf NaN guard).
                b_e = tl.broadcast_to(b_g[None, :, :], (BL, BH, BK)) - b_gj
                m_kept = (
                    (o_j <= ii)[:, None, None] & m_jl[:, None, None] & m_sk[None, :, :]
                )
                b_kgj = b_kj * exp2(tl.where(m_kept, b_e, 0.0))

                # ---- slice contractions + contiguous [BH, BL] block stores;
                # Aqk keeps the diagonal (j == ii), Akk zeroes it ----
                b_r_q = tl.sum(b_q[None, :, :] * b_kgj, 2) * scale  # [BL, BH]
                b_r_k = tl.sum(b_kb[None, :, :] * b_kgj, 2)
                b_Aqk_t = tl.trans(b_r_q)  # [BH, BL]
                b_Akk_t = tl.trans(tl.where((o_j < ii)[:, None], b_r_k, 0.0))
                tl.store(
                    Aqk
                    + i_tl * HV * BT
                    + o_hv[:, None] * BT
                    + (i_s * BC + o_j)[None, :],
                    b_Aqk_t.to(Aqk.dtype.element_ty),
                    mask=m_slot[:, None] & ((o_j <= ii) & m_jl)[None, :],
                )
                tl.store(
                    Akk + i_tl * HV * BC + o_hv[:, None] * BC + o_j[None, :],
                    b_Akk_t.to(Akk.dtype.element_ty),
                    mask=m_slot[:, None] & ((o_j < ii) & m_jl)[None, :],
                )


def _chunk_kda_fwd_intra_token_parallel_a5(
    q: torch.Tensor,
    k: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    sub_chunk_size: int = 16,
    chunk_indices: torch.LongTensor | None = None,
) -> None:
    """
    Token-parallel implementation: each token gets its own thread block.
    Supports both fixed-length and variable-length sequences.
    Reduces wasted computation on padding.

    Writes directly to Aqk and Akk tensors (in-place).

    Args:
        q: [B, T, H, K]
        k: [B, T, H, K]
        gk: [B, T, HV, K] cumsum of gates (HV >= H for GVA)
        beta: [B, T, HV]
        Aqk: [B, T, HV, BT] output tensor to write to
        Akk: [B, T, HV, BC] output tensor for diagonal blocks (fp32)
        scale: attention scale
        chunk_size: BT (default 64)
        sub_chunk_size: BC (default 16)
        chunk_indices: [2, NT] chunk -> (seq, chunk-in-seq) map for varlen
    """
    B, T, H, K, HV = *q.shape, gk.shape[2]
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    BT = chunk_size
    BC = sub_chunk_size

    if cu_seqlens is not None:
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        # axis 0 enumerates sequence-relative BC sub-chunks (chunk x NC);
        # surplus programs past a short sequence tail return in-kernel
        num_sg = len(chunk_indices) * (BT // BC)
    else:
        chunk_indices = None
        num_sg = B * triton.cdiv(T, BC)

    # axis 0 enumerates BC sub-chunks (one program per causal triangle);
    # axis 1 enumerates qk-head slots (H of them), each program covers the G
    # value heads of its BH slots via the in-kernel r loop
    def grid(meta):
        return (num_sg, triton.cdiv(H, meta["BH"]))

    chunk_kda_fwd_kernel_intra_token_parallel_a5[grid](
        q=q,
        k=k,
        g=gk,
        beta=beta,
        Aqk=Aqk,
        Akk=Akk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        N=N,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
    )
    return Aqk, Akk


def chunk_kda_fwd_intra_token_parallel(
    q: torch.Tensor,
    k: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    sub_chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-parallel intra-chunk kernel launcher.

    Routes to the A5 (arch3.5) j-sliced variant on arch3.5 hardware and to
    the A2 implementation otherwise.
    """
    if is_arch35():
        return _chunk_kda_fwd_intra_token_parallel_a5(
            q=q,
            k=k,
            gk=gk,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            sub_chunk_size=sub_chunk_size,
        )
    return _chunk_kda_fwd_intra_token_parallel_a2(
        q=q,
        k=k,
        gk=gk,
        beta=beta,
        Aqk=Aqk,
        Akk=Akk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        sub_chunk_size=sub_chunk_size,
    )
