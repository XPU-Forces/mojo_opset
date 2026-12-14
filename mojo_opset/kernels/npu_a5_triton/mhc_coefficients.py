# SPDX-License-Identifier: Apache-2.0
"""A5 mHC forward with fused row RMS and IEEE projection, then ordered K reduction."""

import math

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _project_part(X, Weight, first, inv, mi, T, start, K: tl.constexpr, KBLOCKS: tl.constexpr, BK: tl.constexpr):
    ni = tl.arange(0, 32)
    lane = tl.arange(0, BK)
    k = start + lane
    w = tl.load(Weight + ni[None, :] * K + k[:, None], (ni[None, :] < 24) & (k[:, None] < K), 0)
    acc = tl.dot(first.to(tl.float32) * inv[:, None], w, input_precision="ieee")
    for index in range(1, KBLOCKS):
        k = start + index * BK + lane
        x = tl.load(X + mi[:, None] * K + k[None, :], (mi[:, None] < T) & (k[None, :] < K), 0)
        w = tl.load(Weight + ni[None, :] * K + k[:, None], (ni[None, :] < 24) & (k[:, None] < K), 0)
        acc = tl.dot(x.to(tl.float32) * inv[:, None], w, acc, input_precision="ieee")
    return acc


@triton.jit(do_not_specialize=["T", "norm_eps"], do_not_specialize_on_alignment=["T"])
def _mhc_coefficients_kernel(
    X,
    Weight,
    Projected,
    T,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    M_BLOCKS: tl.constexpr,
    T_PAD: tl.constexpr,
    norm_eps,
):
    # Each M tile computes a single row scale shared by all K partitions.
    k_blocks: tl.constexpr = triton.cdiv(K_PER_SPLIT, BK)
    ni = tl.arange(0, 32)
    lane = tl.arange(0, BK)
    for tile in range(tl.program_id(0), M_BLOCKS, tl.num_programs(0)):
        mi = tile * BM + tl.arange(0, BM)
        valid = mi < T
        # Keep the leading tile alive across the sum of squares, then consume it first.
        first = tl.load(X + mi[:, None] * K + lane[None, :], valid[:, None] & (lane[None, :] < K), 0)
        square = first.to(tl.float32) * first.to(tl.float32)
        for index in range(1, triton.cdiv(K, BK)):
            k = index * BK + lane
            x = tl.load(X + mi[:, None] * K + k[None, :], valid[:, None] & (k[None, :] < K), 0).to(tl.float32)
            square += x * x
        inv = tl.rsqrt(tl.sum(square, 1) / K + norm_eps)
        acc = _project_part(X, Weight, first, inv, mi, T, 0, K, k_blocks, BK)
        tl.store(Projected + mi[:, None] * 32 + ni[None, :], acc, valid[:, None])
        for part in range(1, SPLITS):
            start = part * K_PER_SPLIT
            k = start + lane
            head = tl.load(X + mi[:, None] * K + k[None, :], valid[:, None] & (k[None, :] < K), 0)
            acc = _project_part(X, Weight, head, inv, mi, T, start, K, k_blocks, BK)
            tl.store(Projected + (part * T_PAD + mi[:, None]) * 32 + ni[None, :], acc, valid[:, None])


@triton.jit(do_not_specialize=["T"], do_not_specialize_on_alignment=["T"])
def _coefficients(
    Projected,
    Alpha,
    Bias,
    Pre,
    Post,
    Comb,
    T,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    T_PAD: tl.constexpr,
):
    alpha_pre = tl.load(Alpha)
    alpha_post = tl.load(Alpha + 1)
    alpha_comb = tl.load(Alpha + 2)
    axis = tl.arange(0, 4)
    channels = tl.arange(0, 32)
    b = tl.load(Bias + channels, channels < 24, 0)
    gain = tl.where(channels < 4, alpha_pre, tl.where(channels < 8, alpha_post, alpha_comb))
    eps: tl.constexpr = 1e-6

    for tile in range(tl.program_id(0), tl.cdiv(T, BM), tl.num_programs(0)):
        rows = tile * BM + tl.arange(0, BM)
        valid = rows < T
        coeff = tl.full((BM, 32), 0, tl.float32)
        for part in range(SPLITS):
            ptr = Projected + (part * T_PAD + rows[:, None]) * 32 + channels[None, :]
            coeff = coeff + tl.load(ptr, valid[:, None], 0)
        logits = coeff * gain[None, :] + b[None, :]

        pre = tl.gather(logits, tl.broadcast_to(axis[None, :], (BM, 4)), axis=1)
        post = tl.gather(logits, tl.broadcast_to((4 + axis)[None, :], (BM, 4)), axis=1)
        channels_comb = tl.arange(0, 16)
        comb = tl.gather(logits, tl.broadcast_to((8 + channels_comb)[None, :], (BM, 16)), axis=1)
        comb = tl.reshape(comb, (BM, 4, 4))
        comb = tl.softmax(comb, dim=2, keep_dims=True) + eps
        comb = tl.permute(comb, (1, 2, 0))
        comb = comb / (tl.sum(comb, axis=0, keep_dims=True) + eps)
        for _ in range(19):
            comb = comb / (tl.sum(comb, axis=1, keep_dims=True) + eps)
            comb = comb / (tl.sum(comb, axis=0, keep_dims=True) + eps)
        comb = tl.permute(comb, (2, 0, 1))

        tl.store(Pre + rows[:, None] * 4 + axis[None, :], tl.sigmoid(pre) + eps, valid[:, None])
        tl.store(Post + rows[:, None] * 4 + axis[None, :], 2 * tl.sigmoid(post), valid[:, None])
        tl.store(Comb + rows[:, None] * 16 + channels_comb[None, :], tl.reshape(comb, (BM, 16)), valid[:, None])


@lru_cache(maxsize=None)
def _core_counts(device_index):
    from triton.runtime import driver

    properties = driver.active.utils.get_device_properties(device_index)
    return properties["num_aicore"], properties["num_vectorcore"]


def _tile_sizes(tokens, width, cube_cores, vector_cores):
    # Use Ascend C's partition boundaries. The same M owner processes each K part.
    m_segments = min(cube_cores, triton.cdiv(tokens, 256))
    k_segments = cube_cores // m_segments
    k_per_split = triton.cdiv(width, k_segments * 256) * 256
    splits = triton.cdiv(width, k_per_split)
    m_l1 = min(256, triton.cdiv(tokens, m_segments * 16) * 16)

    # Bound the retained input and the FP32 square accumulator by the actual M tile.
    block_m = min(64, 1 << (m_l1.bit_length() - 1))
    block_k = min(512, 16384 // block_m, k_per_split & -k_per_split)
    block_rows = min(64, triton.next_power_of_2(triton.cdiv(tokens, vector_cores)))
    return splits, k_per_split, block_m, block_k, block_rows


def _forward(x, phi, alpha, bias, norm_eps):
    leading = tuple(x.shape[:-2])
    tokens = math.prod(leading)
    width = 4 * x.shape[-1]
    pre = torch.empty((*leading, 4), device=x.device, dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((*leading, 4, 4), device=x.device, dtype=torch.float32)
    if tokens == 0:
        return pre, post, comb

    cube_cores, vector_cores = _core_counts(x.device.index)
    splits, k_per_split, block_m, block_k, block_rows = _tile_sizes(tokens, width, cube_cores, vector_cores)
    m_blocks = triton.cdiv(tokens, block_m)
    t_pad = m_blocks * block_m
    projected = torch.empty((splits, t_pad, 32), device=x.device, dtype=torch.float32)
    row_blocks = triton.cdiv(tokens, block_rows)
    _mhc_coefficients_kernel[(min(cube_cores, m_blocks),)](
        x, phi, projected, tokens, width, splits, k_per_split, block_m, block_k, m_blocks, t_pad, norm_eps
    )
    _coefficients[(min(vector_cores, row_blocks),)](
        projected,
        alpha,
        bias,
        pre,
        post,
        comb,
        tokens,
        width,
        splits,
        block_rows,
        t_pad,
    )
    return pre, post, comb


@torch.library.custom_op("mojo_npu_triton_a5::mhc_coefficients", mutates_args=())
def mhc_coefficients_fwd(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    rms_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.npu.device(x.device):
        return _forward(x, phi, alpha, bias, rms_norm_eps)


@mhc_coefficients_fwd.register_fake
def _mhc_coefficients_fake(x, phi, alpha, bias, rms_norm_eps):
    leading = x.shape[:-2]
    return (
        x.new_empty((*leading, 4), dtype=torch.float32),
        x.new_empty((*leading, 4), dtype=torch.float32),
        x.new_empty((*leading, 4, 4), dtype=torch.float32),
    )
