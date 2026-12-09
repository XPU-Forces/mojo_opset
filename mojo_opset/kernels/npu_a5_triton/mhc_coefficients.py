# SPDX-License-Identifier: Apache-2.0
"""A5 mHC coefficient forward, with Ascend C Regbase M/MK partitioning."""

import math

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _scale_projection_weights(Weight, ScaledWeight, Restore, K: tl.constexpr, BK: tl.constexpr):
    channel = tl.program_id(0)
    lane = tl.arange(0, BK)
    amax = tl.full((BK,), 0, tl.float32)
    for block in range(triton.cdiv(K, BK)):
        k = block * BK + lane
        weight = tl.load(Weight + channel * K + k, k < K, 0)
        amax = tl.maximum(amax, tl.abs(weight))
    exponent = (tl.max(amax, 0).to(tl.int32, bitcast=True) >> 23) & 255
    # Bring weights with an unbiased exponent above 32 below 2**33.
    # The resulting dot has headroom even when x approaches the FP32 square limit.
    shift = tl.minimum(tl.maximum(exponent - 159, 0), 95)
    scale = ((127 - shift) << 23).to(tl.float32, bitcast=True)
    restore = ((127 + shift) << 23).to(tl.float32, bitcast=True)
    for block in range(triton.cdiv(K, BK)):
        k = block * BK + lane
        weight = tl.load(Weight + channel * K + k, k < K, 0)
        tl.store(ScaledWeight + channel * K + k, weight * scale, k < K)
    tl.store(Restore + channel, restore)


@triton.jit(do_not_specialize=["T"], do_not_specialize_on_alignment=["T"])
def _mhc_coefficients_kernel(
    X,
    Weight,
    Projected,
    Squares,
    T,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    M_BLOCKS: tl.constexpr,
    T_PAD: tl.constexpr,
):
    m_blocks: tl.constexpr = M_BLOCKS
    k_blocks: tl.constexpr = triton.cdiv(K_PER_SPLIT, BK)
    ni = tl.arange(0, 32)
    ki = tl.arange(0, BK)
    for tile in range(tl.program_id(0), m_blocks * SPLITS, tl.num_programs(0)):
        split = tile // m_blocks
        mi = (tile - split * m_blocks) * BM + tl.arange(0, BM)
        acc = tl.full((BM, 32), 0, tl.float32)
        sq = tl.full((BM, BK), 0, tl.float32)
        for index in range(k_blocks):
            local_k = index * BK + ki
            k = split * K_PER_SPLIT + local_k
            valid_k = k < K
            x = tl.load(X + mi[:, None] * K + k[None, :], (mi[:, None] < T) & valid_k[None, :], 0).to(tl.float32)
            w = tl.load(Weight + ni[None, :] * K + k[:, None], (ni[None, :] < 24) & valid_k[:, None], 0)
            acc = tl.dot(x, w, acc, input_precision="hf32")
            sq += x * x
        tl.store(Projected + (split * T_PAD + mi[:, None]) * 32 + ni[None, :], acc, mi[:, None] < T)
        tl.store(Squares + split * T_PAD + mi, tl.sum(sq, axis=1), mi < T)


@triton.jit(do_not_specialize=["T", "norm_eps"], do_not_specialize_on_alignment=["T"])
def _coefficients(
    Projected,
    Squares,
    Restore,
    Alpha,
    Bias,
    Pre,
    Post,
    Comb,
    T,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    norm_eps,
    ROW_BLOCKS: tl.constexpr,
    T_PAD: tl.constexpr,
):
    alpha_pre = tl.load(Alpha)
    alpha_post = tl.load(Alpha + 1)
    alpha_comb = tl.load(Alpha + 2)
    axis = tl.arange(0, 4)
    channels = tl.arange(0, 32)
    b = tl.load(Bias + channels, channels < 24, 0)
    restore = tl.load(Restore + channels, channels < 24, 1)
    gain = tl.where(channels < 4, alpha_pre, tl.where(channels < 8, alpha_post, alpha_comb))
    attenuate = tl.abs(gain) < 1.0
    first_gain = tl.where(attenuate, gain * restore, gain)
    final_scale = tl.where(attenuate, 1.0, restore)
    eps: tl.constexpr = 1e-6

    for tile in range(tl.program_id(0), ROW_BLOCKS, tl.num_programs(0)):
        rows = tile * BM + tl.arange(0, BM)
        valid = rows < T
        split = tl.arange(0, triton.next_power_of_2(SPLITS))
        offsets = split[:, None] * T_PAD + rows[None, :]
        valid_parts = (split[:, None] < SPLITS) & valid[None, :]
        partial = tl.load(Projected + offsets[:, :, None] * 32 + channels[None, None, :], valid_parts[:, :, None], 0)
        coeff = tl.sum(partial, axis=0)
        partial_sq = tl.load(Squares + offsets, valid_parts, 0)
        sq = tl.sum(partial_sq, axis=0)
        inv = tl.rsqrt(sq / K + norm_eps)
        logits = (coeff * inv[:, None] * first_gain[None, :]) * final_scale[None, :] + b[None, :]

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
    # Match CalcOpTiling's default non-batch-consistent M/MK split.
    m_segments = min(cube_cores, triton.cdiv(tokens, 256))
    k_segments = cube_cores // m_segments
    k_per_split = triton.cdiv(width, k_segments * 256) * 256
    splits = triton.cdiv(width, k_per_split)
    m_l1 = min(256, triton.cdiv(tokens, m_segments * 16) * 16)
    k_l1 = min(1024, (32768 // m_l1) // 128 * 128)

    # Use power-of-two Triton subtiles inside the Ascend C tile budget.
    block_m = min(64, 1 << (m_l1.bit_length() - 1))
    block_k = min(512, 16384 // block_m, 1 << (k_l1.bit_length() - 1), k_per_split & -k_per_split)
    block_rows = min(8, triton.next_power_of_2(triton.cdiv(tokens, vector_cores)))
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
    squares = torch.empty((splits, t_pad), device=x.device, dtype=torch.float32)
    scaled_phi = torch.empty_like(phi)
    restore = torch.empty((24,), device=x.device, dtype=torch.float32)
    _scale_projection_weights[(24,)](phi, scaled_phi, restore, width, min(2048, triton.next_power_of_2(width)))
    row_blocks = triton.cdiv(tokens, block_rows)
    _mhc_coefficients_kernel[(min(cube_cores, m_blocks * splits),)](
        x, scaled_phi, projected, squares, tokens, width, splits, k_per_split, block_m, block_k, m_blocks, t_pad
    )
    _coefficients[(min(vector_cores, row_blocks),)](
        projected,
        squares,
        restore,
        alpha,
        bias,
        pre,
        post,
        comb,
        tokens,
        width,
        splits,
        block_rows,
        norm_eps,
        row_blocks,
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
