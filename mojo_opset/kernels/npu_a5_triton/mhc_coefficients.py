# SPDX-License-Identifier: Apache-2.0
"""A5 mHC coefficient forward, with Ascend C Regbase M/MK partitioning."""

import math

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _mhc_coefficients_kernel(
    X,
    Weight,
    Projected,
    Squares,
    T: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    m_blocks: tl.constexpr = triton.cdiv(T, BM)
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
        tl.store(Projected + (split * T + mi[:, None]) * 32 + ni[None, :], acc, mi[:, None] < T)
        tl.store(Squares + split * T + mi, tl.sum(sq, axis=1), mi < T)


@triton.jit(do_not_specialize=["norm_eps"])
def _coefficients(
    Projected,
    Squares,
    Alpha,
    Bias,
    Pre,
    Post,
    Comb,
    T: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    norm_eps,
):
    alpha_pre = tl.load(Alpha)
    alpha_post = tl.load(Alpha + 1)
    alpha_comb = tl.load(Alpha + 2)
    axis = tl.arange(0, 4)
    channels = tl.arange(0, 32)
    b = tl.load(Bias + channels, channels < 24, 0)
    eps: tl.constexpr = 1e-6

    for tile in range(tl.program_id(0), triton.cdiv(T, BM), tl.num_programs(0)):
        rows = tile * BM + tl.arange(0, BM)
        valid = rows < T
        split = tl.arange(0, triton.next_power_of_2(SPLITS))
        offsets = split[:, None] * T + rows[None, :]
        valid_parts = (split[:, None] < SPLITS) & valid[None, :]
        partial = tl.load(Projected + offsets[:, :, None] * 32 + channels[None, None, :], valid_parts[:, :, None], 0)
        coeff = tl.sum(partial, axis=0)
        partial_sq = tl.load(Squares + offsets, valid_parts, 0)
        sq = tl.sum(partial_sq, axis=0)
        inv = tl.rsqrt(sq / K + norm_eps)
        gain = tl.where(channels < 4, alpha_pre, tl.where(channels < 8, alpha_post, alpha_comb))
        logits = coeff * inv[:, None] * gain[None, :] + b[None, :]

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
    projected = torch.empty((splits, tokens, 32), device=x.device, dtype=torch.float32)
    squares = torch.empty((splits, tokens), device=x.device, dtype=torch.float32)
    _mhc_coefficients_kernel[(min(cube_cores, triton.cdiv(tokens, block_m) * splits),)](
        x, phi, projected, squares, tokens, width, splits, k_per_split, block_m, block_k
    )
    _coefficients[(min(vector_cores, triton.cdiv(tokens, block_rows)),)](
        projected, squares, alpha, bias, pre, post, comb, tokens, width, splits, block_rows, norm_eps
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
