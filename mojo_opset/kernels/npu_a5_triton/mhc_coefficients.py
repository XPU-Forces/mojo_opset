# SPDX-License-Identifier: Apache-2.0
"""A5 mHC forward with fused row RMS and IEEE projection, then ordered K reduction."""

import math

from functools import lru_cache

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores


@triton.jit
def _project_and_prime(
    X,
    Weight,
    Projected,
    inv,
    rows,
    nxt,
    T,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    BK: tl.constexpr,
    t_pad,
    norm_eps,
):
    # Use the current row scales in Cube while Vector prepares the next set.
    ni = tl.arange(0, 32)
    lane = tl.arange(0, BK)
    square = tl.full((nxt.shape[0], BK), 0, tl.float32)
    for part in range(SPLITS):
        acc = tl.full((rows.shape[0], 32), 0, tl.float32)
        for index in range(triton.cdiv(K_PER_SPLIT, BK)):
            col = part * K_PER_SPLIT + index * BK + lane
            x = tl.load(X + rows[:, None] * K + col[None, :], (rows[:, None] < T) & (col[None, :] < K), 0)
            w = tl.load(Weight + ni[None, :] * K + col[:, None], (ni[None, :] < 24) & (col[:, None] < K), 0)
            acc = tl.dot(x.to(tl.float32) * inv[:, None], w, acc, input_precision="ieee")
            y = tl.load(X + nxt[:, None] * K + col[None, :], (nxt[:, None] < T) & (col[None, :] < K), 0).to(tl.float32)
            square += y * y
        tl.store(Projected + (part * t_pad + rows[:, None]) * 32 + ni[None, :], acc, rows[:, None] < T)
    return tl.rsqrt(tl.sum(square, 1) / K + norm_eps)


@triton.jit(do_not_specialize=["T", "t_pad", "norm_eps"], do_not_specialize_on_alignment=["T", "t_pad"])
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
    t_pad,
    norm_eps,
    LAST: tl.constexpr,
):
    # Limit the initial RMS pass to 32 rows. While Cube projects a wave,
    # Vector computes full-row RMS for the following wave.
    first: tl.constexpr = min(BM, 32)
    middle: tl.constexpr = min(BM, 64)
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    rows = pid * first + tl.arange(0, first)
    # Unroll the prime pass while keeping the same tile and reduction order.
    square = tl.full((first, BK), 0, tl.float32)
    for index in tl.range(0, triton.cdiv(K, BK), loop_unroll_factor=4):
        col = index * BK + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + col[None, :], (rows[:, None] < T) & (col[None, :] < K), 0).to(tl.float32)
        square += x * x
    initial = tl.rsqrt(tl.sum(square, 1) / K + norm_eps)
    second = first * stride + pid * middle + tl.arange(0, middle)
    scale = _project_and_prime(
        X, Weight, Projected, initial, rows, second, T, K, SPLITS, K_PER_SPLIT, BK, t_pad, norm_eps
    )
    lo = first * stride
    # Reserve a middle wave and a final projection-only wave.
    rounds = tl.maximum(tl.cdiv(T, BM * stride) - 3, 0)
    for wave in range(rounds):
        mi = lo + (pid + wave * stride) * BM + tl.arange(0, BM)
        nxt = mi + stride * BM
        scale = _project_and_prime(X, Weight, Projected, scale, mi, nxt, T, K, SPLITS, K_PER_SPLIT, BK, t_pad, norm_eps)
    mid = second + rounds * stride * BM
    third = (first + middle + rounds * BM) * stride + pid * LAST + tl.arange(0, LAST)
    scale_last = _project_and_prime(
        X, Weight, Projected, scale, mid, third, T, K, SPLITS, K_PER_SPLIT, BK, t_pad, norm_eps
    )
    # Keep the last activation tile within 16K elements. Both K steps
    # divide the 256-aligned partition, including the padded final part.
    kb_last: tl.constexpr = 256 // ((LAST + 63) // 64)
    ni = tl.arange(0, 32)
    for part in range(SPLITS):
        acc = tl.full((LAST, 32), 0, tl.float32)
        for index in range(triton.cdiv(K_PER_SPLIT, kb_last)):
            col = part * K_PER_SPLIT + index * kb_last + tl.arange(0, kb_last)
            x = tl.load(X + third[:, None] * K + col[None, :], (third[:, None] < T) & (col[None, :] < K), 0)
            w = tl.load(Weight + ni[None, :] * K + col[:, None], (ni[None, :] < 24) & (col[:, None] < K), 0)
            acc = tl.dot(x.to(tl.float32) * scale_last[:, None], w, acc, input_precision="ieee")
        tl.store(Projected + (part * t_pad + third[:, None]) * 32 + ni[None, :], acc, third[:, None] < T)


@triton.jit
def _normalize_transpose(x, SOFTMAX: tl.constexpr):
    # SOFTMAX selects the first normalization step at compile time.
    eps: tl.constexpr = 1e-6
    out = ()
    for i in tl.static_range(4):
        if SOFTMAX:
            peak = x[i]
            for j in tl.static_range(1, 4):
                peak = tl.maximum(peak, x[i + 4 * j])
        values = ()
        for j in tl.static_range(4):
            v = x[i + 4 * j]
            if SOFTMAX:
                v = tl.exp(v - peak)
            values += (v,)
        denom = values[0]
        for j in tl.static_range(1, 4):
            denom = denom + values[j]
        if not SOFTMAX:
            denom += eps
        for j in tl.static_range(4):
            v = values[j] / denom
            if SOFTMAX:
                v += eps
            out += (v,)
    return out


@triton.jit(do_not_specialize=["T", "t_pad"], do_not_specialize_on_alignment=["T", "t_pad"])
def _coefficients(Projected, Alpha, Bias, Pre, Post, Comb, T, SPLITS: tl.constexpr, BM: tl.constexpr, t_pad):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    valid = rows < T
    # Each SIMT lane owns one token. Keep all 16 mixing entries local.
    matrix = ()
    for c in tl.static_range(24):
        z = tl.full((BM,), 0, tl.float32)
        for part in range(SPLITS):
            z += tl.load(Projected + (part * t_pad + rows) * 32 + c, valid, 0)
        if c < 4:
            v = z * tl.load(Alpha) + tl.load(Bias + c)
            tl.store(Pre + rows * 4 + c, tl.sigmoid(v) + 1e-6, valid)
        elif c < 8:
            v = z * tl.load(Alpha + 1) + tl.load(Bias + c)
            tl.store(Post + rows * 4 + c - 4, 2 * tl.sigmoid(v), valid)
        else:
            matrix += (z * tl.load(Alpha + 2) + tl.load(Bias + c),)
    # Each helper normalizes columns and returns the transpose. Begin with
    # row softmax and undo the final transpose directly in the output indices.
    transposed = ()
    for j in tl.static_range(16):
        transposed += (matrix[(j % 4) * 4 + j // 4],)
    comb = _normalize_transpose(transposed, True)
    comb = _normalize_transpose(comb, False)
    for _ in range(19):
        comb = _normalize_transpose(comb, False)
        comb = _normalize_transpose(comb, False)
    for j in tl.static_range(16):
        tl.store(Comb + rows * 16 + (j % 4) * 4 + j // 4, comb[j], valid)


@lru_cache(maxsize=None)
def _core_counts(device_index):
    # Cache both counts per device since get_num_cores only caches its last query.
    return get_num_cores("cube"), get_num_cores("vector")


def _tile_sizes(tokens, width, cube_cores, vector_cores):
    # Use Ascend C's partition boundaries. The same M owner processes each K part.
    m_segments = min(cube_cores, triton.cdiv(tokens, 256))
    k_segments = cube_cores // m_segments
    k_per_split = triton.cdiv(width, k_segments * 256) * 256
    splits = triton.cdiv(width, k_per_split)
    m_l1 = min(256, triton.cdiv(tokens, m_segments * 16) * 16)

    # Bound the live activation and square tiles. K partitions are 256-aligned.
    block_m = min(64, 1 << (m_l1.bit_length() - 1))
    block_k = min(512, 16384 // block_m, k_per_split & -k_per_split)
    block_rows = min(128, triton.next_power_of_2(triton.cdiv(tokens, vector_cores)))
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
    programs = min(cube_cores, m_blocks)
    # A program owns the same rows for every K part. Round the last wave
    # to a 16-row multiple, or a 32-row multiple for the wider final tile.
    rounds = max(0, (m_blocks + programs - 1) // programs - 3)
    covered = min(32, block_m) + block_m * (1 + rounds)
    remaining = max(1, (tokens + programs - 1) // programs - covered)
    alignment = 16 * ((remaining + 63) // 64)
    last = ((remaining + alignment - 1) // alignment) * alignment
    t_pad = m_blocks * block_m
    projected = torch.empty((splits, t_pad, 32), device=x.device, dtype=torch.float32)
    row_blocks = triton.cdiv(tokens, block_rows)
    _mhc_coefficients_kernel[(programs,)](
        x, phi, projected, tokens, width, splits, k_per_split, block_m, block_k, t_pad, norm_eps, last
    )
    _coefficients[(row_blocks,)](
        projected,
        alpha,
        bias,
        pre,
        post,
        comb,
        tokens,
        splits,
        block_rows,
        t_pad,
        compile_mode="simt_only",
        num_warps=4,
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
