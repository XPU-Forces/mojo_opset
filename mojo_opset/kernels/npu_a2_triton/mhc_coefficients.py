# SPDX-License-Identifier: Apache-2.0
"""Ascend 910B3 forward kernel for pre, post and Sinkhorn coefficients."""

import math

import torch
import triton
import triton.language as tl

from triton.language.extra.cann import extension as al

# GLM-5.3-Flash text_config. The projection emits pre, post, and combination logits.
_HC_MULT = tl.constexpr(4)
_SINKHORN_ITERATIONS = tl.constexpr(20)
_COMB_CHANNELS = _HC_MULT * _HC_MULT
_COMB_START = 2 * _HC_MULT
_COEFF_CHANNELS = _COMB_START + _COMB_CHANNELS
_ALPHA_COUNT = 3

# Parts of the FP32 weight approximation: high value and scaled residual.
_RESIDUAL_SCALE = tl.constexpr(256.0)
_PACKED_CHANNELS = 2 * _COEFF_CHANNELS

# Tile sizes selected on Ascend 910B3. The Cube computes the 48 channels in
# 32- and 16-channel tiles while the two Vector subcores share the token rows.
_PACK_K_TILE = 2048
_PROJECTION_M_TILE = 64
_PROJECTION_K_TILE = 1024
_SQUARE_K_TILE = 512
_COEFFICIENT_M_TILE = 256
_CUBE_FIRST_CHANNEL_TILE = tl.constexpr(32)
_VECTOR_SUBCORES_PER_CUBE = tl.constexpr(2)

# The 910B3 schedule assigns a wave of 20 M tiles. Stagger the K start across
# tiles and advance the phase between waves to spread concurrent GM reads.
_CUBE_WAVE_SIZE = tl.constexpr(20)
_K_PHASE_COUNT = tl.constexpr(8)
_K_PHASE_STRIDE = tl.constexpr(3)


@triton.jit(do_not_specialize=["K"])
def _pack_projection_weights(Phi, Packed, K, BLOCK: tl.constexpr):
    n = tl.program_id(1)
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    weight = tl.load(Phi + n * K + k, k < K, 0)
    high = weight.to(Packed.dtype.element_ty)
    low = ((weight - high.to(tl.float32)) * _RESIDUAL_SCALE).to(Packed.dtype.element_ty)
    tl.store(Packed + n * K + k, high, k < K)
    tl.store(Packed + (n + _COEFF_CHANNELS) * K + k, low, k < K)


@triton.jit
def _mhc_coefficients_kernel(
    X,
    Phi,
    Project,
    Square,
    T,
    K: tl.constexpr,
    CUBE_K_TILES: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    VBK: tl.constexpr,
):
    tile = tl.program_id(0)
    start = tile * BM
    offset_c = _K_PHASE_STRIDE * ((tile + tile // _CUBE_WAVE_SIZE) % _K_PHASE_COUNT)
    with al.scope(core_mode="cube"):
        m = start + tl.arange(0, BM)
        SECOND_CHANNEL_TILE: tl.constexpr = _PACKED_CHANNELS - _CUBE_FIRST_CHANNEL_TILE
        n0 = tl.arange(0, _CUBE_FIRST_CHANNEL_TILE)
        n1 = tl.arange(0, SECOND_CHANNEL_TILE) + _CUBE_FIRST_CHANNEL_TILE
        c_lane = tl.arange(0, BK)
        projection0 = tl.full((_CUBE_FIRST_CHANNEL_TILE, BM), 0.0, tl.float32)
        projection1 = tl.full((SECOND_CHANNEL_TILE, BM), 0.0, tl.float32)
        for c_iter in range(CUBE_K_TILES):
            c_tile = (c_iter + offset_c) % (tl.cdiv(K, BK))
            k = c_tile * BK + c_lane
            x_block = tl.make_block_ptr(
                base=X,
                shape=(T, K),
                strides=(K, 1),
                offsets=(start, c_tile * BK),
                block_shape=(BM, BK),
                order=(1, 0),
            )
            x = tl.load(x_block, boundary_check=(0, 1), padding_option="zero")
            w0 = tl.load(Phi + n0[:, None] * K + k[None, :], k[None, :] < K, 0)
            w1 = tl.load(Phi + n1[:, None] * K + k[None, :], k[None, :] < K, 0)
            projection0 = tl.dot(w0, tl.trans(x), projection0)
            projection1 = tl.dot(w1, tl.trans(x), projection1)
        tl.store(Project + n0[:, None] * T + m[None, :], projection0, m[None, :] < T)
        tl.store(Project + n1[:, None] * T + m[None, :], projection1, m[None, :] < T)
    with al.scope(core_mode="vector"):
        HALF: tl.constexpr = BM // _VECTOR_SUBCORES_PER_CUBE
        v_rows = start + al.sub_vec_id().to(tl.int32) * HALF + tl.arange(0, HALF)
        v_lane = tl.arange(0, VBK)
        squares = tl.full((HALF, VBK), 0.0, tl.float32)
        for v_iter in range(tl.cdiv(K, VBK)):
            v_tile = (v_iter + offset_c * (BK // VBK)) % tl.cdiv(K, VBK)
            v_k = v_tile * VBK + v_lane
            xf = tl.load(X + v_rows[:, None] * K + v_k[None, :], (v_rows[:, None] < T) & (v_k[None, :] < K), 0).to(
                tl.float32
            )
            squares += xf * xf
        tl.store(Square + v_rows, tl.sum(squares, axis=1), v_rows < T)


@triton.jit
def _read_compensated(Project, row, channel, live, T):
    offset = row[None, :] + channel[:, None] * T
    high = tl.load(Project + offset, live[None, :], 0)
    low = tl.load(Project + offset + _COEFF_CHANNELS * T, live[None, :], 0)
    return high + low * (1.0 / _RESIDUAL_SCALE)


@triton.jit
def _normalize(matrix, axis: tl.constexpr, eps):
    total = tl.sum(matrix, axis=axis, keep_dims=True)
    return matrix * (1.0 / (total + eps))


@triton.jit
def _sinkhorn(matrix, eps):
    weights = tl.exp(matrix - tl.max(matrix, axis=1, keep_dims=True))
    matrix = weights * (1.0 / tl.sum(weights, axis=1, keep_dims=True)) + eps
    matrix = _normalize(matrix, 0, eps)
    # Softmax and the first column normalization already count as one iteration.
    for _ in range(_SINKHORN_ITERATIONS - 1):
        matrix = _normalize(matrix, 1, eps)
        matrix = _normalize(matrix, 0, eps)
    return matrix


@triton.jit(do_not_specialize=["inv_width", "hc_eps", "norm_eps"])
def _coefficients(
    Project,
    Square,
    Alpha,
    Bias,
    Pre,
    Post,
    Comb,
    T,
    inv_width,
    hc_eps,
    norm_eps,
    BM: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    live = m < T
    d = tl.arange(0, _HC_MULT)
    channels = tl.arange(0, _COMB_CHANNELS) + _COMB_START
    square = tl.load(Square + m, live, 0)
    p0 = _read_compensated(Project, m, d, live, T)
    p1 = _read_compensated(Project, m, d + _HC_MULT, live, T)
    scores = _read_compensated(Project, m, channels, live, T)

    inv_rms = tl.rsqrt(square * inv_width + norm_eps)
    pre = tl.sigmoid(p0 * inv_rms[None, :] * tl.load(Alpha) + tl.load(Bias + d)[:, None]) + hc_eps
    post = 2.0 * tl.sigmoid(p1 * inv_rms[None, :] * tl.load(Alpha + 1) + tl.load(Bias + _HC_MULT + d)[:, None])
    scale = inv_rms * tl.load(Alpha + 2)
    logits = scores * scale[None, :] + tl.load(Bias + channels)[:, None]
    matrix = _sinkhorn(tl.reshape(logits, (_HC_MULT, _HC_MULT, BM)), hc_eps)

    tl.store(Pre + m[:, None] * _HC_MULT + d[None, :], tl.trans(pre), live[:, None])
    tl.store(Post + m[:, None] * _HC_MULT + d[None, :], tl.trans(post), live[:, None])
    packed = tl.trans(tl.reshape(matrix, (_COMB_CHANNELS, BM)))
    index = m[:, None] * _COMB_CHANNELS + tl.arange(0, _COMB_CHANNELS)[None, :]
    tl.store(Comb + index, packed, live[:, None])


def _forward(x, phi, alpha, bias, rms_norm_eps):
    hc_mult = _HC_MULT.value
    coeff_channels = _COEFF_CHANNELS.value
    leading = tuple(x.shape[:-2])
    tokens = math.prod(leading)
    width = hc_mult * x.shape[-1]
    aux = {"device": x.device, "dtype": torch.float32}
    pre = torch.empty((*leading, hc_mult), **aux)
    post = torch.empty((*leading, hc_mult), **aux)
    comb = torch.empty((*leading, hc_mult, hc_mult), **aux)
    if tokens:
        project = torch.empty((_PACKED_CHANNELS.value, tokens), **aux)
        square = torch.empty((tokens,), **aux)
        packed = torch.empty((_PACKED_CHANNELS.value, width), device=x.device, dtype=x.dtype)
        pack_grid = (triton.cdiv(width, _PACK_K_TILE), coeff_channels)
        _pack_projection_weights[pack_grid](phi, packed, width, _PACK_K_TILE)
        cube_k_tiles = triton.cdiv(width, _PROJECTION_K_TILE)
        _mhc_coefficients_kernel[(triton.cdiv(tokens, _PROJECTION_M_TILE),)](
            x,
            packed,
            project,
            square,
            tokens,
            width,
            cube_k_tiles,
            _PROJECTION_M_TILE,
            _PROJECTION_K_TILE,
            _SQUARE_K_TILE,
            disable_auto_inject_block_sync=True,
        )
        _coefficients[(triton.cdiv(tokens, _COEFFICIENT_M_TILE),)](
            project,
            square,
            alpha,
            bias,
            pre,
            post,
            comb,
            tokens,
            1.0 / width,
            1e-6,
            rms_norm_eps,
            _COEFFICIENT_M_TILE,
            enable_fp_fusion=False,
        )
    return pre, post, comb


@torch.library.custom_op("mojo_npu_triton_a2::mhc_coefficients", mutates_args=())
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
