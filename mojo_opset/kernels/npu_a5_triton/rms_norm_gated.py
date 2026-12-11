# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Fused RMSNorm + gate kernels adapted for triton-ascend on Huawei NPU.

Grid-stride BT-tiled kernels keep weight/bias resident and vectorize a small row tile under UB.
Ascend910 @ D=1024 (multi-buffer compile-validated): fwd BT=8 / bwd BT=4.
"""

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._ascend_ub_manager import ASCEND_MAX_GRID_DIM
from mojo_opset.kernels._ascend_ub_manager import compute_row_tile_block_size
from mojo_opset.kernels._ascend_ub_manager import compute_ub_block_size
from mojo_opset.kernels._ascend_ub_manager import get_ub_manager

# peak live fp32 tiles relative to [BT, BD].
# BD uses a single-row budget so large D is not rejected when BT can still be 1.
# fwd grid-stride keeps w/b resident (needs higher mult than one-tile launch).
# fwd calibrated on Ascend950PR (248 KiB UB, 0.85 margin): mult=4.5 → BT=8 @ D=1024,
# large-BD mult=5.5 → BT=4 @ D>=1200 (3.0/4.0 over-plan BT that overflows UB and fail compiles).
# bwd stores dg before the dx path. bwd BT=4 @ D=1024 (mult=10).
# The bwd live set is ~10.75x [BT,BD] on the BiShengIR 3.6 pipeline, so BT=8 @
# D=768 needs 2114304 bits vs 2031616 available when HAS_WEIGHT is set. The
# autotune cache is keyed on (D, T, RECOMPUTE_OUTPUT, dtype) and is reused across
# the HAS_WEIGHT/HAS_BIAS/ACTIVATION variants, so the prune must be conservative
# for the worst variant: mult=10 caps BT at 7 for BD ~675..860, keeping BT=8 out
# of the candidate set for every variant. Do not lower below ~10 without
# re-validating on the BiShengIR 3.6 pipeline.
# recompute-output (norm+linear bwd) keeps b_y live for tl.store(y);
# bwd BT=2 @ D=1024 (mult=11). Do not lower without re-validating.
_BD_MEM_MULT = 6.0
_FWD_MEM_MULT = 4.5
_BWD_MEM_MULT = 10.0
_BWD_RECOMPUTE_MEM_MULT = 11.0
_UB_SAFETY_MARGIN = 0.85
# legacy byte cap when UB capacity cannot be detected (65536 // fp32).
_FALLBACK_MAX_BD = 65536 // 4
_MAX_BT = 128
# PoT-padded BD>=2048 needs extra headroom under multi-buffering.
# Ascend950PR calibration: the RMS bwd variant plans ~14.7x [BT,BD] live at
# BD=2048 (fp32 temps/accumulators do not shrink with input dtype), so its
# mult must reach 16 to drop BT to 1.
_LARGE_BD = 2048
_LARGE_BD_FWD_MEM_MULT = 5.5
_LARGE_BD_BWD_MEM_MULT = 16.0
_LARGE_BD_BWD_RECOMPUTE_MEM_MULT = 22.0
# Largest D that uses an exact (non-power-of-2) BD. Measured on Ascend950PR
# through the public wrapper (T=256, BT=1, cold compile) with the heaviest flags
# (HAS_WEIGHT+HAS_BIAS+HAS_DRESIDUAL+RECOMPUTE_OUTPUT, STORE_DRESIDUAL=False):
# bwd recompute fits UB at D=5280 and overflows at D=5300, so 5280 is the
# 2-byte-input ceiling. A 4-byte input (fp32) adds a full-width fp32 load buffer
# and overflows earlier: fwd and bwd both fit at D=4200 and fwd already overflows
# at D=4300, so the fp32 ceiling is 4200. Above these cutoffs BD falls back to
# PoT, where bwd already fails for D>4096; the exact path is what makes that range
# runnable at all.
_EXACT_BD_MAX = 5280
_EXACT_BD_MAX_FP32 = 4200

# ACTIVATION constexpr: 0 = swish/silu, 1 = sigmoid
_ACTIVATION_SWISH = 0
_ACTIVATION_SIGMOID = 1


_VECTOR_CORE_COUNT: dict[int | None, int] = {}


def _num_vectorcores(device_index=None) -> int:
    """Return the A5 vector-core count used as the grid-stride program count."""
    cached = _VECTOR_CORE_COUNT.get(device_index)
    if cached is not None:
        return cached
    if torch.compiler.is_compiling():
        # get_device_properties is not traceable; the eager warm-up populates the cache.
        return 1
    try:
        props = triton.runtime.driver.active.utils.get_device_properties("npu")
        count = max(1, int(props["num_vectorcore"]))
    except Exception:
        count = 1
    _VECTOR_CORE_COUNT[device_index] = count
    return count


def _activation_id(activation: str) -> int:
    if activation in ("swish", "silu"):
        return _ACTIVATION_SWISH
    if activation == "sigmoid":
        return _ACTIVATION_SIGMOID
    raise ValueError(f"Unsupported activation: {activation}")


def _tile_memory_multiplier(base: float, large_bd_mult: float, BD: int) -> float:
    """Bump multiplier when PoT-padded BD is large enough to stress UB."""
    if BD >= _LARGE_BD:
        return max(base, large_bd_mult)
    return base


def _fwd_memory_multiplier(BD: int) -> float:
    """Return fwd tile multiplier; grid-stride + large BD needs more headroom."""
    return _tile_memory_multiplier(base=_FWD_MEM_MULT, large_bd_mult=_LARGE_BD_FWD_MEM_MULT, BD=BD)


def _bwd_memory_multiplier(BD: int, *, recompute_output: bool = False) -> float:
    """Return bwd tile multiplier; larger BD needs a higher mult (smaller BT).

    ``recompute_output`` needs extra headroom because the kernel keeps pre-gate ``b_y`` live for the ``y`` store.
    """
    if recompute_output:
        return _tile_memory_multiplier(
            base=_BWD_RECOMPUTE_MEM_MULT,
            large_bd_mult=_LARGE_BD_BWD_RECOMPUTE_MEM_MULT,
            BD=BD,
        )
    return _tile_memory_multiplier(base=_BWD_MEM_MULT, large_bd_mult=_LARGE_BD_BWD_MEM_MULT, BD=BD)


# BT candidates for runtime autotuning. BD is fixed by D (single-row UB budget) and
# stays a wrapper-computed launch constant, so only BT varies.
# fwd/bwd additionally carry EVEN_SHAPE in each config: it is a correctness flag
# (mask-free load/store is only legal when every tile is full), so it must travel
# with BT rather than be picked independently.
_AUTOTUNE_BT_VALS = (1, 2, 4, 8, 16, 32, 64, 128)
_AUTOTUNE_FWD_CONFIGS = [
    triton.Config({'BT': bt, 'EVEN_SHAPE': even})
    for bt in _AUTOTUNE_BT_VALS
    for even in (False, True)
]
_AUTOTUNE_BWD_CONFIGS = [
    triton.Config({'BT': bt, 'EVEN_SHAPE': even})
    for bt in _AUTOTUNE_BT_VALS
    for even in (False, True)
]


def _autotune_max_bt(BD: int, memory_multiplier: float, T: int) -> int:
    """Cap BT by the fp32 UB tile model (kernel temps stay fp32 regardless of input
    dtype) and by T; configs that still overflow UB fail MLIR compilation during
    tuning and are dropped (timed as inf)."""
    ub_bits = get_ub_manager().ub_capacity_bits
    safe_bits = int(ub_bits * _UB_SAFETY_MARGIN)
    max_bt = safe_bits // int(memory_multiplier * BD * 4 * 8)
    return max(1, min(_MAX_BT, max_bt, max(1, T)))


def _prune_fwd_configs(configs, nargs, **kwargs):
    """Prune fwd configs by the UB model, keeping all BT values at or below the
    host-estimated cap. The UB model is a lower bound on actual UB demand (it cannot
    see compiler multi-buffering or temp spills), so configs that overflow at compile
    time are dropped by the autotuner (timed as inf). Returning multiple candidates
    lets the autotuner pick the fastest BT that actually compiles, instead of locking
    a single estimate that may fail."""
    BD = kwargs['BD']
    D = kwargs['D']
    T = kwargs['T']
    max_bt = _autotune_max_bt(BD=BD, memory_multiplier=_fwd_memory_multiplier(BD=BD), T=T)
    even = (BD == D)
    pruned = [c for c in configs
              if c.kwargs['BT'] <= max_bt
              and c.kwargs['EVEN_SHAPE'] == (even and T % c.kwargs['BT'] == 0)]
    return pruned if pruned else [configs[0]]


def _prune_bwd_configs(configs, nargs, **kwargs):
    """Prune bwd configs by the UB model, keeping all BT values at or below the
    host-estimated cap. The UB model is a lower bound (compiler multi-buffering and
    temp spills are invisible to it), so configs that overflow at compile time are
    dropped by the autotuner (timed as inf). Returning multiple candidates lets the
    autotuner pick the fastest BT that actually compiles, instead of locking a single
    estimate that may fail — e.g. D=1536 BWD: model says BT=4 is safe (mult=8.0) but
    actual UB demand is ~13.5x, so BT=4 overflows; BT=2 compiles and is auto-selected."""
    BD = kwargs['BD']
    D = kwargs['D']
    T = kwargs['T']
    mult = _bwd_memory_multiplier(BD=BD, recompute_output=bool(kwargs['RECOMPUTE_OUTPUT']))
    max_bt = _autotune_max_bt(BD=BD, memory_multiplier=mult, T=T)
    even = (BD == D)
    pruned = [c for c in configs
              if c.kwargs['BT'] <= max_bt
              and c.kwargs['EVEN_SHAPE'] == (even and T % c.kwargs['BT'] == 0)]
    return pruned if pruned else [configs[0]]


def _get_rms_norm_gated_tiles(
    D: int,
    is_forward: bool,
    *,
    recompute_output: bool = False,
    dtype_size: int = 4,
) -> tuple[int, int]:
    """Return (BD, BT) for row-tiled kernels under UB constraints."""
    # BD: fit feature dim with BT=1 using a single-row budget.
    # ``desired`` is an upper bound, not a target: compute_ub_block_size returns
    # min(desired, UB budget). Passing next_power_of_2(D) therefore rounds the tile
    # UP past D, and the masked lanes still occupy vector-unit slots -- the mask only
    # suppresses the out-of-range accesses, not the arithmetic. At D=1200 that left
    # only 1200/2048 = 58.6% of each tile doing useful work (VEC-bound at 0.60), and
    # D=50 wasted 14/64 lanes.
    # triton-ascend accepts non-power-of-2 tl.arange (verified BD=1200/1280/1536
    # compile and produce correct results), so use the exact D and let the UB model
    # cap it. Measured on Ascend950PR: D=1200 fwd -64.9% / bwd -64.0%, D=50 fwd
    # -46.6% / bwd -41.3%. A smaller BD also frees UB budget for a larger BT, which
    # halves the tile count and therefore the SET_FLAG/WAIT_FLAG sync pairs.
    # Exact BD is kept up to the measured dtype-dependent ceiling. Above that the
    # UB budget caps BD and D > BD raises below, so the PoT branch is only a safety
    # net for the multi-buffered large-tile path; it was calibrated against PoT
    # shapes, so do not widen this further without re-measuring _LARGE_BD_*_MEM_MULT.
    # Measured on Ascend950PR (T=8192, fp32): D=2049 fwd 641.0 -> 210.5 us (-67.2%),
    # D=3000 fwd 534.4 -> 234.3 us (-56.2%). Both also fix a pre-existing bwd UB
    # overflow at BD=4096 (needed 2491392 bits vs 1200000 available).
    exact_max = _EXACT_BD_MAX if dtype_size <= 2 else _EXACT_BD_MAX_FP32
    BD = compute_ub_block_size(
        dim_size=D,
        memory_multiplier=_BD_MEM_MULT,
        safety_margin=_UB_SAFETY_MARGIN,
        fallback=_FALLBACK_MAX_BD,
        desired=(D if D <= exact_max else triton.next_power_of_2(D)),
    )
    if D > BD:
        raise RuntimeError(
            f"RMSNormGated feature dim {D} exceeds UB-safe block size {BD}. "
            "Column-tiled kernels are not yet implemented for this size."
        )
    if is_forward:
        memory_multiplier = _fwd_memory_multiplier(BD=BD)
    else:
        memory_multiplier = _bwd_memory_multiplier(BD=BD, recompute_output=recompute_output)
    # large synthetic row dim so BT is limited by UB, not by a host-side T guess.
    BT = compute_row_tile_block_size(
        row_dim=1 << 20,
        fixed_dim=BD,
        memory_multiplier=memory_multiplier,
        tiling_row=True,
        safety_margin=_UB_SAFETY_MARGIN,
        fallback=16,
        min_block=1,
        max_block=_MAX_BT,
    )
    return BD, BT


@functools.lru_cache(maxsize=None)
def _launch_config(
    T: int,
    D: int,
    device_index: int,
    *,
    is_forward: bool,
    recompute_output: bool = False,
    dtype_size: int = 4,
) -> tuple[int, int, int]:
    """Return (BD, BT, NS) for a grid-stride launch over T rows."""
    BD, BT = _get_rms_norm_gated_tiles(
        D=D,
        is_forward=is_forward,
        recompute_output=recompute_output,
        dtype_size=dtype_size,
    )
    # BT here is only the host UB-model bound; the kernels autotune the launched BT,
    # so NS must not depend on it (idle programs just store their zeroed dw/db rows).
    NS = max(1, min(_num_vectorcores(device_index), T, ASCEND_MAX_GRID_DIM))
    return BD, BT, NS


# The autotune key only lists dimensions that change the *optimal* tile: D -> BD,
# T -> max_bt/EVEN_SHAPE (dtype is appended by Triton). Feature flags such as
# ACTIVATION / HAS_WEIGHT / HAS_BIAS change the compiled binary and slightly the
# UB footprint, but not which BT is fastest; keying on them would multiply the
# key count by 8 for no tuning benefit. Because a cached choice is reused across
# those variants without re-benchmarking, feasibility is instead guaranteed by
# making the prune model conservative for the worst variant (see _BWD_MEM_MULT).
@triton.autotune(
    configs=_AUTOTUNE_FWD_CONFIGS,
    key=['D', 'T'],
    prune_configs_by={'early_config_prune': _prune_fwd_configs},
)
@triton.jit(do_not_specialize=['T'])
def rms_norm_gated_fwd_kernel(
    x,
    g,
    y,
    w,
    b,
    residual,
    residual_out,
    rstd,
    eps,
    T,
    NS,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    ACTIVATION: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    EVEN_SHAPE: tl.constexpr,
):
    """Grid-stride forward: each program owns a BT-row tile stream."""
    i_s = tl.program_id(0)
    cols = tl.arange(0, BD)
    col_mask = cols < D

    if HAS_WEIGHT:
        b_w = tl.load(w + cols, mask=col_mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_b = tl.load(b + cols, mask=col_mask, other=0.0).to(tl.float32)

    NT = tl.cdiv(T, BT)
    for i_t in range(i_s, NT, NS):
        rows = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        row_off = rows[:, None] * D + cols[None, :]
        if not EVEN_SHAPE:
            row_mask = rows < T
            mask = row_mask[:, None] & col_mask[None, :]

        if EVEN_SHAPE:
            b_x = tl.load(x + row_off).to(tl.float32)
        else:
            b_x = tl.load(x + row_off, mask=mask, other=0.0).to(tl.float32)

        if HAS_RESIDUAL:
            if EVEN_SHAPE:
                b_x += tl.load(residual + row_off).to(tl.float32)
            else:
                b_x += tl.load(residual + row_off, mask=mask, other=0.0).to(tl.float32)
        if STORE_RESIDUAL_OUT:
            if EVEN_SHAPE:
                tl.store(residual_out + row_off, b_x.to(residual_out.dtype.element_ty))
            else:
                tl.store(residual_out + row_off, b_x.to(residual_out.dtype.element_ty), mask=mask)

        b_xbar = b_x if EVEN_SHAPE else tl.where(mask, b_x, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
        b_rstd = 1 / tl.sqrt(b_var + eps)
        if EVEN_SHAPE:
            tl.store(rstd + rows, b_rstd)
        else:
            tl.store(rstd + rows, b_rstd, mask=row_mask)

        b_x_hat = b_x * b_rstd[:, None]
        b_y = b_x_hat * b_w[None, :] if HAS_WEIGHT else b_x_hat
        if HAS_BIAS:
            b_y = b_y + b_b[None, :]

        if EVEN_SHAPE:
            b_g = tl.load(g + row_off).to(tl.float32)
        else:
            b_g = tl.load(g + row_off, mask=mask, other=0.0).to(tl.float32)

        if ACTIVATION == 0:
            b_y = b_y * b_g * tl.sigmoid(b_g)
        else:
            b_y = b_y * tl.sigmoid(b_g)

        if EVEN_SHAPE:
            tl.store(y + row_off, b_y.to(y.dtype.element_ty))
        else:
            tl.store(y + row_off, b_y.to(y.dtype.element_ty), mask=mask)


# Key = exactly the prune inputs: D -> BD, RECOMPUTE_OUTPUT -> the large-BD memory
# multiplier, T -> max_bt/EVEN_SHAPE. HAS_WEIGHT / HAS_BIAS / ACTIVATION change the
# compiled binary but not the chosen BT; the prune model covers their worst-case
# UB demand instead (see _BWD_MEM_MULT).
@triton.autotune(
    configs=_AUTOTUNE_BWD_CONFIGS,
    key=['D', 'RECOMPUTE_OUTPUT', 'T'],
    prune_configs_by={'early_config_prune': _prune_bwd_configs},
)
@triton.jit(do_not_specialize=['T'])
def rms_norm_gated_bwd_kernel(
    x,
    g,
    w,
    b,
    y,
    dy,
    dx,
    dg,
    dw,
    db,
    dresidual,
    dresidual_in,
    rstd,
    T,
    NS,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    ACTIVATION: tl.constexpr,
    STORE_DRESIDUAL: tl.constexpr,
    HAS_DRESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RECOMPUTE_OUTPUT: tl.constexpr,
    EVEN_SHAPE: tl.constexpr,
):
    """Grid-stride backward: each program owns a BT-row tile stream.

    Gate gradients are stored before the dx path, so Ascend can release their temporaries and keep BT within the UB budget.
    """
    i_s = tl.program_id(0)
    cols = tl.arange(0, BD)
    col_mask = cols < D

    if HAS_WEIGHT:
        b_w = tl.load(w + cols, mask=col_mask, other=0.0).to(tl.float32)
        b_dw = tl.zeros((BD,), dtype=tl.float32)
    if HAS_BIAS:
        b_b = tl.load(b + cols, mask=col_mask, other=0.0).to(tl.float32)
        b_db = tl.zeros((BD,), dtype=tl.float32)

    NT = tl.cdiv(T, BT)

    for i_t in range(i_s, NT, NS):
        rows = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        row_off = rows[:, None] * D + cols[None, :]
        if EVEN_SHAPE:
            b_x = tl.load(x + row_off).to(tl.float32)
        else:
            mask = (rows < T)[:, None] & col_mask[None, :]
            b_x = tl.load(x + row_off, mask=mask, other=0.0).to(tl.float32)

        if EVEN_SHAPE:
            b_rstd = tl.load(rstd + rows)
        else:
            b_rstd = tl.load(rstd + rows, mask=rows < T, other=0.0)
        b_xhat = b_x * b_rstd[:, None]
        if not EVEN_SHAPE:
            mask = (rows < T)[:, None] & col_mask[None, :]
            b_xhat = tl.where(mask, b_xhat, 0.0)

        b_y = b_xhat * b_w[None, :] if HAS_WEIGHT else b_xhat
        if HAS_BIAS:
            b_y = b_y + b_b[None, :]

        if EVEN_SHAPE:
            b_g = tl.load(g + row_off).to(tl.float32)
        else:
            b_g = tl.load(g + row_off, mask=mask, other=0.0).to(tl.float32)
        if EVEN_SHAPE:
            b_dy = tl.load(dy + row_off).to(tl.float32)
        else:
            b_dy = tl.load(dy + row_off, mask=mask, other=0.0).to(tl.float32)
        b_sigmoid_g = tl.sigmoid(b_g)
        if ACTIVATION == 0:
            # silu'(g) = sigmoid(g) * (1 + g * (1 - sigmoid(g)))
            b_dsilu = b_sigmoid_g * (1 + b_g * (1 - b_sigmoid_g))
            b_gate = b_g * b_sigmoid_g
            if EVEN_SHAPE:
                tl.store(dg + row_off, (b_dy * b_y * b_dsilu).to(dg.dtype.element_ty))
            else:
                tl.store(dg + row_off, (b_dy * b_y * b_dsilu).to(dg.dtype.element_ty), mask=mask)
        else:
            b_gate = b_sigmoid_g
            if EVEN_SHAPE:
                tl.store(dg + row_off, (b_dy * b_y * b_sigmoid_g * (1 - b_sigmoid_g)).to(dg.dtype.element_ty))
            else:
                tl.store(dg + row_off, (b_dy * b_y * b_sigmoid_g * (1 - b_sigmoid_g)).to(dg.dtype.element_ty), mask=mask)
        # dg needs pre-gate b_y; the recomputed output must include the gate to match the caller's linear input.
        if RECOMPUTE_OUTPUT:
            if EVEN_SHAPE:
                tl.store(y + row_off, (b_y * b_gate).to(y.dtype.element_ty))
            else:
                tl.store(y + row_off, (b_y * b_gate).to(y.dtype.element_ty), mask=mask)
        b_dy = b_dy * b_gate

        if HAS_WEIGHT:
            if EVEN_SHAPE:
                b_dw += tl.sum(b_dy * b_xhat, axis=0)
            else:
                b_dw += tl.sum(tl.where(mask, b_dy * b_xhat, 0.0), axis=0)
            b_wdy = b_dy * b_w[None, :]
        else:
            b_wdy = b_dy
        if HAS_BIAS:
            if EVEN_SHAPE:
                b_db += tl.sum(b_dy, axis=0)
            else:
                b_db += tl.sum(tl.where(mask, b_dy, 0.0), axis=0)

        b_c1 = tl.sum(b_xhat * b_wdy, axis=1) / D
        b_dx = (b_wdy - b_xhat * b_c1[:, None]) * b_rstd[:, None]

        if HAS_DRESIDUAL:
            if EVEN_SHAPE:
                b_dx += tl.load(dresidual + row_off).to(tl.float32)
            else:
                b_dx += tl.load(dresidual + row_off, mask=mask, other=0.0).to(tl.float32)
        if STORE_DRESIDUAL:
            if EVEN_SHAPE:
                tl.store(dresidual_in + row_off, b_dx.to(dresidual_in.dtype.element_ty))
            else:
                tl.store(dresidual_in + row_off, b_dx.to(dresidual_in.dtype.element_ty), mask=mask)
        if EVEN_SHAPE:
            tl.store(dx + row_off, b_dx.to(dx.dtype.element_ty))
        else:
            tl.store(dx + row_off, b_dx.to(dx.dtype.element_ty), mask=mask)

    if HAS_WEIGHT:
        tl.store(dw + i_s * D + cols, b_dw, mask=col_mask)
    if HAS_BIAS:
        tl.store(db + i_s * D + cols, b_db, mask=col_mask)


def _rms_norm_gated_fwd_impl(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    eps: float = 1e-5,
    residual: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    residual_dtype: torch.dtype | None = None,
):
    if residual is not None:
        residual_dtype = residual.dtype
    T, D = x.shape
    if residual is not None:
        assert residual.shape == (T, D)
    if weight is not None:
        assert weight.shape == (D,)
    if bias is not None:
        assert bias.shape == (D,)

    y = torch.empty_like(x, dtype=x.dtype if out_dtype is None else out_dtype)
    if residual is not None or (residual_dtype is not None and residual_dtype != x.dtype):
        residual_out = torch.empty(T, D, device=x.device, dtype=residual_dtype)
    else:
        residual_out = None
    rstd = torch.empty((T,), dtype=torch.float, device=x.device)

    dtype_size = max(
        x.dtype.itemsize,
        g.dtype.itemsize,
        y.dtype.itemsize,
        residual.dtype.itemsize if residual is not None else 0,
    )
    BD, _, NS = _launch_config(
        T=T, D=D, device_index=x.device.index, is_forward=True, dtype_size=dtype_size
    )
    act_id = _activation_id(activation=activation)
    rms_norm_gated_fwd_kernel[(NS,)](
        x=x,
        g=g,
        y=y,
        w=weight,
        b=bias,
        residual=residual,
        residual_out=residual_out,
        rstd=rstd,
        eps=eps,
        T=T,
        NS=NS,
        D=D,
        BD=BD,
        ACTIVATION=act_id,
        STORE_RESIDUAL_OUT=residual_out is not None,
        HAS_RESIDUAL=residual is not None,
        HAS_WEIGHT=weight is not None,
        HAS_BIAS=bias is not None,
    )
    return y, rstd, residual_out


@torch.library.custom_op("mojo_npu_triton_a5::rms_norm_gated_fwd", mutates_args=())
def _rms_norm_gated_fwd_op(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    activation: str,
    eps: float,
    residual: Optional[torch.Tensor],
    residual_dtype: Optional[torch.dtype],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y, rstd, residual_out = _rms_norm_gated_fwd_impl(
        x, g, weight, bias, activation, eps, residual, None, residual_dtype
    )
    return y, rstd, residual_out if residual_out is not None else x.new_empty(0)


@_rms_norm_gated_fwd_op.register_fake
def _rms_norm_gated_fwd_fake(x, g, weight, bias, activation, eps, residual, residual_dtype):
    del g, weight, bias, activation, eps
    rows = x.numel() // x.shape[-1]
    if residual is not None:
        residual_dtype = residual.dtype
    if residual is not None or (residual_dtype is not None and residual_dtype != x.dtype):
        residual_out = torch.empty(x.shape, dtype=residual_dtype, device=x.device)
    else:
        residual_out = x.new_empty(0)
    return torch.empty_like(x), torch.empty(rows, dtype=torch.float32, device=x.device), residual_out


def rms_norm_gated_fwd(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    eps: float = 1e-5,
    residual: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    residual_dtype: torch.dtype | None = None,
):
    # A real residual_out may be empty (T == 0), so do not use numel() to detect
    # the sentinel returned by the custom op.
    has_residual_out = residual is not None or (
        residual_dtype is not None and residual_dtype != x.dtype
    )
    if out_dtype is not None:
        y, rstd, residual_out = _rms_norm_gated_fwd_impl(
            x, g, weight, bias, activation, eps, residual, out_dtype, residual_dtype
        )
    else:
        y, rstd, residual_out = _rms_norm_gated_fwd_op(
            x, g, weight, bias, activation, float(eps), residual, residual_dtype
        )
        if not has_residual_out:
            residual_out = None
    return y, None, rstd, residual_out if residual_out is not None else x


def _rms_norm_gated_bwd_impl(
    dy: torch.Tensor,
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    eps: float = 1e-5,
    rstd: torch.Tensor | None = None,
    dresidual: torch.Tensor | None = None,
    has_residual: bool = False,
    x_dtype: torch.dtype | None = None,
    recompute_output: bool = False,
):
    T, D = x.shape
    assert dy.shape == (T, D)
    if dresidual is not None:
        assert dresidual.shape == (T, D)
    if weight is not None:
        assert weight.shape == (D,)
    if bias is not None:
        assert bias.shape == (D,)

    dx = torch.empty_like(x) if x_dtype is None else torch.empty(T, D, dtype=x_dtype, device=x.device)
    dg = torch.empty_like(g) if x_dtype is None else torch.empty(T, D, dtype=x_dtype, device=x.device)
    dresidual_in = torch.empty_like(x) if has_residual and dx.dtype != x.dtype else None
    y = torch.empty(T, D, dtype=dy.dtype, device=dy.device) if recompute_output else None

    dtype_size = max(
        x.dtype.itemsize,
        g.dtype.itemsize,
        dy.dtype.itemsize,
        dresidual.dtype.itemsize if dresidual is not None else 0,
    )
    BD, _, NS = _launch_config(
        T=T,
        D=D,
        device_index=x.device.index,
        is_forward=False,
        recompute_output=recompute_output,
        dtype_size=dtype_size,
    )

    dw = torch.empty((NS, D), dtype=torch.float, device=weight.device) if weight is not None else None
    db = torch.empty((NS, D), dtype=torch.float, device=bias.device) if bias is not None else None

    act_id = _activation_id(activation=activation)
    rms_norm_gated_bwd_kernel[(NS,)](
        x=x,
        g=g,
        w=weight,
        b=bias,
        y=y,
        dy=dy,
        dx=dx,
        dg=dg,
        dw=dw,
        db=db,
        dresidual=dresidual,
        dresidual_in=dresidual_in,
        rstd=rstd,
        T=T,
        NS=NS,
        D=D,
        BD=BD,
        ACTIVATION=act_id,
        STORE_DRESIDUAL=dresidual_in is not None,
        HAS_DRESIDUAL=dresidual is not None,
        HAS_WEIGHT=weight is not None,
        HAS_BIAS=bias is not None,
        RECOMPUTE_OUTPUT=y is not None,
    )
    dw = dw.sum(0).to(weight.dtype) if weight is not None else None
    db = db.sum(0).to(bias.dtype) if bias is not None else None
    if has_residual and dx.dtype == x.dtype:
        dresidual_in = dx
    return (dx, dg, dw, db, dresidual_in) if not recompute_output else (dx, dg, dw, db, dresidual_in, y)


@torch.library.custom_op("mojo_npu_triton_a5::rms_norm_gated_bwd", mutates_args=())
def _rms_norm_gated_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    g: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    activation: str,
    eps: float,
    rstd: Optional[torch.Tensor],
    dresidual: Optional[torch.Tensor],
    has_residual: bool,
    x_dtype: Optional[torch.dtype],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dx, dg, dw, db, dresidual_in = _rms_norm_gated_bwd_impl(
        dy, x, g, weight, bias, activation, eps, rstd, dresidual, has_residual, x_dtype, False
    )
    # Aliased outputs are rejected by custom_op (including two sentinels sharing
    # one storage); the public wrapper restores the dresidual_in is dx contract.
    if dresidual_in is not None and dresidual_in.data_ptr() == dx.data_ptr():
        dresidual_in = None
    return (
        dx,
        dg,
        dw if dw is not None else x.new_empty(0),
        db if db is not None else x.new_empty(0),
        dresidual_in if dresidual_in is not None else x.new_empty(0),
    )


@_rms_norm_gated_bwd_op.register_fake
def _rms_norm_gated_bwd_fake(dy, x, g, weight, bias, activation, eps, rstd, dresidual, has_residual, x_dtype):
    del dy, g, activation, eps, rstd, dresidual
    dtype = x.dtype if x_dtype is None else x_dtype
    if has_residual and dtype != x.dtype:
        dresidual_in = torch.empty_like(x)
    else:
        dresidual_in = x.new_empty(0)
    return (
        torch.empty_like(x, dtype=dtype),
        torch.empty_like(x, dtype=dtype),
        x.new_empty(0) if weight is None else torch.empty_like(weight),
        x.new_empty(0) if bias is None else torch.empty_like(bias),
        dresidual_in,
    )


def rms_norm_gated_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    eps: float = 1e-5,
    rstd: torch.Tensor | None = None,
    dresidual: torch.Tensor | None = None,
    has_residual: bool = False,
    x_dtype: torch.dtype | None = None,
    recompute_output: bool = False,
):
    if recompute_output:
        return _rms_norm_gated_bwd_impl(
            dy, x, g, weight, bias, activation, eps, rstd, dresidual, has_residual, x_dtype, True
        )
    dx, dg, dw, db, dresidual_in = _rms_norm_gated_bwd_op(
        dy, x, g, weight, bias, activation, float(eps), rstd, dresidual, has_residual, x_dtype
    )
    if dw.numel() == 0:
        dw = None
    if db.numel() == 0:
        db = None
    if has_residual:
        dresidual_in = dx if dresidual_in.numel() == 0 else dresidual_in
    else:
        dresidual_in = None
    return dx, dg, dw, db, dresidual_in
