# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Batch-invariant single-launch flash attention backward (deterministic FAG).

Ported from catlass ``77b330d``:
``examples/python/tla_dsl/tla/kernel/attention/flash_attention_score_grad_batch_invariant/flash_attention_score_grad_batch_invariant.py``.
Device logic is retained; host validation, workspace and launch live in
``_fa_bwd_host.py``. The delivered API uses BNSD/BSND, sparse 0/3 and GQA.

Structure of this delivery:
- Ownership: one logical owner per (batch, kv_head, kv_shard, q_shard). The
  partition uses only the single-sample shape and a fixed logical target:
  P = min(4, ceil(K/128)) KV shards and
  R = min(ceil(32/(N2*P)), max(1, T//2)) Q shards, T = G*ceil(Q/128). Long square causal doubles R when the
  owner count per head group is even and mirrors owner pairs; non-square
  causal and short square causal use grid-stride placement. All causal paths
  skip fully masked tiles. The same sample keeps its owners across batch size,
  batch position on the same device.
- PRE: the caller supplies forward max, sum and attention output. PRE computes
  delta per row from attention output and dY, then zeroes empty gradient partials.
  P and unscaled dS enter MM3/4/5 in the io dtype.
- MAIN: KV-outer / Q-inner continuous pipeline. Each KV shard writes a private
  FP32 dQ slice (L0C FIX add per KV tile); dK/dV accumulate the whole query
  chain in L0C and publish once per KV tile, with R private partials when R>1.
- POST: dQ shards are summed in fixed shard order in FP32 with a single scale
  and one rounding to the output dtype; dK/dV use the same fixed-order reducer
  when R>1. With R==1, MAIN writes dK/dV directly through FIX and applies
  scale only to dK. dV is never scaled.
Sequence tails use logical origins throughout; only smaller head dimensions
are padded by the host under the explicit user contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import catlass.tla as tla

BlockM = 128
KV_TILE_SIZE = 128
REDUCE_TILE = 128


@dataclass
class FlashAttentionGradTilingData:
    """Host/kernel tiling scalars for the fused attention backward.

    Runtime int/float fields lower to scalar kernel arguments. Constexpr
    fields select the scheduling and writeback paths at compile time.
    """

    batch: int = 0
    num_q_heads: int = 0
    num_kv_heads: int = 0
    actual_q: int = 0
    actual_k: int = 0
    kv_partition: int = 1
    q_partition: int = 1
    group: int = 1
    scale: float = 0.0
    sparse_mode: tla.Constexpr[int] = 0
    prune_causal: tla.Constexpr[bool] = False
    direct_kv: tla.Constexpr[bool] = False
    mirror_owners: tla.Constexpr[bool] = False
    q_batch_stride: int = 0
    q_head_stride: int = 0
    q_tok_stride: int = 0
    k_batch_stride: int = 0
    k_head_stride: int = 0
    k_tok_stride: int = 0
    v_batch_stride: int = 0
    v_head_stride: int = 0
    v_tok_stride: int = 0
    dy_batch_stride: int = 0
    dy_head_stride: int = 0
    dy_tok_stride: int = 0
    dq_batch_stride: int = 0
    dq_head_stride: int = 0
    dq_tok_stride: int = 0
    dk_batch_stride: int = 0
    dk_head_stride: int = 0
    dk_tok_stride: int = 0
    dv_batch_stride: int = 0
    dv_head_stride: int = 0
    dv_tok_stride: int = 0


@tla.jit
def _prefetch_kv_tile(
    gm_k: tla.Tensor,
    gm_v: tla.Tensor,
    k_head_base,
    v_head_base,
    token_start,
    token_count,
    kv_l1_slot,
    l1_k_storage,
    l1_v_storage,
    mutex_l1_kv_0,
    mutex_l1_kv_1,
    tiling_data: FlashAttentionGradTilingData,
):
    tile_size = 128
    head_dim = 128
    if kv_l1_slot == 0:
        mutex_l1_kv_0.lock(pipe=tla.pipes.MTE2)
    else:
        mutex_l1_kv_1.lock(pipe=tla.pipes.MTE2)
    tile_layout = tla.make_layout(
        tla.make_shape(tile_size, head_dim),
        tla.make_stride(head_dim, 1),
        origin_shape=tla.make_shape(token_count, head_dim),
    )
    l1_k_ptr = l1_k_storage + kv_l1_slot * tile_size * head_dim
    l1_v_ptr = l1_v_storage + kv_l1_slot * tile_size * head_dim
    l1_k = tla.make_tensor_like(l1_k_ptr, tla.make_tensor(l1_k_ptr, tile_layout), tla.arch.zN)
    l1_v = tla.make_tensor_like(l1_v_ptr, tla.make_tensor(l1_v_ptr, tile_layout), tla.arch.zN)
    token_offset = token_start.to(tla.Int64)
    k_offset = k_head_base + token_offset * tla.as_numeric(tiling_data.k_tok_stride).to(tla.Int64)
    v_offset = v_head_base + token_offset * tla.as_numeric(tiling_data.v_tok_stride).to(tla.Int64)
    tla.copy(
        l1_k,
        tla.make_tensor(
            gm_k.ptr + k_offset,
            tla.make_layout(
                tla.make_shape(tile_size, head_dim),
                tla.make_stride(tiling_data.k_tok_stride, 1),
                origin_shape=tla.make_shape(token_count, head_dim),
            ),
        ),
    )
    tla.copy(
        l1_v,
        tla.make_tensor(
            gm_v.ptr + v_offset,
            tla.make_layout(
                tla.make_shape(tile_size, head_dim),
                tla.make_stride(tiling_data.v_tok_stride, 1),
                origin_shape=tla.make_shape(token_count, head_dim),
            ),
        ),
    )
    if kv_l1_slot == 0:
        mutex_l1_kv_0.unlock(pipe=tla.pipes.MTE2)
    else:
        mutex_l1_kv_1.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _first_visible_q_tile(kv_tile_idx, causal_offset, q_tile_count, tile_size):
    return max(0, min((kv_tile_idx * tile_size - causal_offset) // tile_size, q_tile_count))


@tla.jit
def _fill_zero_ub(tile: tla.Tensor, rows):
    """Zero the shared FP32 UB tile before the first masked-partial store."""
    if tla.arch.sub_block_idx() == 0:
        with tla.vec.func(mode="simd"):
            mask_zero = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            zero_reg = tla.full(0.0, dtype=tla.Float32)
            for zr in tla.range(rows):
                tla.tile_view(tile, tla.make_shape(1, 64), tla.make_coord(zr, 0)).store(zero_reg, mask=mask_zero)
                tla.tile_view(tile, tla.make_shape(1, 64), tla.make_coord(zr, 1)).store(zero_reg, mask=mask_zero)


@dataclass
class _ScoreTile:
    """Current Q/KV tile coordinates and addresses for MM1/2 and Vector."""

    kv_l1_slot: object
    kv_token_start: object
    kv_token_count: object
    q_token_start: object
    q_token_count: object
    q_offset: object
    dy_offset: object
    stats_tile_row: object
    stream_step: object


@dataclass
class _Mm12Buffers:
    gm_dy: object
    gm_q: object
    l0a_ptr: object
    l0b_ptr: object
    l0c_mm123_ptr: object
    l1_dy_storage: object
    l1_k_storage: object
    l1_q_storage: object
    l1_v_storage: object
    ub_dp_storage: object
    ub_qk_ptr: object


@dataclass
class _Mm12Sync:
    flag_score_slot_0: object
    flag_score_slot_1: object
    mutex_l0_operands_0: object
    mutex_l0_operands_1: object
    mutex_l0c_mm123_ping: object
    mutex_l0c_mm123_pong: object
    mutex_l1_input_0: object
    mutex_l1_input_1: object
    mutex_l1_input_2: object


@tla.jit
def mm_12(
    tile: _ScoreTile,
    pipeline_delay,
    tiling_data: FlashAttentionGradTilingData,
    buffers: _Mm12Buffers,
    sync: _Mm12Sync,
):
    """MM1 QK^T and MM2 dYV^T; publish the score slot to Vector."""
    kv_l1_slot = tile.kv_l1_slot
    kv_token_count = tile.kv_token_count
    q_offset = tile.q_offset
    dy_offset = tile.dy_offset
    q_token_count = tile.q_token_count
    pipeline_step = tile.stream_step
    gm_dy = buffers.gm_dy
    gm_q = buffers.gm_q
    l0a_ptr = buffers.l0a_ptr
    l0b_ptr = buffers.l0b_ptr
    l0c_mm123_ptr = buffers.l0c_mm123_ptr
    l1_dy_storage = buffers.l1_dy_storage
    l1_k_storage = buffers.l1_k_storage
    l1_q_storage = buffers.l1_q_storage
    l1_v_storage = buffers.l1_v_storage
    ub_dp_storage = buffers.ub_dp_storage
    ub_qk_ptr = buffers.ub_qk_ptr
    flag_score_slot_0 = sync.flag_score_slot_0
    flag_score_slot_1 = sync.flag_score_slot_1
    mutex_l0_operands_0 = sync.mutex_l0_operands_0
    mutex_l0_operands_1 = sync.mutex_l0_operands_1
    mutex_l0c_mm123_ping = sync.mutex_l0c_mm123_ping
    mutex_l0c_mm123_pong = sync.mutex_l0c_mm123_pong
    mutex_l1_input_0 = sync.mutex_l1_input_0
    mutex_l1_input_1 = sync.mutex_l1_input_1
    mutex_l1_input_2 = sync.mutex_l1_input_2
    tile_size = 128
    head_dim = 128
    vector_rows = 64
    l1_slots = 3
    score_slots = 2
    reduction_step = pipeline_step
    score_slot = reduction_step % score_slots
    l1_slot = reduction_step % l1_slots
    l1_q_ptr = l1_q_storage + l1_slot * tile_size * tile_size
    l1_dy_ptr = l1_dy_storage + l1_slot * tile_size * tile_size
    l1_k_ptr = l1_k_storage + kv_l1_slot * tile_size * head_dim
    l1_v_ptr = l1_v_storage + kv_l1_slot * tile_size * head_dim
    ub_qk_slot_ptr = ub_qk_ptr + score_slot * vector_rows * tile_size
    ub_dp_slot_ptr = ub_dp_storage + score_slot * vector_rows * tile_size
    q_tile_layout = tla.make_layout(
        tla.make_shape(tile_size, head_dim),
        tla.make_stride(head_dim, 1),
        origin_shape=tla.make_shape(q_token_count, head_dim),
    )
    kv_transpose_layout = tla.make_layout(
        tla.make_shape(head_dim, tile_size),
        tla.make_stride(tile_size, 1),
        origin_shape=tla.make_shape(head_dim, kv_token_count),
    )
    score_tile_layout = tla.make_layout(
        tla.make_shape(tile_size, tile_size),
        tla.make_stride(tile_size, 1),
        origin_shape=tla.make_shape(q_token_count, kv_token_count),
    )
    l1_q = tla.make_tensor_like(l1_q_ptr, tla.make_tensor(l1_q_ptr, q_tile_layout), tla.arch.zN)
    l1_dy = tla.make_tensor_like(l1_dy_ptr, tla.make_tensor(l1_dy_ptr, q_tile_layout), tla.arch.zN)
    l1_k_transpose = tla.make_tensor_like(l1_k_ptr, tla.make_tensor(l1_k_ptr, kv_transpose_layout), tla.arch.nZ)
    l1_v_transpose = tla.make_tensor_like(l1_v_ptr, tla.make_tensor(l1_v_ptr, kv_transpose_layout), tla.arch.nZ)
    if l1_slot == 0:
        mutex_l1_input_0.lock(pipe=tla.pipes.MTE2)
    elif l1_slot == 1:
        mutex_l1_input_1.lock(pipe=tla.pipes.MTE2)
    else:
        mutex_l1_input_2.lock(pipe=tla.pipes.MTE2)
    tla.copy(
        l1_q,
        tla.make_tensor(
            gm_q.ptr + q_offset,
            tla.make_layout(
                tla.make_shape(tile_size, head_dim),
                tla.make_stride(tiling_data.q_tok_stride, 1),
                origin_shape=tla.make_shape(q_token_count, head_dim),
            ),
        ),
    )
    tla.copy(
        l1_dy,
        tla.make_tensor(
            gm_dy.ptr + dy_offset,
            tla.make_layout(
                tla.make_shape(tile_size, head_dim),
                tla.make_stride(tiling_data.dy_tok_stride, 1),
                origin_shape=tla.make_shape(q_token_count, head_dim),
            ),
        ),
    )
    if l1_slot == 0:
        mutex_l1_input_0.unlock(pipe=tla.pipes.MTE2)
    elif l1_slot == 1:
        mutex_l1_input_1.unlock(pipe=tla.pipes.MTE2)
    else:
        mutex_l1_input_2.unlock(pipe=tla.pipes.MTE2)
    # Keep Q/dY in this slot until MM5 takes the last operand.
    if l1_slot == 0:
        mutex_l1_input_0.lock(pipe=tla.pipes.MTE1)
    elif l1_slot == 1:
        mutex_l1_input_1.lock(pipe=tla.pipes.MTE1)
    else:
        mutex_l1_input_2.lock(pipe=tla.pipes.MTE1)
    mm123_sequence = 2 * pipeline_step + max(pipeline_step - pipeline_delay, 0)
    mm123_slot = mm123_sequence % 2
    operand_sequence = 2 * pipeline_step + 3 * max(pipeline_step - pipeline_delay, 0)
    operand_slot = operand_sequence % 2
    if operand_slot == 0:
        mutex_l0_operands_0.lock(pipe=tla.pipes.MTE1)
    else:
        mutex_l0_operands_1.lock(pipe=tla.pipes.MTE1)
    l0a_operand = tla.make_tensor_like(l0a_ptr + operand_slot * tile_size * head_dim, l1_q, tla.arch.zN)
    l0b_operand = tla.make_tensor_like(l0b_ptr + operand_slot * tile_size * head_dim, l1_k_transpose, tla.arch.nZ)
    l0c_result = tla.make_tensor_like(
        l0c_mm123_ptr + mm123_slot * tile_size * tile_size,
        tla.make_tensor(l0c_mm123_ptr + mm123_slot * tile_size * tile_size, score_tile_layout),
        tla.arch.L0Clayout,
    )
    tla.copy(l0a_operand, l1_q)
    tla.copy(l0b_operand, l1_k_transpose)
    if operand_slot == 0:
        mutex_l0_operands_0.unlock(pipe=tla.pipes.MTE1)
    else:
        mutex_l0_operands_1.unlock(pipe=tla.pipes.MTE1)
    if operand_slot == 0:
        mutex_l0_operands_0.lock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0_operands_1.lock(pipe=tla.pipes.CUBE)
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.lock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0c_mm123_pong.lock(pipe=tla.pipes.CUBE)
    tla.mmad(l0c_result, l0a_operand, l0b_operand, init_c=True)
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.unlock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0c_mm123_pong.unlock(pipe=tla.pipes.CUBE)
    if operand_slot == 0:
        mutex_l0_operands_0.unlock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0_operands_1.unlock(pipe=tla.pipes.CUBE)
    if reduction_step >= score_slots:
        if score_slot == 0:
            tla.cross_core_wait_flag(flag_score_slot_0, tla.pipes.FIX)
        else:
            tla.cross_core_wait_flag(flag_score_slot_1, tla.pipes.FIX)
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.lock(pipe=tla.pipes.FIX)
    else:
        mutex_l0c_mm123_pong.lock(pipe=tla.pipes.FIX)
    tla.copy(
        tla.make_tensor(ub_qk_slot_ptr, score_tile_layout),
        l0c_result,
        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
    )
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.unlock(pipe=tla.pipes.FIX)
    else:
        mutex_l0c_mm123_pong.unlock(pipe=tla.pipes.FIX)
    mm123_slot = (mm123_sequence + 1) % 2
    operand_slot = (operand_sequence + 1) % 2
    if operand_slot == 0:
        mutex_l0_operands_0.lock(pipe=tla.pipes.MTE1)
    else:
        mutex_l0_operands_1.lock(pipe=tla.pipes.MTE1)
    l0a_operand = tla.make_tensor_like(l0a_ptr + operand_slot * tile_size * head_dim, l1_dy, tla.arch.zN)
    l0b_operand = tla.make_tensor_like(l0b_ptr + operand_slot * tile_size * head_dim, l1_v_transpose, tla.arch.nZ)
    l0c_result = tla.make_tensor_like(
        l0c_mm123_ptr + mm123_slot * tile_size * tile_size,
        tla.make_tensor(l0c_mm123_ptr + mm123_slot * tile_size * tile_size, score_tile_layout),
        tla.arch.L0Clayout,
    )
    tla.copy(l0a_operand, l1_dy)
    tla.copy(l0b_operand, l1_v_transpose)
    if operand_slot == 0:
        mutex_l0_operands_0.unlock(pipe=tla.pipes.MTE1)
    else:
        mutex_l0_operands_1.unlock(pipe=tla.pipes.MTE1)
    if operand_slot == 0:
        mutex_l0_operands_0.lock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0_operands_1.lock(pipe=tla.pipes.CUBE)
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.lock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0c_mm123_pong.lock(pipe=tla.pipes.CUBE)
    tla.mmad(l0c_result, l0a_operand, l0b_operand, init_c=True)
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.unlock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0c_mm123_pong.unlock(pipe=tla.pipes.CUBE)
    if operand_slot == 0:
        mutex_l0_operands_0.unlock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0_operands_1.unlock(pipe=tla.pipes.CUBE)
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.lock(pipe=tla.pipes.FIX)
    else:
        mutex_l0c_mm123_pong.lock(pipe=tla.pipes.FIX)
    tla.copy(
        tla.make_tensor(ub_dp_slot_ptr, score_tile_layout),
        l0c_result,
        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
    )
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.unlock(pipe=tla.pipes.FIX)
    else:
        mutex_l0c_mm123_pong.unlock(pipe=tla.pipes.FIX)
    if score_slot == 0:
        tla.cross_core_set_flag(flag_score_slot_0, tla.pipes.FIX)
    else:
        tla.cross_core_set_flag(flag_score_slot_1, tla.pipes.FIX)


@tla.jit
def _store_p_and_ds_row(
    reg_p_even,
    reg_p_odd,
    reg_ds_even,
    reg_ds_odd,
    io_dtype,
    cast_even,
    cast_odd,
    mask_f32,
    mask_io,
    ub_p_zn_full,
    ub_ds_zn_full,
    vector_row_idx,
    vector_rows,
):
    reg_p_io = tla.bitwise_or(
        reg_p_odd.to(io_dtype, cast_odd, mask=mask_f32),
        reg_p_even.to(io_dtype, cast_even, mask=mask_f32),
        mask=mask_io,
    )
    reg_ds_io = tla.bitwise_or(
        reg_ds_odd.to(io_dtype, cast_odd, mask=mask_f32),
        reg_ds_even.to(io_dtype, cast_even, mask=mask_f32),
        mask=mask_io,
    )
    tla.tile_view(
        ub_p_zn_full,
        tla.make_shape(1, 128),
        tla.make_coord(vector_row_idx, 0),
    ).store(
        reg_p_io,
        params=tla.params.BlockStoreParams(block_stride=vector_rows),
        mask=mask_io,
    )
    tla.tile_view(
        ub_ds_zn_full,
        tla.make_shape(1, 128),
        tla.make_coord(vector_row_idx, 0),
    ).store(
        reg_ds_io,
        params=tla.params.BlockStoreParams(block_stride=vector_rows),
        mask=mask_io,
    )


@dataclass
class _PAndDsBuffers:
    gm_delta: object
    gm_max: object
    gm_sum: object
    l1_ds_storage: object
    l1_p_storage: object
    ub_dp_storage: object
    ub_ds_storage: object
    ub_main_delta_ptr: object
    ub_p_ptr: object
    ub_qk_ptr: object
    ub_softmax_max_ptr: object
    ub_softmax_sum_ptr: object


@dataclass
class _PAndDsSync:
    flag_p_ds_l1_slot_0: object
    flag_p_ds_l1_slot_1: object
    flag_p_ds_l1_slot_2: object
    flag_score_slot_0: object
    flag_score_slot_1: object
    mutex_ub_p_ds_slot_0: object
    mutex_ub_p_ds_slot_1: object


@tla.jit
def _produce_p_and_ds_tile(
    tile: _ScoreTile,
    io_dtype,
    tiling_data: FlashAttentionGradTilingData,
    buffers: _PAndDsBuffers,
    sync: _PAndDsSync,
):
    """Consume the score tile and publish P and dS to the Cube stage."""
    # Match the SIMT conversion for FP16 dS that exceeds its finite range.
    score_sat_mode = tla.params.SatMode.SAT
    if tla.const_expr(io_dtype == tla.Float16):
        score_sat_mode = tla.params.SatMode.NOSAT
    kv_token_start = tile.kv_token_start
    kv_token_count = tile.kv_token_count
    q_token_start = tile.q_token_start
    q_token_count = tile.q_token_count
    stats_tile_row = tile.stats_tile_row
    dy_offset = tile.dy_offset
    pipeline_step = tile.stream_step
    gm_delta = buffers.gm_delta
    gm_max = buffers.gm_max
    gm_sum = buffers.gm_sum
    l1_ds_storage = buffers.l1_ds_storage
    l1_p_storage = buffers.l1_p_storage
    ub_dp_storage = buffers.ub_dp_storage
    ub_ds_storage = buffers.ub_ds_storage
    ub_main_delta_ptr = buffers.ub_main_delta_ptr
    ub_p_ptr = buffers.ub_p_ptr
    ub_qk_ptr = buffers.ub_qk_ptr
    ub_softmax_max_ptr = buffers.ub_softmax_max_ptr
    ub_softmax_sum_ptr = buffers.ub_softmax_sum_ptr
    flag_p_ds_l1_slot_0 = sync.flag_p_ds_l1_slot_0
    flag_p_ds_l1_slot_1 = sync.flag_p_ds_l1_slot_1
    flag_p_ds_l1_slot_2 = sync.flag_p_ds_l1_slot_2
    flag_score_slot_0 = sync.flag_score_slot_0
    flag_score_slot_1 = sync.flag_score_slot_1
    mutex_ub_p_ds_slot_0 = sync.mutex_ub_p_ds_slot_0
    mutex_ub_p_ds_slot_1 = sync.mutex_ub_p_ds_slot_1
    tile_size = 128
    head_dim = 128
    accumulator_dtype = tla.Float32
    vector_rows = 64
    vector_participants = 2
    l1_slots = 3
    score_slots = 2
    vector_layout = tla.make_layout(tla.make_shape(vector_rows, head_dim), tla.make_stride(head_dim, 1))
    statistics_layout = tla.make_layout(tla.make_shape(vector_rows, 8), tla.make_stride(8, 1))
    reduction_step = pipeline_step
    # Both layouts express dY strides in whole head rows.
    delta_tile_row = dy_offset // tla.Int64(head_dim)
    delta_row_stride = tiling_data.dy_tok_stride // head_dim
    delta_row_stride_i64 = tla.as_numeric(delta_row_stride).to(tla.Int64)
    score_slot = reduction_step % score_slots
    stats_offset = score_slot * vector_rows * 8
    ub_softmax_max = tla.make_tensor(ub_softmax_max_ptr + stats_offset, statistics_layout)
    ub_softmax_sum = tla.make_tensor(ub_softmax_sum_ptr + stats_offset, statistics_layout)
    ub_main_delta = tla.make_tensor(ub_main_delta_ptr + stats_offset, statistics_layout)
    l1_slot = reduction_step % l1_slots
    l1_p_ptr = l1_p_storage + l1_slot * tile_size * tile_size
    l1_ds_ptr = l1_ds_storage + l1_slot * tile_size * tile_size
    ub_qk_slot_ptr = ub_qk_ptr + score_slot * vector_rows * tile_size
    ub_dp_slot_ptr = ub_dp_storage + score_slot * vector_rows * tile_size
    ub_p_slot_ptr = ub_p_ptr + score_slot * vector_rows * tile_size
    ub_ds_slot_ptr = ub_ds_storage + score_slot * vector_rows * tile_size
    ub_qk_tensor = tla.make_tensor(ub_qk_slot_ptr, vector_layout)
    ub_dp_tensor = tla.make_tensor(ub_dp_slot_ptr, vector_layout)
    ub_p_zn_full = tla.make_tensor_like(
        ub_p_slot_ptr, tla.make_tensor(ub_p_slot_ptr, vector_layout), tla.arch.zNUnAlign
    )
    ub_ds_zn_full = tla.make_tensor_like(
        ub_ds_slot_ptr,
        tla.make_tensor(ub_ds_slot_ptr, vector_layout),
        tla.arch.zNUnAlign,
    )
    score_tile_layout = tla.make_layout(
        tla.make_shape(tile_size, tile_size),
        tla.make_stride(tile_size, 1),
        origin_shape=tla.make_shape(q_token_count, kv_token_count),
    )
    vector_split_rows = (q_token_count + 1) // 2
    vector_token_count = min(
        vector_split_rows,
        max(0, q_token_count - tla.arch.sub_block_idx() * vector_split_rows),
    )
    vector_score_layout = tla.make_layout(
        tla.make_shape(vector_rows, tile_size),
        tla.make_stride(tile_size, 1),
        origin_shape=tla.make_shape(vector_token_count, kv_token_count),
    )
    packed_layout = tla.make_layout(
        tla.make_shape(head_dim // 16, vector_rows * 16),
        tla.make_stride(vector_token_count * 16, 1),
    )
    ub_p_packed = tla.make_tensor(ub_p_slot_ptr, packed_layout)
    ub_ds_packed = tla.make_tensor(ub_ds_slot_ptr, packed_layout)
    ub_p_zn_unaligned = tla.make_tensor_like(
        ub_p_slot_ptr,
        tla.make_tensor(ub_p_slot_ptr, vector_score_layout),
        tla.arch.zNUnAlign,
    )
    ub_ds_zn_unaligned = tla.make_tensor_like(
        ub_ds_slot_ptr,
        tla.make_tensor(ub_ds_slot_ptr, vector_score_layout),
        tla.arch.zNUnAlign,
    )
    l1_p = tla.make_tensor_like(l1_p_ptr, tla.make_tensor(l1_p_ptr, score_tile_layout), tla.arch.zN)
    l1_ds = tla.make_tensor_like(l1_ds_ptr, tla.make_tensor(l1_ds_ptr, score_tile_layout), tla.arch.zN)
    vector_sub_id = tla.arch.sub_block_idx()
    if vector_sub_id < vector_participants:
        vector_row_start = vector_sub_id * vector_split_rows
        main_stats_row_start = stats_tile_row + vector_row_start.to(tla.Int64)
        if score_slot == 0:
            tla.cross_core_wait_flag(flag_score_slot_0, tla.pipes.VECTOR)
        else:
            tla.cross_core_wait_flag(flag_score_slot_1, tla.pipes.VECTOR)
        if score_slot == 0:
            mutex_ub_p_ds_slot_0.lock(pipe=tla.pipes.MTE2)
        else:
            mutex_ub_p_ds_slot_1.lock(pipe=tla.pipes.MTE2)
        if q_token_count == tile_size:
            with tla.vec.func(mode="simd"):
                tla.copy(
                    ub_softmax_max,
                    tla.make_tensor(
                        gm_max.ptr + main_stats_row_start * tla.Int64(8),
                        statistics_layout,
                    ),
                )
                tla.copy(
                    ub_softmax_sum,
                    tla.make_tensor(
                        gm_sum.ptr + main_stats_row_start * tla.Int64(8),
                        statistics_layout,
                    ),
                )
                tla.copy(
                    ub_main_delta,
                    tla.make_tensor(
                        gm_delta.ptr
                        + (delta_tile_row + vector_row_start.to(tla.Int64) * delta_row_stride_i64) * tla.Int64(8),
                        tla.make_layout(
                            tla.make_shape(vector_rows, 8),
                            tla.make_stride(delta_row_stride * 8, 1),
                        ),
                    ),
                )
        if score_slot == 0:
            mutex_ub_p_ds_slot_0.unlock(pipe=tla.pipes.MTE2)
        else:
            mutex_ub_p_ds_slot_1.unlock(pipe=tla.pipes.MTE2)
        if score_slot == 0:
            mutex_ub_p_ds_slot_0.lock(pipe=tla.pipes.VECTOR)
        else:
            mutex_ub_p_ds_slot_1.lock(pipe=tla.pipes.VECTOR)
        fully_visible = True
        if tla.const_expr(tiling_data.sparse_mode == 3):
            fully_visible = (
                kv_token_start + kv_token_count - 1 <= q_token_start + tiling_data.actual_k - tiling_data.actual_q
            )
        if q_token_count == tile_size and kv_token_count == tile_size and fully_visible:
            with tla.vec.func(mode="simd"):
                mask_f32 = tla.create_mask(pattern=tla.mask.ALL, dtype=accumulator_dtype)
                mask_io = tla.create_mask(pattern=tla.mask.ALL, dtype=io_dtype)
                cast_even = tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ZERO,
                    sat_mode=score_sat_mode,
                    round_mode=tla.params.RoundMode.CAST_RINT,
                )
                cast_odd = tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ONE,
                    sat_mode=score_sat_mode,
                    round_mode=tla.params.RoundMode.CAST_RINT,
                )
                reg_zero = tla.full(0.0, dtype=accumulator_dtype)
                for vector_row_idx in tla.range(vector_rows):
                    reg_softmax_max = tla.tile_view(
                        ub_softmax_max,
                        tla.make_shape(1, 1),
                        tla.make_coord(vector_row_idx, 0),
                    ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                    reg_softmax_sum = tla.tile_view(
                        ub_softmax_sum,
                        tla.make_shape(1, 1),
                        tla.make_coord(vector_row_idx, 0),
                    ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                    reg_delta = tla.tile_view(
                        ub_main_delta,
                        tla.make_shape(1, 1),
                        tla.make_coord(vector_row_idx, 0),
                    ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                    reg_qk_even, reg_qk_odd = tla.tile_view(
                        ub_qk_tensor,
                        tla.make_shape(1, 128),
                        tla.make_coord(vector_row_idx, 0),
                    ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
                    reg_dp_even, reg_dp_odd = tla.tile_view(
                        ub_dp_tensor,
                        tla.make_shape(1, 128),
                        tla.make_coord(vector_row_idx, 0),
                    ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
                    reg_logits_even = tla.mul(reg_qk_even, tiling_data.scale, mask=mask_f32)
                    reg_logits_odd = tla.mul(reg_qk_odd, tiling_data.scale, mask=mask_f32)
                    reg_logits_even = tla.sub(reg_logits_even, reg_softmax_max, mask=mask_f32)
                    reg_logits_odd = tla.sub(reg_logits_odd, reg_softmax_max, mask=mask_f32)
                    reg_p_even = tla.exp(reg_logits_even, mask=mask_f32)
                    reg_p_odd = tla.exp(reg_logits_odd, mask=mask_f32)
                    reg_p_even = tla.div(reg_p_even, reg_softmax_sum, mask=mask_f32)
                    reg_p_odd = tla.div(reg_p_odd, reg_softmax_sum, mask=mask_f32)
                    reg_dp_even = tla.sub(reg_dp_even, reg_delta, mask=mask_f32)
                    reg_dp_odd = tla.sub(reg_dp_odd, reg_delta, mask=mask_f32)
                    reg_ds_even = tla.mul(reg_p_even, reg_dp_even, mask=mask_f32)
                    reg_ds_odd = tla.mul(reg_p_odd, reg_dp_odd, mask=mask_f32)
                    _store_p_and_ds_row(
                        reg_p_even,
                        reg_p_odd,
                        reg_ds_even,
                        reg_ds_odd,
                        io_dtype,
                        cast_even,
                        cast_odd,
                        mask_f32,
                        mask_io,
                        ub_p_zn_full,
                        ub_ds_zn_full,
                        vector_row_idx,
                        vector_rows,
                    )
        elif q_token_count == tile_size:
            with tla.vec.func(mode="simd"):
                mask_f32 = tla.create_mask(pattern=tla.mask.ALL, dtype=accumulator_dtype)
                mask_io = tla.create_mask(pattern=tla.mask.ALL, dtype=io_dtype)
                cast_even = tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ZERO,
                    sat_mode=score_sat_mode,
                    round_mode=tla.params.RoundMode.CAST_RINT,
                )
                cast_odd = tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ONE,
                    sat_mode=score_sat_mode,
                    round_mode=tla.params.RoundMode.CAST_RINT,
                )
                reg_zero = tla.full(0.0, dtype=accumulator_dtype)
                for vector_row_idx in tla.range(vector_rows):
                    reg_softmax_max = tla.tile_view(
                        ub_softmax_max,
                        tla.make_shape(1, 1),
                        tla.make_coord(vector_row_idx, 0),
                    ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                    reg_softmax_sum = tla.tile_view(
                        ub_softmax_sum,
                        tla.make_shape(1, 1),
                        tla.make_coord(vector_row_idx, 0),
                    ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                    reg_delta = tla.tile_view(
                        ub_main_delta,
                        tla.make_shape(1, 1),
                        tla.make_coord(vector_row_idx, 0),
                    ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                    reg_qk_even, reg_qk_odd = tla.tile_view(
                        ub_qk_tensor,
                        tla.make_shape(1, 128),
                        tla.make_coord(vector_row_idx, 0),
                    ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
                    reg_dp_even, reg_dp_odd = tla.tile_view(
                        ub_dp_tensor,
                        tla.make_shape(1, 128),
                        tla.make_coord(vector_row_idx, 0),
                    ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
                    reg_logits_even = tla.mul(reg_qk_even, tiling_data.scale, mask=mask_f32)
                    reg_logits_odd = tla.mul(reg_qk_odd, tiling_data.scale, mask=mask_f32)
                    reg_logits_even = tla.sub(reg_logits_even, reg_softmax_max, mask=mask_f32)
                    reg_logits_odd = tla.sub(reg_logits_odd, reg_softmax_max, mask=mask_f32)
                    reg_p_even = tla.exp(reg_logits_even, mask=mask_f32)
                    reg_p_odd = tla.exp(reg_logits_odd, mask=mask_f32)
                    reg_p_even = tla.div(reg_p_even, reg_softmax_sum, mask=mask_f32)
                    reg_p_odd = tla.div(reg_p_odd, reg_softmax_sum, mask=mask_f32)
                    valid_columns = kv_token_count
                    if tla.const_expr(tiling_data.sparse_mode == 3):
                        valid_columns = min(
                            kv_token_count,
                            max(
                                0,
                                q_token_start
                                + vector_row_start
                                + vector_row_idx
                                + tiling_data.actual_k
                                - tiling_data.actual_q
                                - kv_token_start
                                + 1,
                            ),
                        )
                    mask_even = tla.update_mask((valid_columns + 1) // 2, dtype=accumulator_dtype)[0]
                    mask_odd = tla.update_mask(valid_columns // 2, dtype=accumulator_dtype)[0]
                    reg_p_even = tla.where(mask_even, reg_p_even, reg_zero)
                    reg_p_odd = tla.where(mask_odd, reg_p_odd, reg_zero)
                    reg_dp_even = tla.sub(reg_dp_even, reg_delta, mask=mask_f32)
                    reg_dp_odd = tla.sub(reg_dp_odd, reg_delta, mask=mask_f32)
                    reg_ds_even = tla.mul(reg_p_even, reg_dp_even, mask=mask_f32)
                    reg_ds_odd = tla.mul(reg_p_odd, reg_dp_odd, mask=mask_f32)
                    reg_ds_even = tla.where(mask_even, reg_ds_even, reg_zero)
                    reg_ds_odd = tla.where(mask_odd, reg_ds_odd, reg_zero)
                    _store_p_and_ds_row(
                        reg_p_even,
                        reg_p_odd,
                        reg_ds_even,
                        reg_ds_odd,
                        io_dtype,
                        cast_even,
                        cast_odd,
                        mask_f32,
                        mask_io,
                        ub_p_zn_full,
                        ub_ds_zn_full,
                        vector_row_idx,
                        vector_rows,
                    )
        else:
            with tla.vec.func(mode="simt", thread_block_dim=256):
                thread_idx, _, _ = tla.arch.thread_idx()
                q_row_idx = thread_idx // 4
                column_lane = thread_idx % 4
                if q_row_idx < vector_token_count:
                    q_token_idx = q_token_start + vector_row_start + q_row_idx
                    stats_row_idx = main_stats_row_start + q_row_idx.to(tla.Int64)
                    row_softmax_max = gm_max[stats_row_idx, 0]
                    row_softmax_sum = gm_sum[stats_row_idx, 0]
                    row_delta = gm_delta[
                        delta_tile_row + (vector_row_start + q_row_idx).to(tla.Int64) * delta_row_stride_i64,
                        0,
                    ]
                    for kv_col_idx in tla.range(column_lane, kv_token_count, 4):
                        probability = tla.as_numeric(0.0)
                        grad_score = tla.as_numeric(0.0)
                        allowed = True
                        if tla.const_expr(tiling_data.sparse_mode == 3):
                            allowed = (
                                kv_token_start + kv_col_idx <= q_token_idx + tiling_data.actual_k - tiling_data.actual_q
                            )
                        if allowed:
                            probability = (
                                tla.exp(ub_qk_tensor[q_row_idx, kv_col_idx] * tiling_data.scale - row_softmax_max)
                                / row_softmax_sum
                            )
                            grad_score = probability * (ub_dp_tensor[q_row_idx, kv_col_idx] - row_delta)
                        packed_row_idx = q_row_idx * 16 + kv_col_idx % 16
                        ub_p_packed[kv_col_idx // 16, packed_row_idx] = probability.to(io_dtype)
                        ub_ds_packed[kv_col_idx // 16, packed_row_idx] = grad_score.to(io_dtype)
        if score_slot == 0:
            mutex_ub_p_ds_slot_0.unlock(pipe=tla.pipes.VECTOR)
        else:
            mutex_ub_p_ds_slot_1.unlock(pipe=tla.pipes.VECTOR)
        if reduction_step >= l1_slots:
            if l1_slot == 0:
                tla.cross_core_wait_flag(flag_p_ds_l1_slot_0, tla.pipes.MTE3)
            elif l1_slot == 1:
                tla.cross_core_wait_flag(flag_p_ds_l1_slot_1, tla.pipes.MTE3)
            else:
                tla.cross_core_wait_flag(flag_p_ds_l1_slot_2, tla.pipes.MTE3)
        if score_slot == 0:
            mutex_ub_p_ds_slot_0.lock(pipe=tla.pipes.MTE3)
        else:
            mutex_ub_p_ds_slot_1.lock(pipe=tla.pipes.MTE3)
        if vector_token_count > 0:
            with tla.vec.func(mode="simd"):
                tla.copy(
                    tla.tile_view(
                        l1_p,
                        tla.make_shape(vector_split_rows, kv_token_count),
                        tla.make_coord(vector_sub_id, 0),
                    ),
                    ub_p_zn_unaligned,
                )
                tla.copy(
                    tla.tile_view(
                        l1_ds,
                        tla.make_shape(vector_split_rows, kv_token_count),
                        tla.make_coord(vector_sub_id, 0),
                    ),
                    ub_ds_zn_unaligned,
                )
        if score_slot == 0:
            mutex_ub_p_ds_slot_0.unlock(pipe=tla.pipes.MTE3)
        else:
            mutex_ub_p_ds_slot_1.unlock(pipe=tla.pipes.MTE3)
        if l1_slot == 0:
            tla.cross_core_set_flag(flag_p_ds_l1_slot_0, tla.pipes.MTE3)
        elif l1_slot == 1:
            tla.cross_core_set_flag(flag_p_ds_l1_slot_1, tla.pipes.MTE3)
        else:
            tla.cross_core_set_flag(flag_p_ds_l1_slot_2, tla.pipes.MTE3)
        if score_slot == 0:
            tla.cross_core_set_flag(flag_score_slot_0, tla.pipes.MTE3)
        else:
            tla.cross_core_set_flag(flag_score_slot_1, tla.pipes.MTE3)


@tla.jit
def _reduce_gradient_shards(
    workspace_ptr,
    output_ptr,
    tile_idx,
    sequence_length,
    num_heads,
    batch_stride,
    head_stride,
    token_stride,
    scale,
    apply_scale: tla.Constexpr[bool],
    partitions,
    slice_stride,
    ub_acc_ptr,
    ub_stage_ptr,
    ub_io_ptr,
    post_tile_rows: tla.Constexpr[int],
    input_ping,
    input_pong,
    output_slot,
):
    """Prefetch shard inputs through two slots; preserve FP32 sum order.

    MTE2 and VECTOR alternate ownership of each UB input slot. The
    output has its own VECTOR -> MTE3 -> VECTOR completion chain.
    """
    head_dim = 128
    half_dim = 64
    grad_io_dtype = output_ptr.dtype
    grad_sat_mode = tla.params.SatMode.SAT
    if tla.const_expr(grad_io_dtype == tla.Float16):
        grad_sat_mode = tla.params.SatMode.NOSAT
    grad_tiles_per_head = (sequence_length + post_tile_rows - 1) // post_tile_rows
    grad_head_row = tile_idx // grad_tiles_per_head
    grad_token_start = tile_idx % grad_tiles_per_head * post_tile_rows
    grad_valid_rows = min(post_tile_rows, sequence_length - grad_token_start)
    grad_workspace_row = grad_head_row.to(tla.Int64) * tla.as_numeric(sequence_length).to(tla.Int64) + tla.as_numeric(
        grad_token_start
    ).to(tla.Int64)
    grad_output_offset = (
        (grad_head_row // num_heads).to(tla.Int64) * tla.as_numeric(batch_stride).to(tla.Int64)
        + (grad_head_row % num_heads).to(tla.Int64) * tla.as_numeric(head_stride).to(tla.Int64)
        + grad_token_start.to(tla.Int64) * tla.as_numeric(token_stride).to(tla.Int64)
    )
    grad_tile_layout = tla.make_layout(
        tla.make_shape(post_tile_rows, head_dim),
        tla.make_stride(head_dim, 1),
        origin_shape=tla.make_shape(grad_valid_rows, head_dim),
    )
    grad_gm_layout = tla.make_layout(
        tla.make_shape(post_tile_rows, head_dim),
        tla.make_stride(token_stride, 1),
        origin_shape=tla.make_shape(grad_valid_rows, head_dim),
    )
    ub_acc = tla.make_tensor(ub_acc_ptr, grad_tile_layout)
    ub_stage = tla.make_tensor(ub_stage_ptr, grad_tile_layout)
    ub_io = tla.make_tensor(ub_io_ptr, grad_tile_layout)
    grad_slice_base = workspace_ptr + grad_workspace_row * tla.Int64(128)
    input_ping.lock(pipe=tla.pipes.MTE2)
    tla.copy(ub_stage, tla.make_tensor(grad_slice_base, grad_tile_layout))
    input_ping.unlock(pipe=tla.pipes.MTE2)
    if partitions > 1:
        input_pong.lock(pipe=tla.pipes.MTE2)
        tla.copy(
            tla.make_tensor(ub_stage_ptr + post_tile_rows * head_dim, grad_tile_layout),
            tla.make_tensor(grad_slice_base + slice_stride, grad_tile_layout),
        )
        input_pong.unlock(pipe=tla.pipes.MTE2)
    input_ping.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simd"):
        mask_init = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        for init_row_idx in tla.range(grad_valid_rows):
            init_even, init_odd = tla.tile_view(
                ub_stage, tla.make_shape(1, head_dim), tla.make_coord(init_row_idx, 0)
            ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
            tla.tile_view(ub_acc, tla.make_shape(1, half_dim), tla.make_coord(init_row_idx, 0)).store(
                init_even, mask=mask_init
            )
            tla.tile_view(ub_acc, tla.make_shape(1, half_dim), tla.make_coord(init_row_idx, 1)).store(
                init_odd, mask=mask_init
            )
    input_ping.unlock(pipe=tla.pipes.VECTOR)
    for shard_idx in tla.range(1, partitions):
        next_shard = shard_idx + 1
        if next_shard < partitions:
            if next_shard % 2 == 0:
                input_ping.lock(pipe=tla.pipes.MTE2)
                tla.copy(
                    tla.make_tensor(ub_stage_ptr, grad_tile_layout),
                    tla.make_tensor(
                        grad_slice_base + next_shard.to(tla.Int64) * tla.as_numeric(slice_stride).to(tla.Int64),
                        grad_tile_layout,
                    ),
                )
                input_ping.unlock(pipe=tla.pipes.MTE2)
            else:
                input_pong.lock(pipe=tla.pipes.MTE2)
                tla.copy(
                    tla.make_tensor(ub_stage_ptr + post_tile_rows * head_dim, grad_tile_layout),
                    tla.make_tensor(
                        grad_slice_base + next_shard.to(tla.Int64) * tla.as_numeric(slice_stride).to(tla.Int64),
                        grad_tile_layout,
                    ),
                )
                input_pong.unlock(pipe=tla.pipes.MTE2)
        stage_offset = shard_idx % 2 * post_tile_rows * head_dim
        ub_stage = tla.make_tensor(ub_stage_ptr + stage_offset, grad_tile_layout)
        if shard_idx % 2 == 0:
            input_ping.lock(pipe=tla.pipes.VECTOR)
        else:
            input_pong.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            mask_add = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            for add_row_idx in tla.range(grad_valid_rows):
                add_even, add_odd = tla.tile_view(
                    ub_stage,
                    tla.make_shape(1, head_dim),
                    tla.make_coord(add_row_idx, 0),
                ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
                sum_even = tla.tile_view(ub_acc, tla.make_shape(1, half_dim), tla.make_coord(add_row_idx, 0)).load()
                sum_odd = tla.tile_view(ub_acc, tla.make_shape(1, half_dim), tla.make_coord(add_row_idx, 1)).load()
                sum_even = tla.add(sum_even, add_even, mask=mask_add)
                sum_odd = tla.add(sum_odd, add_odd, mask=mask_add)
                tla.tile_view(ub_acc, tla.make_shape(1, half_dim), tla.make_coord(add_row_idx, 0)).store(
                    sum_even, mask=mask_add
                )
                tla.tile_view(ub_acc, tla.make_shape(1, half_dim), tla.make_coord(add_row_idx, 1)).store(
                    sum_odd, mask=mask_add
                )
        if shard_idx % 2 == 0:
            input_ping.unlock(pipe=tla.pipes.VECTOR)
        else:
            input_pong.unlock(pipe=tla.pipes.VECTOR)
    output_slot.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simd"):
        mask_scale = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        mask_io = tla.create_mask(pattern=tla.mask.ALL, dtype=grad_io_dtype)
        cast_even = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=grad_sat_mode,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        cast_odd = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ONE,
            sat_mode=grad_sat_mode,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        for out_row_idx in tla.range(grad_valid_rows):
            out_even = tla.tile_view(ub_acc, tla.make_shape(1, half_dim), tla.make_coord(out_row_idx, 0)).load()
            out_odd = tla.tile_view(ub_acc, tla.make_shape(1, half_dim), tla.make_coord(out_row_idx, 1)).load()
            if tla.const_expr(apply_scale):
                out_even = tla.mul(out_even, scale, mask=mask_scale)
                out_odd = tla.mul(out_odd, scale, mask=mask_scale)
            out_io = tla.bitwise_or(
                out_even.to(grad_io_dtype, cast_even, mask=mask_scale),
                out_odd.to(grad_io_dtype, cast_odd, mask=mask_scale),
                mask=mask_io,
            )
            tla.tile_view(ub_io, tla.make_shape(1, head_dim), tla.make_coord(out_row_idx, 0)).store(
                out_io, mask=mask_io
            )
    output_slot.unlock(pipe=tla.pipes.VECTOR)
    output_slot.lock(pipe=tla.pipes.MTE3)
    tla.copy(tla.make_tensor(output_ptr + grad_output_offset, grad_gm_layout), ub_io)
    output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def publish_kv_gradients(
    kv_l1_slot,
    kv_token_start,
    kv_token_count,
    dk_head_base,
    dv_head_base,
    dkv_acc_base,
    tiling_data: FlashAttentionGradTilingData,
    mutex_l1_kv_0,
    mutex_l1_kv_1,
    gm_dk_acc,
    gm_dv_acc,
    gm_dk,
    gm_dv,
    l0c_dk_ptr,
    l0c_dv_ptr,
    mutex_l0c_dk,
    mutex_l0c_dv,
):
    """Store completed dK/dV and release the retired K/V reads."""
    tile_size = 128
    head_dim = 128
    if kv_l1_slot == 0:
        mutex_l1_kv_0.unlock(pipe=tla.pipes.MTE1)
    else:
        mutex_l1_kv_1.unlock(pipe=tla.pipes.MTE1)
    token_offset = kv_token_start.to(tla.Int64)
    kv_layout = tla.make_layout(
        tla.make_shape(tile_size, head_dim),
        tla.make_stride(head_dim, 1),
        origin_shape=tla.make_shape(kv_token_count, head_dim),
    )
    if tla.const_expr(tiling_data.direct_kv):
        dk_offset = dk_head_base + token_offset * tla.as_numeric(tiling_data.dk_tok_stride).to(tla.Int64)
        dk_layout = tla.make_layout(
            tla.make_shape(tile_size, head_dim),
            tla.make_stride(tiling_data.dk_tok_stride, 1),
            origin_shape=tla.make_shape(kv_token_count, head_dim),
        )
        mutex_l0c_dk.lock(pipe=tla.pipes.FIX)
        tla.copy(
            tla.make_tensor(gm_dk.ptr + dk_offset, dk_layout),
            tla.make_tensor_like(l0c_dk_ptr, tla.make_tensor(l0c_dk_ptr, kv_layout), tla.arch.L0Clayout),
            tla.params.CopyL0C2DstParams(
                quant_mode=tla.params.QuantMode.PER_TENSOR,
                quant_scale=tiling_data.scale,
            ),
        )
        mutex_l0c_dk.unlock(pipe=tla.pipes.FIX)
        dv_offset = dv_head_base + token_offset * tla.as_numeric(tiling_data.dv_tok_stride).to(tla.Int64)
        dv_layout = tla.make_layout(
            tla.make_shape(tile_size, head_dim),
            tla.make_stride(tiling_data.dv_tok_stride, 1),
            origin_shape=tla.make_shape(kv_token_count, head_dim),
        )
        mutex_l0c_dv.lock(pipe=tla.pipes.FIX)
        tla.copy(
            tla.make_tensor(gm_dv.ptr + dv_offset, dv_layout),
            tla.make_tensor_like(l0c_dv_ptr, tla.make_tensor(l0c_dv_ptr, kv_layout), tla.arch.L0Clayout),
            tla.params.CopyL0C2DstParams(),
        )
        mutex_l0c_dv.unlock(pipe=tla.pipes.FIX)
    else:
        kv_acc_offset = dkv_acc_base + token_offset * tla.Int64(head_dim)
        mutex_l0c_dk.lock(pipe=tla.pipes.FIX)
        tla.copy(
            tla.make_tensor(gm_dk_acc.ptr + kv_acc_offset, kv_layout),
            tla.make_tensor_like(l0c_dk_ptr, tla.make_tensor(l0c_dk_ptr, kv_layout), tla.arch.L0Clayout),
            tla.params.CopyL0C2DstParams(),
        )
        mutex_l0c_dk.unlock(pipe=tla.pipes.FIX)
        mutex_l0c_dv.lock(pipe=tla.pipes.FIX)
        tla.copy(
            tla.make_tensor(gm_dv_acc.ptr + kv_acc_offset, kv_layout),
            tla.make_tensor_like(l0c_dv_ptr, tla.make_tensor(l0c_dv_ptr, kv_layout), tla.arch.L0Clayout),
            tla.params.CopyL0C2DstParams(),
        )
        mutex_l0c_dv.unlock(pipe=tla.pipes.FIX)


@dataclass
class _Mm345Buffers:
    gm_dq_acc: object
    gm_dk_acc: object
    gm_dv_acc: object
    gm_dk: object
    gm_dv: object
    l0a_ptr: object
    l0b_ptr: object
    l0c_mm123_ptr: object
    l0c_dk_ptr: object
    l0c_dv_ptr: object
    l1_ds_storage: object
    l1_dy_storage: object
    l1_k_storage: object
    l1_p_storage: object
    l1_q_storage: object


@dataclass
class _Mm345Sync:
    flag_p_ds_l1_slot_0: object
    flag_p_ds_l1_slot_1: object
    flag_p_ds_l1_slot_2: object
    mutex_l1_kv_0: object
    mutex_l1_kv_1: object
    mutex_l1_input_0: object
    mutex_l1_input_1: object
    mutex_l1_input_2: object
    mutex_l0_operands_0: object
    mutex_l0_operands_1: object
    mutex_l0c_mm123_ping: object
    mutex_l0c_mm123_pong: object
    mutex_l0c_dk: object
    mutex_l0c_dv: object


@dataclass
class _PendingGradientTile:
    """Tile ready for MM3/4/5. first_q_step is -1 after the first Q tile."""

    kv_l1_slot: object
    kv_token_start: object
    kv_token_count: object
    q_token_count: object
    dq_acc_offset: object
    first_q_step: object
    is_last_q_tile: object


@tla.jit
def mm345(
    tile: _PendingGradientTile,
    stream_step,
    shard_token_start,
    dk_head_base,
    dv_head_base,
    dkv_acc_base,
    pipeline_delay,
    tiling_data: FlashAttentionGradTilingData,
    buffers: _Mm345Buffers,
    sync: _Mm345Sync,
):
    """Consume the previous task; publish dK/dV only on its final Q tile."""
    kv_l1_slot = tile.kv_l1_slot
    kv_token_start = tile.kv_token_start
    kv_token_count = tile.kv_token_count
    q_token_count = tile.q_token_count
    dq_acc_offset = tile.dq_acc_offset
    first_q_step = tile.first_q_step
    is_last_q_tile = tile.is_last_q_tile
    l1_q_storage = buffers.l1_q_storage
    l1_dy_storage = buffers.l1_dy_storage
    l1_k_storage = buffers.l1_k_storage
    l1_p_storage = buffers.l1_p_storage
    l1_ds_storage = buffers.l1_ds_storage
    flag_p_ds_l1_slot_0 = sync.flag_p_ds_l1_slot_0
    flag_p_ds_l1_slot_1 = sync.flag_p_ds_l1_slot_1
    flag_p_ds_l1_slot_2 = sync.flag_p_ds_l1_slot_2
    mutex_l0_operands_0 = sync.mutex_l0_operands_0
    mutex_l0_operands_1 = sync.mutex_l0_operands_1
    l0a_ptr = buffers.l0a_ptr
    l0b_ptr = buffers.l0b_ptr
    l0c_mm123_ptr = buffers.l0c_mm123_ptr
    mutex_l0c_mm123_ping = sync.mutex_l0c_mm123_ping
    mutex_l0c_mm123_pong = sync.mutex_l0c_mm123_pong
    gm_dq_acc = buffers.gm_dq_acc
    mutex_l1_input_0 = sync.mutex_l1_input_0
    mutex_l1_input_1 = sync.mutex_l1_input_1
    mutex_l1_input_2 = sync.mutex_l1_input_2
    l0c_dk_ptr = buffers.l0c_dk_ptr
    mutex_l0c_dk = sync.mutex_l0c_dk
    l0c_dv_ptr = buffers.l0c_dv_ptr
    mutex_l0c_dv = sync.mutex_l0c_dv
    mutex_l1_kv_0 = sync.mutex_l1_kv_0
    mutex_l1_kv_1 = sync.mutex_l1_kv_1
    gm_dk_acc = buffers.gm_dk_acc
    gm_dv_acc = buffers.gm_dv_acc
    gm_dk = buffers.gm_dk
    gm_dv = buffers.gm_dv
    first_q_contribution = kv_token_start == shard_token_start
    pipeline_step = stream_step
    tile_size = 128
    head_dim = 128
    l1_slots = 3
    reduction_step = max(pipeline_step - pipeline_delay, 0)
    l1_slot = reduction_step % l1_slots
    l1_q_ptr = l1_q_storage + l1_slot * tile_size * tile_size
    l1_dy_ptr = l1_dy_storage + l1_slot * tile_size * tile_size
    l1_k_ptr = l1_k_storage + kv_l1_slot * tile_size * head_dim
    l1_p_ptr = l1_p_storage + l1_slot * tile_size * tile_size
    l1_ds_ptr = l1_ds_storage + l1_slot * tile_size * tile_size
    q_tile_layout = tla.make_layout(
        tla.make_shape(tile_size, head_dim),
        tla.make_stride(head_dim, 1),
        origin_shape=tla.make_shape(q_token_count, head_dim),
    )
    kv_tile_layout = tla.make_layout(
        tla.make_shape(tile_size, head_dim),
        tla.make_stride(head_dim, 1),
        origin_shape=tla.make_shape(kv_token_count, head_dim),
    )
    score_tile_layout = tla.make_layout(
        tla.make_shape(tile_size, tile_size),
        tla.make_stride(tile_size, 1),
        origin_shape=tla.make_shape(q_token_count, kv_token_count),
    )
    score_transpose_layout = tla.make_layout(
        tla.make_shape(tile_size, tile_size),
        tla.make_stride(tile_size, 1),
        origin_shape=tla.make_shape(kv_token_count, q_token_count),
    )
    l1_k = tla.make_tensor_like(l1_k_ptr, tla.make_tensor(l1_k_ptr, kv_tile_layout), tla.arch.zN)
    l1_ds = tla.make_tensor_like(l1_ds_ptr, tla.make_tensor(l1_ds_ptr, score_tile_layout), tla.arch.zN)
    l1_p_transpose = tla.make_tensor_like(l1_p_ptr, tla.make_tensor(l1_p_ptr, score_transpose_layout), tla.arch.nZ)
    l1_ds_transpose = tla.make_tensor_like(l1_ds_ptr, tla.make_tensor(l1_ds_ptr, score_transpose_layout), tla.arch.nZ)
    l1_q_operand_b = tla.make_tensor_like(l1_q_ptr, tla.make_tensor(l1_q_ptr, q_tile_layout), tla.arch.zN)
    l1_dy_operand_b = tla.make_tensor_like(l1_dy_ptr, tla.make_tensor(l1_dy_ptr, q_tile_layout), tla.arch.zN)
    if l1_slot == 0:
        tla.cross_core_wait_flag(flag_p_ds_l1_slot_0, tla.pipes.MTE1)
    elif l1_slot == 1:
        tla.cross_core_wait_flag(flag_p_ds_l1_slot_1, tla.pipes.MTE1)
    else:
        tla.cross_core_wait_flag(flag_p_ds_l1_slot_2, tla.pipes.MTE1)
    mm123_sequence = 2 * (pipeline_step + 1) + reduction_step
    mm123_slot = mm123_sequence % 2
    operand_sequence = 2 * (pipeline_step + 1) + 3 * reduction_step
    operand_slot = (operand_sequence + 0) % 2
    if operand_slot == 0:
        mutex_l0_operands_0.lock(pipe=tla.pipes.MTE1)
    else:
        mutex_l0_operands_1.lock(pipe=tla.pipes.MTE1)
    l0a_operand = tla.make_tensor_like(l0a_ptr + operand_slot * tile_size * head_dim, l1_ds, tla.arch.zN)
    l0b_operand = tla.make_tensor_like(l0b_ptr + operand_slot * tile_size * head_dim, l1_k, tla.arch.nZ)
    l0c_result = tla.make_tensor_like(
        l0c_mm123_ptr + mm123_slot * tile_size * tile_size,
        tla.make_tensor(l0c_mm123_ptr + mm123_slot * tile_size * tile_size, q_tile_layout),
        tla.arch.L0Clayout,
    )
    tla.copy(l0a_operand, l1_ds)
    tla.copy(l0b_operand, l1_k)
    if operand_slot == 0:
        mutex_l0_operands_0.unlock(pipe=tla.pipes.MTE1)
    else:
        mutex_l0_operands_1.unlock(pipe=tla.pipes.MTE1)
    if operand_slot == 0:
        mutex_l0_operands_0.lock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0_operands_1.lock(pipe=tla.pipes.CUBE)
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.lock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0c_mm123_pong.lock(pipe=tla.pipes.CUBE)
    tla.mmad(l0c_result, l0a_operand, l0b_operand, init_c=True)
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.unlock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0c_mm123_pong.unlock(pipe=tla.pipes.CUBE)
    if operand_slot == 0:
        mutex_l0_operands_0.unlock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0_operands_1.unlock(pipe=tla.pipes.CUBE)
    dq_acc_tile = tla.make_tensor(gm_dq_acc.ptr + dq_acc_offset, q_tile_layout)
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.lock(pipe=tla.pipes.FIX)
    else:
        mutex_l0c_mm123_pong.lock(pipe=tla.pipes.FIX)
    dq_l0c_tile = tla.make_tensor_like(
        l0c_mm123_ptr + mm123_slot * tile_size * tile_size,
        tla.make_tensor(l0c_mm123_ptr + mm123_slot * tile_size * tile_size, q_tile_layout),
        tla.arch.L0Clayout,
    )
    if first_q_contribution:
        tla.copy(dq_acc_tile, dq_l0c_tile, tla.params.CopyL0C2DstParams())
    else:
        tla.copy(
            dq_acc_tile,
            dq_l0c_tile,
            tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.ADD),
        )
    if mm123_slot == 0:
        mutex_l0c_mm123_ping.unlock(pipe=tla.pipes.FIX)
    else:
        mutex_l0c_mm123_pong.unlock(pipe=tla.pipes.FIX)
    operand_slot = (operand_sequence + 1) % 2
    if operand_slot == 0:
        mutex_l0_operands_0.lock(pipe=tla.pipes.MTE1)
    else:
        mutex_l0_operands_1.lock(pipe=tla.pipes.MTE1)
    l0a_operand = tla.make_tensor_like(
        l0a_ptr + operand_slot * tile_size * head_dim,
        l1_ds_transpose,
        tla.arch.zN,
    )
    l0b_operand = tla.make_tensor_like(
        l0b_ptr + operand_slot * tile_size * head_dim,
        l1_q_operand_b,
        tla.arch.nZ,
    )
    l0c_result = tla.make_tensor_like(
        l0c_dk_ptr,
        tla.make_tensor(l0c_dk_ptr, kv_tile_layout),
        tla.arch.L0Clayout,
    )
    tla.copy(l0a_operand, l1_ds_transpose)
    tla.copy(l0b_operand, l1_q_operand_b)
    if operand_slot == 0:
        mutex_l0_operands_0.unlock(pipe=tla.pipes.MTE1)
    else:
        mutex_l0_operands_1.unlock(pipe=tla.pipes.MTE1)
    if operand_slot == 0:
        mutex_l0_operands_0.lock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0_operands_1.lock(pipe=tla.pipes.CUBE)
    mutex_l0c_dk.lock(pipe=tla.pipes.CUBE)
    tla.mmad(l0c_result, l0a_operand, l0b_operand, init_c=reduction_step == first_q_step)
    mutex_l0c_dk.unlock(pipe=tla.pipes.CUBE)
    if operand_slot == 0:
        mutex_l0_operands_0.unlock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0_operands_1.unlock(pipe=tla.pipes.CUBE)
    operand_slot = (operand_sequence + 2) % 2
    if operand_slot == 0:
        mutex_l0_operands_0.lock(pipe=tla.pipes.MTE1)
    else:
        mutex_l0_operands_1.lock(pipe=tla.pipes.MTE1)
    l0a_operand = tla.make_tensor_like(
        l0a_ptr + operand_slot * tile_size * head_dim,
        l1_p_transpose,
        tla.arch.zN,
    )
    l0b_operand = tla.make_tensor_like(
        l0b_ptr + operand_slot * tile_size * head_dim,
        l1_dy_operand_b,
        tla.arch.nZ,
    )
    l0c_result = tla.make_tensor_like(
        l0c_dv_ptr,
        tla.make_tensor(l0c_dv_ptr, kv_tile_layout),
        tla.arch.L0Clayout,
    )
    tla.copy(l0a_operand, l1_p_transpose)
    tla.copy(l0b_operand, l1_dy_operand_b)
    if l1_slot == 0:
        mutex_l1_input_0.unlock(pipe=tla.pipes.MTE1)
    elif l1_slot == 1:
        mutex_l1_input_1.unlock(pipe=tla.pipes.MTE1)
    else:
        mutex_l1_input_2.unlock(pipe=tla.pipes.MTE1)
    if l1_slot == 0:
        tla.cross_core_set_flag(flag_p_ds_l1_slot_0, tla.pipes.MTE1)
    elif l1_slot == 1:
        tla.cross_core_set_flag(flag_p_ds_l1_slot_1, tla.pipes.MTE1)
    else:
        tla.cross_core_set_flag(flag_p_ds_l1_slot_2, tla.pipes.MTE1)
    if operand_slot == 0:
        mutex_l0_operands_0.unlock(pipe=tla.pipes.MTE1)
    else:
        mutex_l0_operands_1.unlock(pipe=tla.pipes.MTE1)
    if operand_slot == 0:
        mutex_l0_operands_0.lock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0_operands_1.lock(pipe=tla.pipes.CUBE)
    mutex_l0c_dv.lock(pipe=tla.pipes.CUBE)
    tla.mmad(l0c_result, l0a_operand, l0b_operand, init_c=reduction_step == first_q_step)
    mutex_l0c_dv.unlock(pipe=tla.pipes.CUBE)
    if operand_slot == 0:
        mutex_l0_operands_0.unlock(pipe=tla.pipes.CUBE)
    else:
        mutex_l0_operands_1.unlock(pipe=tla.pipes.CUBE)
    if is_last_q_tile != 0:
        publish_kv_gradients(
            kv_l1_slot,
            kv_token_start,
            kv_token_count,
            dk_head_base,
            dv_head_base,
            dkv_acc_base,
            tiling_data,
            mutex_l1_kv_0,
            mutex_l1_kv_1,
            gm_dk_acc,
            gm_dv_acc,
            gm_dk,
            gm_dv,
            l0c_dk_ptr,
            l0c_dv_ptr,
            mutex_l0c_dk,
            mutex_l0c_dv,
        )


@tla.jit
def _compute_delta_tiles(
    gm_dy,
    gm_out,
    gm_delta,
    tiling_data,
    head_dim,
    io_dtype,
    accumulator_dtype,
    ub_pre_delta_ptr,
    ub_pre_out_ptr,
    ub_pre_dy_ptr,
    mutex_delta_pre,
):
    pre_tile_rows = 64
    pre_aiv_id = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    pre_aiv_count = tla.arch.block_num() * 2
    total_delta_rows = tiling_data.batch * tiling_data.num_q_heads * tiling_data.actual_q
    for pre_tile_idx in tla.range(
        pre_aiv_id,
        (total_delta_rows + pre_tile_rows - 1) // pre_tile_rows,
        pre_aiv_count,
    ):
        pre_row_start = pre_tile_idx * pre_tile_rows
        pre_valid_rows = min(pre_tile_rows, total_delta_rows - pre_row_start)
        pre_input_layout = tla.make_layout(
            tla.make_shape(pre_tile_rows, head_dim),
            tla.make_stride(head_dim, 1),
            origin_shape=tla.make_shape(pre_valid_rows, head_dim),
        )
        pre_delta_layout = tla.make_layout(
            tla.make_shape(pre_tile_rows, 8),
            tla.make_stride(8, 1),
            origin_shape=tla.make_shape(pre_valid_rows, 8),
        )
        ub_pre_dy = tla.make_tensor(ub_pre_dy_ptr, pre_input_layout)
        ub_pre_out = tla.make_tensor(ub_pre_out_ptr, pre_input_layout)
        ub_pre_delta = tla.make_tensor(ub_pre_delta_ptr, pre_delta_layout)
        mutex_delta_pre.lock(pipe=tla.pipes.MTE2)
        with tla.vec.func(mode="simd"):
            tla.copy(
                ub_pre_dy,
                tla.make_tensor(
                    gm_dy.ptr + pre_row_start.to(tla.Int64) * tla.as_numeric(head_dim).to(tla.Int64),
                    pre_input_layout,
                ),
            )
            tla.copy(
                ub_pre_out,
                tla.make_tensor(
                    gm_out.ptr + pre_row_start.to(tla.Int64) * tla.as_numeric(head_dim).to(tla.Int64),
                    pre_input_layout,
                ),
            )
        mutex_delta_pre.unlock(pipe=tla.pipes.MTE2)
        mutex_delta_pre.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            cast_even = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO,
                sat_mode=tla.params.SatMode.UNKNOWN,
                round_mode=tla.params.RoundMode.CAST_NONE,
            )
            cast_odd = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ONE,
                sat_mode=tla.params.SatMode.UNKNOWN,
                round_mode=tla.params.RoundMode.CAST_NONE,
            )
            mask_io = tla.create_mask(pattern=tla.mask.ALL, dtype=io_dtype)
            mask_f32 = tla.create_mask(pattern=tla.mask.ALL, dtype=accumulator_dtype)
            mask_one = tla.update_mask(1, dtype=accumulator_dtype)[0]
            for pre_row_idx in tla.range(pre_valid_rows):
                delta_dy = tla.tile_view(
                    ub_pre_dy,
                    tla.make_shape(1, 128),
                    tla.make_coord(pre_row_idx, 0),
                ).load()
                delta_out = tla.tile_view(
                    ub_pre_out,
                    tla.make_shape(1, 128),
                    tla.make_coord(pre_row_idx, 0),
                ).load()
                delta_product_even = tla.mul(
                    delta_dy.to(accumulator_dtype, cast_even, mask=mask_io),
                    delta_out.to(accumulator_dtype, cast_even, mask=mask_io),
                    mask=mask_f32,
                )
                delta_product_odd = tla.mul(
                    delta_dy.to(accumulator_dtype, cast_odd, mask=mask_io),
                    delta_out.to(accumulator_dtype, cast_odd, mask=mask_io),
                    mask=mask_f32,
                )
                delta_sum = tla.add(
                    delta_product_even.reduce(tla.ReductionOp.ADD, mask=mask_f32),
                    delta_product_odd.reduce(tla.ReductionOp.ADD, mask=mask_f32),
                    mask=mask_one,
                )
                tla.tile_view(
                    ub_pre_delta,
                    tla.make_shape(1, 1),
                    tla.make_coord(pre_row_idx, 0),
                ).store(
                    delta_sum,
                    params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                )
        mutex_delta_pre.unlock(pipe=tla.pipes.VECTOR)
        mutex_delta_pre.lock(pipe=tla.pipes.MTE3)
        with tla.vec.func(mode="simd"):
            tla.copy(
                tla.make_tensor(
                    gm_delta.ptr + pre_row_start.to(tla.Int64) * tla.as_numeric(8).to(tla.Int64),
                    pre_delta_layout,
                ),
                ub_pre_delta,
            )
        mutex_delta_pre.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _zero_empty_gradient_partials(
    gm_dq_acc,
    gm_dk_acc,
    gm_dv_acc,
    tiling_data,
    tile_size,
    ub_zero_ptr,
    mutex_zero_tile,
):
    if tla.const_expr(tiling_data.prune_causal):
        if tla.arch.sub_block_idx() == 0:
            pre_delta = tiling_data.actual_k - tiling_data.actual_q
            pre_q_tile_count = (tiling_data.actual_q + tile_size - 1) // tile_size
            pre_kv_tile_count = (tiling_data.actual_k + tile_size - 1) // tile_size
            pre_kv_partition_count = tiling_data.kv_partition
            zero_initialized = tla.as_numeric(0)
            zero_layout = tla.make_layout(
                tla.make_shape(tile_size, tile_size),
                tla.make_stride(tile_size, 1),
            )
            zero_tile = tla.make_tensor(ub_zero_ptr, zero_layout)
            pre_nblk = tla.arch.block_num()
            pre_blk = tla.arch.block_idx()
            pre_dq_tasks = pre_kv_partition_count * tiling_data.batch * tiling_data.num_q_heads
            for task in tla.range(pre_blk, pre_dq_tasks, pre_nblk):
                p = task // (tiling_data.batch * tiling_data.num_q_heads)
                rem = task - p * tiling_data.batch * tiling_data.num_q_heads
                bi = rem // tiling_data.num_q_heads
                hq = rem - bi * tiling_data.num_q_heads
                p0 = p * pre_kv_tile_count // pre_kv_partition_count
                qlo_p = _first_visible_q_tile(p0, pre_delta, pre_q_tile_count, tile_size)
                for t in tla.range(qlo_p):
                    z_off = (
                        p.to(tla.Int64)
                        * tla.as_numeric(tiling_data.batch).to(tla.Int64)
                        * tla.as_numeric(tiling_data.num_q_heads).to(tla.Int64)
                        * tla.as_numeric(tiling_data.actual_q).to(tla.Int64)
                        + (
                            bi.to(tla.Int64) * tla.as_numeric(tiling_data.num_q_heads).to(tla.Int64)
                            + tla.as_numeric(hq).to(tla.Int64)
                        )
                        * tla.as_numeric(tiling_data.actual_q).to(tla.Int64)
                        + tla.as_numeric(t * tile_size).to(tla.Int64)
                    ) * tla.as_numeric(tile_size).to(tla.Int64)
                    z_rows = min(tile_size, tiling_data.actual_q - t * tile_size)
                    z_layout = tla.make_layout(
                        tla.make_shape(tile_size, tile_size),
                        tla.make_stride(tile_size, 1),
                        origin_shape=tla.make_shape(z_rows, tile_size),
                    )
                    if zero_initialized == 0:
                        mutex_zero_tile.lock(pipe=tla.pipes.VECTOR)
                        _fill_zero_ub(zero_tile, tile_size)
                        mutex_zero_tile.unlock(pipe=tla.pipes.VECTOR)
                        mutex_zero_tile.lock(pipe=tla.pipes.MTE3)
                        zero_initialized = 1
                    tla.copy(
                        tla.make_tensor(gm_dq_acc.ptr + z_off, z_layout),
                        tla.tile_view(
                            zero_tile,
                            tla.make_shape(tile_size, tile_size),
                            tla.make_coord(0, 0),
                        ),
                    )
            pre_q_partition_count = tiling_data.q_partition
            pre_rows_per_kv = tiling_data.group * pre_q_tile_count
            pre_rstride = (
                tiling_data.batch.to(tla.Int64)
                * tla.as_numeric(tiling_data.num_kv_heads).to(tla.Int64)
                * tla.as_numeric(tiling_data.actual_k).to(tla.Int64)
                * tla.as_numeric(tile_size).to(tla.Int64)
            )
            pre_dkv_tasks = pre_q_partition_count * tiling_data.batch * tiling_data.num_kv_heads
            if tla.const_expr(tiling_data.direct_kv):
                pre_dkv_tasks = 0
            for dtask in tla.range(pre_blk, pre_dkv_tasks, pre_nblk):
                r = dtask // (tiling_data.batch * tiling_data.num_kv_heads)
                rem2 = dtask - r * tiling_data.batch * tiling_data.num_kv_heads
                ebi = rem2 // tiling_data.num_kv_heads
                ehkv = rem2 - ebi * tiling_data.num_kv_heads
                q_shard_start = r * pre_rows_per_kv // pre_q_partition_count
                q_shard_end = (r + 1) * pre_rows_per_kv // pre_q_partition_count
                for et in tla.range(pre_kv_tile_count):
                    qlo_t = _first_visible_q_tile(et, pre_delta, pre_q_tile_count, tile_size)
                    h_begin = q_shard_start // pre_q_tile_count
                    h_end = (q_shard_end - 1) // pre_q_tile_count
                    f_end = min(q_shard_end, (h_begin + 1) * pre_q_tile_count)
                    first_head_tile_count = max(
                        0,
                        f_end - max(q_shard_start, h_begin * pre_q_tile_count + qlo_t),
                    )
                    last_head_tile_count = 0
                    if h_end > h_begin:
                        last_head_tile_count = max(0, q_shard_end - (h_end * pre_q_tile_count + qlo_t))
                    middle_head_tile_count = max(0, h_end - h_begin - 1) * max(0, pre_q_tile_count - qlo_t)
                    visible_q_tile_count = first_head_tile_count + middle_head_tile_count + last_head_tile_count
                    r_empty = 0
                    if visible_q_tile_count == 0:
                        r_empty = 1
                    if r_empty == 1:
                        t_rows = min(tile_size, tiling_data.actual_k - et * tile_size)
                        t_layout = tla.make_layout(
                            tla.make_shape(tile_size, tile_size),
                            tla.make_stride(tile_size, 1),
                            origin_shape=tla.make_shape(t_rows, tile_size),
                        )
                        t_off = r.to(tla.Int64) * tla.as_numeric(pre_rstride).to(tla.Int64) + (
                            (
                                ebi.to(tla.Int64) * tla.as_numeric(tiling_data.num_kv_heads).to(tla.Int64)
                                + tla.as_numeric(ehkv).to(tla.Int64)
                            )
                            * tla.as_numeric(tiling_data.actual_k).to(tla.Int64)
                            + tla.as_numeric(et * tile_size).to(tla.Int64)
                        ) * tla.as_numeric(tile_size).to(tla.Int64)
                        if zero_initialized == 0:
                            mutex_zero_tile.lock(pipe=tla.pipes.VECTOR)
                            _fill_zero_ub(zero_tile, tile_size)
                            mutex_zero_tile.unlock(pipe=tla.pipes.VECTOR)
                            mutex_zero_tile.lock(pipe=tla.pipes.MTE3)
                            zero_initialized = 1
                        tla.copy(
                            tla.make_tensor(gm_dk_acc.ptr + t_off, t_layout),
                            tla.tile_view(
                                zero_tile,
                                tla.make_shape(tile_size, tile_size),
                                tla.make_coord(0, 0),
                            ),
                        )
                        tla.copy(
                            tla.make_tensor(gm_dv_acc.ptr + t_off, t_layout),
                            tla.tile_view(
                                zero_tile,
                                tla.make_shape(tile_size, tile_size),
                                tla.make_coord(0, 0),
                            ),
                        )
            if zero_initialized != 0:
                mutex_zero_tile.unlock(pipe=tla.pipes.MTE3)
                mutex_zero_tile.lock(pipe=tla.pipes.VECTOR)
                mutex_zero_tile.unlock(pipe=tla.pipes.VECTOR)


@tla.jit
def _reduce_gradient_tiles(
    gm_dq_acc,
    gm_dk_acc,
    gm_dv_acc,
    gm_dq,
    gm_dk,
    gm_dv,
    tiling_data,
    ub_acc_ptr,
    ub_stage_ptr,
    ub_io_ptr,
    reduce_input_ping,
    reduce_input_pong,
    reduce_output,
):
    post_aiv_id = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    post_aiv_count = tla.arch.block_num() * 2
    dq_post_tile_count = tiling_data.batch * tiling_data.num_q_heads * ((tiling_data.actual_q + 63) // 64)
    for dq_post_tile_idx in tla.range(post_aiv_id, dq_post_tile_count, post_aiv_count):
        _reduce_gradient_shards(
            gm_dq_acc.ptr,
            gm_dq.ptr,
            dq_post_tile_idx,
            tiling_data.actual_q,
            tiling_data.num_q_heads,
            tiling_data.dq_batch_stride,
            tiling_data.dq_head_stride,
            tiling_data.dq_tok_stride,
            tiling_data.scale,
            True,
            tiling_data.kv_partition,
            tiling_data.batch.to(tla.Int64)
            * tla.as_numeric(tiling_data.num_q_heads).to(tla.Int64)
            * tla.as_numeric(tiling_data.actual_q).to(tla.Int64)
            * tla.as_numeric(128).to(tla.Int64),
            ub_acc_ptr,
            ub_stage_ptr,
            ub_io_ptr,
            64,
            reduce_input_ping,
            reduce_input_pong,
            reduce_output,
        )
    if tiling_data.q_partition != 1:
        dk_grad_tile_count = tiling_data.batch * tiling_data.num_kv_heads * ((tiling_data.actual_k + 63) // 64)
        dk_grad_slice_stride = (
            tiling_data.batch.to(tla.Int64)
            * tla.as_numeric(tiling_data.num_kv_heads).to(tla.Int64)
            * tla.as_numeric(tiling_data.actual_k).to(tla.Int64)
            * tla.as_numeric(128).to(tla.Int64)
        )
        for dk_grad_tile_idx in tla.range(post_aiv_id, dk_grad_tile_count, post_aiv_count):
            _reduce_gradient_shards(
                gm_dk_acc.ptr,
                gm_dk.ptr,
                dk_grad_tile_idx,
                tiling_data.actual_k,
                tiling_data.num_kv_heads,
                tiling_data.dk_batch_stride,
                tiling_data.dk_head_stride,
                tiling_data.dk_tok_stride,
                tiling_data.scale,
                True,
                tiling_data.q_partition,
                dk_grad_slice_stride,
                ub_acc_ptr,
                ub_stage_ptr,
                ub_io_ptr,
                64,
                reduce_input_ping,
                reduce_input_pong,
                reduce_output,
            )
            _reduce_gradient_shards(
                gm_dv_acc.ptr,
                gm_dv.ptr,
                dk_grad_tile_idx,
                tiling_data.actual_k,
                tiling_data.num_kv_heads,
                tiling_data.dv_batch_stride,
                tiling_data.dv_head_stride,
                tiling_data.dv_tok_stride,
                tiling_data.scale,
                False,
                tiling_data.q_partition,
                dk_grad_slice_stride,
                ub_acc_ptr,
                ub_stage_ptr,
                ub_io_ptr,
                64,
                reduce_input_ping,
                reduce_input_pong,
                reduce_output,
            )
    # Finish the last GM write before the Vector side exits.
    reduce_output.lock(pipe=tla.pipes.VECTOR)
    reduce_output.unlock(pipe=tla.pipes.VECTOR)


@tla.kernel(core_ratio=tla.arch.C1V2)
def flash_attention_score_grad_batch_invariant_kernel(
    gm_q: tla.Tensor,
    gm_k: tla.Tensor,
    gm_v: tla.Tensor,
    gm_dy: tla.Tensor,
    gm_out: tla.Tensor,
    gm_max: tla.Tensor,
    gm_sum: tla.Tensor,
    gm_delta: tla.Tensor,
    gm_dq_acc: tla.Tensor,
    gm_dk_acc: tla.Tensor,
    gm_dv_acc: tla.Tensor,
    gm_dq: tla.Tensor,
    gm_dk: tla.Tensor,
    gm_dv: tla.Tensor,
    tiling_data: FlashAttentionGradTilingData,
):
    tile_size = 128
    head_dim = 128
    vector_rows = 64
    l1_slots = 3
    score_slots = 2
    pipeline_delay = 1
    accumulator_dtype = tla.Float32
    io_dtype = gm_q.ptr.dtype
    q_tile_count = (tiling_data.actual_q + tile_size - 1) // tile_size
    kv_tile_count = (tiling_data.actual_k + tile_size - 1) // tile_size
    l1_q_storage = tla.allocate(l1_slots * tile_size * head_dim, io_dtype, tla.AddressSpace.l1, 512)
    l1_dy_storage = tla.allocate(l1_slots * tile_size * head_dim, io_dtype, tla.AddressSpace.l1, 512)
    l1_k_storage = tla.allocate(2 * tile_size * head_dim, io_dtype, tla.AddressSpace.l1, 512)
    l1_v_storage = tla.allocate(2 * tile_size * head_dim, io_dtype, tla.AddressSpace.l1, 512)
    l1_p_storage = tla.allocate(l1_slots * tile_size * tile_size, io_dtype, tla.AddressSpace.l1, 512)
    l1_ds_storage = tla.allocate(l1_slots * tile_size * tile_size, io_dtype, tla.AddressSpace.l1, 512)
    l0a_ptr = tla.allocate(2 * tile_size * head_dim, io_dtype, tla.AddressSpace.l0a, 512)
    l0b_ptr = tla.allocate(2 * tile_size * head_dim, io_dtype, tla.AddressSpace.l0b, 512)
    l0c_mm123_ptr = tla.allocate(2 * tile_size * tile_size, accumulator_dtype, tla.AddressSpace.l0c, 1024)
    l0c_dk_ptr = tla.allocate(tile_size * head_dim, accumulator_dtype, tla.AddressSpace.l0c, 1024)
    l0c_dv_ptr = tla.allocate(tile_size * head_dim, accumulator_dtype, tla.AddressSpace.l0c, 1024)
    # UB reuse follows the PRE/MAIN/POST barriers. QK storage holds PRE delta
    # and zero tiles, then the POST accumulator. P storage holds PRE dY
    # and the POST output staging tile. dP storage stages POST inputs, and
    # dS storage holds the PRE attention output.
    ub_qk_ptr = tla.allocate(tile_size * tile_size, accumulator_dtype, tla.AddressSpace.ub, 512)
    ub_dp_storage = tla.allocate(
        score_slots * vector_rows * tile_size,
        accumulator_dtype,
        tla.AddressSpace.ub,
        512,
    )
    ub_p_ptr = tla.allocate(tile_size * tile_size, io_dtype, tla.AddressSpace.ub, 512)
    ub_ds_storage = tla.allocate(score_slots * vector_rows * tile_size, io_dtype, tla.AddressSpace.ub, 512)
    ub_ds_ptr = ub_ds_storage
    ub_softmax_max_ptr = tla.allocate(score_slots * vector_rows * 8, accumulator_dtype, tla.AddressSpace.ub, 512)
    ub_softmax_sum_ptr = tla.allocate(score_slots * vector_rows * 8, accumulator_dtype, tla.AddressSpace.ub, 512)
    ub_main_delta_ptr = tla.allocate(score_slots * vector_rows * 8, accumulator_dtype, tla.AddressSpace.ub, 512)
    mutex_l1_input_0 = tla.mutex("l1_input_0", id=0)
    mutex_l1_input_1 = tla.mutex("l1_input_1", id=9)
    mutex_l1_input_2 = tla.mutex("l1_input_2", id=10)
    mutex_l0_operands_0 = tla.mutex("l0_operands_0", id=1)
    mutex_l0_operands_1 = tla.mutex("l0_operands_1", id=8)
    mutex_l0c_mm123_ping = tla.mutex("l0c_mm123_ping", id=2)
    mutex_l0c_mm123_pong = tla.mutex("l0c_mm123_pong", id=3)
    mutex_l0c_dk = tla.mutex("l0c_dk", id=7)
    mutex_l0c_dv = tla.mutex("l0c_dv", id=4)
    mutex_ub_p_ds_slot_0 = tla.mutex("ub_p_ds_slot_0", id=5)
    mutex_ub_p_ds_slot_1 = tla.mutex("ub_p_ds_slot_1", id=11)
    # Each slot uses the same ID for both directions. Mode 2 signals
    # the receiving core's counter, so ready and release are independent.
    flag_score_slot_0 = tla.cross_flag("score_slot_0", mode=2)
    flag_score_slot_1 = tla.cross_flag("score_slot_1", mode=2)
    flag_p_ds_l1_slot_0 = tla.cross_flag("p_ds_l1_slot_0", mode=2)
    flag_p_ds_l1_slot_1 = tla.cross_flag("p_ds_l1_slot_1", mode=2)
    flag_p_ds_l1_slot_2 = tla.cross_flag("p_ds_l1_slot_2", mode=2)

    mutex_delta_pre = tla.mutex("delta_pre", id=6)
    mutex_zero_tile = tla.mutex("zero_tile", id=15)
    reduce_input_ping = tla.mutex("reduce_input_ping", id=12)
    reduce_input_pong = tla.mutex("reduce_input_pong", id=13)
    reduce_output = tla.mutex("reduce_output", id=14)
    mutex_l1_kv_0 = tla.mutex("l1_kv_0", id=16)
    mutex_l1_kv_1 = tla.mutex("l1_kv_1", id=17)
    mm12_buffers = _Mm12Buffers(
        gm_dy=gm_dy,
        gm_q=gm_q,
        l0a_ptr=l0a_ptr,
        l0b_ptr=l0b_ptr,
        l0c_mm123_ptr=l0c_mm123_ptr,
        l1_dy_storage=l1_dy_storage,
        l1_k_storage=l1_k_storage,
        l1_q_storage=l1_q_storage,
        l1_v_storage=l1_v_storage,
        ub_dp_storage=ub_dp_storage,
        ub_qk_ptr=ub_qk_ptr,
    )
    mm12_sync = _Mm12Sync(
        flag_score_slot_0=flag_score_slot_0,
        flag_score_slot_1=flag_score_slot_1,
        mutex_l0_operands_0=mutex_l0_operands_0,
        mutex_l0_operands_1=mutex_l0_operands_1,
        mutex_l0c_mm123_ping=mutex_l0c_mm123_ping,
        mutex_l0c_mm123_pong=mutex_l0c_mm123_pong,
        mutex_l1_input_0=mutex_l1_input_0,
        mutex_l1_input_1=mutex_l1_input_1,
        mutex_l1_input_2=mutex_l1_input_2,
    )
    vector_buffers = _PAndDsBuffers(
        gm_delta=gm_delta,
        gm_max=gm_max,
        gm_sum=gm_sum,
        l1_ds_storage=l1_ds_storage,
        l1_p_storage=l1_p_storage,
        ub_dp_storage=ub_dp_storage,
        ub_ds_storage=ub_ds_storage,
        ub_main_delta_ptr=ub_main_delta_ptr,
        ub_p_ptr=ub_p_ptr,
        ub_qk_ptr=ub_qk_ptr,
        ub_softmax_max_ptr=ub_softmax_max_ptr,
        ub_softmax_sum_ptr=ub_softmax_sum_ptr,
    )
    vector_sync = _PAndDsSync(
        flag_p_ds_l1_slot_0=flag_p_ds_l1_slot_0,
        flag_p_ds_l1_slot_1=flag_p_ds_l1_slot_1,
        flag_p_ds_l1_slot_2=flag_p_ds_l1_slot_2,
        flag_score_slot_0=flag_score_slot_0,
        flag_score_slot_1=flag_score_slot_1,
        mutex_ub_p_ds_slot_0=mutex_ub_p_ds_slot_0,
        mutex_ub_p_ds_slot_1=mutex_ub_p_ds_slot_1,
    )
    mm345_buffers = _Mm345Buffers(
        gm_dq_acc=gm_dq_acc,
        gm_dk_acc=gm_dk_acc,
        gm_dv_acc=gm_dv_acc,
        gm_dk=gm_dk,
        gm_dv=gm_dv,
        l0a_ptr=l0a_ptr,
        l0b_ptr=l0b_ptr,
        l0c_mm123_ptr=l0c_mm123_ptr,
        l0c_dk_ptr=l0c_dk_ptr,
        l0c_dv_ptr=l0c_dv_ptr,
        l1_ds_storage=l1_ds_storage,
        l1_dy_storage=l1_dy_storage,
        l1_k_storage=l1_k_storage,
        l1_p_storage=l1_p_storage,
        l1_q_storage=l1_q_storage,
    )
    mm345_sync = _Mm345Sync(
        flag_p_ds_l1_slot_0=flag_p_ds_l1_slot_0,
        flag_p_ds_l1_slot_1=flag_p_ds_l1_slot_1,
        flag_p_ds_l1_slot_2=flag_p_ds_l1_slot_2,
        mutex_l1_kv_0=mutex_l1_kv_0,
        mutex_l1_kv_1=mutex_l1_kv_1,
        mutex_l1_input_0=mutex_l1_input_0,
        mutex_l1_input_1=mutex_l1_input_1,
        mutex_l1_input_2=mutex_l1_input_2,
        mutex_l0_operands_0=mutex_l0_operands_0,
        mutex_l0_operands_1=mutex_l0_operands_1,
        mutex_l0c_mm123_ping=mutex_l0c_mm123_ping,
        mutex_l0c_mm123_pong=mutex_l0c_mm123_pong,
        mutex_l0c_dk=mutex_l0c_dk,
        mutex_l0c_dv=mutex_l0c_dv,
    )
    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        _compute_delta_tiles(
            gm_dy,
            gm_out,
            gm_delta,
            tiling_data,
            head_dim,
            io_dtype,
            accumulator_dtype,
            ub_qk_ptr,
            ub_ds_ptr,
            ub_p_ptr,
            mutex_delta_pre,
        )
        # Delta writeback must finish before clearing the same UB storage.
        mutex_delta_pre.lock(pipe=tla.pipes.VECTOR)
        mutex_delta_pre.unlock(pipe=tla.pipes.VECTOR)
        _zero_empty_gradient_partials(
            gm_dq_acc,
            gm_dk_acc,
            gm_dv_acc,
            tiling_data,
            tile_size,
            ub_qk_ptr,
            mutex_zero_tile,
        )
        # Complete PRE writes before any core consumes delta or gradient partials.
        tla.sync_all()
    with tla.cube():
        tla.sync_all()
    causal_offset = tiling_data.actual_k - tiling_data.actual_q
    q_tiles_per_kv_head = tiling_data.group * q_tile_count
    kv_partition_count = tiling_data.kv_partition
    q_partition_count = tiling_data.q_partition
    owner_count = tiling_data.batch * tiling_data.num_kv_heads * kv_partition_count * q_partition_count
    dq_shard_stride = (
        tiling_data.batch.to(tla.Int64)
        * tla.as_numeric(tiling_data.num_q_heads).to(tla.Int64)
        * tla.as_numeric(tiling_data.actual_q).to(tla.Int64)
        * tla.as_numeric(head_dim).to(tla.Int64)
    )
    dk_partial_stride = (
        tiling_data.batch.to(tla.Int64)
        * tla.as_numeric(tiling_data.num_kv_heads).to(tla.Int64)
        * tla.as_numeric(tiling_data.actual_k).to(tla.Int64)
        * tla.Int64(head_dim)
    )
    core_idx = tla.arch.block_idx()
    core_count = tla.arch.block_num()
    task_count = owner_count
    owners_per_task = 1
    owner_per_hg = kv_partition_count * q_partition_count
    pair_per_hg = owner_per_hg // 2

    if tla.const_expr(tiling_data.mirror_owners):
        owners_per_task = 2
        task_count = owner_count // 2
    stream_step = tla.as_numeric(0)
    kv_parity = tla.as_numeric(0)

    for task_idx in tla.range(core_idx, task_count, core_count):
        for side in range(owners_per_task):
            owner_idx = task_idx
            if tla.const_expr(tiling_data.mirror_owners):
                pair_hg = task_idx // pair_per_hg
                pair_pos = task_idx % pair_per_hg
                owner_idx = pair_hg * owner_per_hg + pair_pos
                if side > 0:
                    owner_idx = pair_hg * owner_per_hg + owner_per_hg - 1 - pair_pos
            owner_q_shard = owner_idx % q_partition_count
            owner_rest = owner_idx // q_partition_count
            owner_kv_shard = owner_rest % kv_partition_count
            owner_head_group = owner_rest // kv_partition_count
            batch_idx = owner_head_group // tiling_data.num_kv_heads
            kv_head_idx = owner_head_group % tiling_data.num_kv_heads
            shard_start = owner_kv_shard * kv_tile_count // kv_partition_count
            shard_end = (owner_kv_shard + 1) * kv_tile_count // kv_partition_count
            owner_kv_count = shard_end - shard_start
            shard_token_start = shard_start * tile_size
            batch_offset = batch_idx.to(tla.Int64)
            kv_head_offset = kv_head_idx.to(tla.Int64)
            k_head_base = batch_offset * tla.as_numeric(tiling_data.k_batch_stride).to(
                tla.Int64
            ) + kv_head_offset * tla.as_numeric(tiling_data.k_head_stride).to(tla.Int64)
            v_head_base = batch_offset * tla.as_numeric(tiling_data.v_batch_stride).to(
                tla.Int64
            ) + kv_head_offset * tla.as_numeric(tiling_data.v_head_stride).to(tla.Int64)
            q_batch_base = batch_offset * tla.as_numeric(tiling_data.q_batch_stride).to(tla.Int64)
            dy_batch_base = batch_offset * tla.as_numeric(tiling_data.dy_batch_stride).to(tla.Int64)
            stats_batch_head = batch_offset * tla.as_numeric(tiling_data.num_q_heads).to(tla.Int64)
            first_q_head = kv_head_idx * tiling_data.group
            dq_shard_offset = owner_kv_shard.to(tla.Int64) * tla.as_numeric(dq_shard_stride).to(tla.Int64)
            dk_head_base = tla.Int64(0)
            dv_head_base = tla.Int64(0)
            dkv_acc_base = tla.Int64(0)
            if tla.const_expr(tiling_data.direct_kv):
                dk_head_base = batch_offset * tla.as_numeric(tiling_data.dk_batch_stride).to(
                    tla.Int64
                ) + kv_head_offset * tla.as_numeric(tiling_data.dk_head_stride).to(tla.Int64)
                dv_head_base = batch_offset * tla.as_numeric(tiling_data.dv_batch_stride).to(
                    tla.Int64
                ) + kv_head_offset * tla.as_numeric(tiling_data.dv_head_stride).to(tla.Int64)
            else:
                dkv_acc_base = owner_q_shard.to(tla.Int64) * dk_partial_stride + (
                    owner_head_group.to(tla.Int64)
                    * tla.as_numeric(tiling_data.actual_k).to(tla.Int64)
                    * tla.Int64(head_dim)
                )
            owner_q_start = owner_q_shard * q_tiles_per_kv_head // q_partition_count
            owner_q_end = (owner_q_shard + 1) * q_tiles_per_kv_head // q_partition_count

            pending_valid = tla.as_numeric(0)
            pending_kv_l1_slot = tla.as_numeric(0)
            pending_kv_token_start = tla.as_numeric(0)
            pending_kv_token_count = tla.as_numeric(0)
            pending_q_token_count = tla.as_numeric(0)
            pending_dq_acc_offset = tla.Int64(0)
            pending_first_q_step = tla.as_numeric(-1)
            pending_is_last_q_tile = tla.as_numeric(0)
            prefetched_kv = tla.as_numeric(-1)
            head_begin = owner_q_start // q_tile_count
            head_end = (owner_q_end - 1) // q_tile_count
            for kv_local in tla.range(owner_kv_count):
                kv_tile_idx = shard_start + kv_local
                kv_token_start = kv_tile_idx * tile_size
                kv_token_count = min(tile_size, tiling_data.actual_k - kv_token_start)
                kv_l1_slot = (kv_parity + kv_local) % 2
                qlo_tile = 0
                if tla.const_expr(tiling_data.prune_causal):
                    qlo_tile = _first_visible_q_tile(kv_tile_idx, causal_offset, q_tile_count, tile_size)
                first_valid_q = max(owner_q_start, head_begin * q_tile_count + qlo_tile)
                if first_valid_q >= min(owner_q_end, (head_begin + 1) * q_tile_count):
                    first_valid_q = (head_begin + 1) * q_tile_count + qlo_tile
                last_valid_q = owner_q_end - 1
                if last_valid_q % q_tile_count < qlo_tile:
                    last_valid_q = head_end * q_tile_count - 1
                kv_has_work = first_valid_q <= last_valid_q and qlo_tile < q_tile_count
                if kv_has_work:
                    with tla.cube():
                        if prefetched_kv != kv_tile_idx:
                            _prefetch_kv_tile(
                                gm_k,
                                gm_v,
                                k_head_base,
                                v_head_base,
                                kv_token_start,
                                kv_token_count,
                                kv_l1_slot,
                                l1_k_storage,
                                l1_v_storage,
                                mutex_l1_kv_0,
                                mutex_l1_kv_1,
                                tiling_data,
                            )
                        if kv_l1_slot == 0:
                            mutex_l1_kv_0.lock(pipe=tla.pipes.MTE1)
                        else:
                            mutex_l1_kv_1.lock(pipe=tla.pipes.MTE1)
                    for h in tla.range(head_begin, head_end + 1):
                        q_head_tile_start = h * q_tile_count
                        seg_start = max(owner_q_start, q_head_tile_start + qlo_tile)
                        seg_end = min(owner_q_end, q_head_tile_start + q_tile_count)
                        q_head_offset = (first_q_head + h).to(tla.Int64)
                        q_head_base = q_batch_base + q_head_offset * tla.as_numeric(tiling_data.q_head_stride).to(
                            tla.Int64
                        )
                        dy_head_base = dy_batch_base + q_head_offset * tla.as_numeric(tiling_data.dy_head_stride).to(
                            tla.Int64
                        )
                        stats_head_row = (stats_batch_head + q_head_offset) * tla.as_numeric(tiling_data.actual_q).to(
                            tla.Int64
                        )
                        for flat_q_tile_idx in tla.range(seg_start, seg_end):
                            q_token_start = (flat_q_tile_idx - q_head_tile_start) * tile_size
                            q_token_count = min(tile_size, tiling_data.actual_q - q_token_start)
                            q_token_offset = q_token_start.to(tla.Int64)
                            q_offset = q_head_base + q_token_offset * tla.as_numeric(tiling_data.q_tok_stride).to(
                                tla.Int64
                            )
                            dy_offset = dy_head_base + q_token_offset * tla.as_numeric(tiling_data.dy_tok_stride).to(
                                tla.Int64
                            )
                            stats_tile_row = stats_head_row + q_token_offset
                            dq_acc_offset = dq_shard_offset + stats_tile_row * tla.Int64(head_dim)
                            score_tile = _ScoreTile(
                                kv_l1_slot=kv_l1_slot,
                                kv_token_start=kv_token_start,
                                kv_token_count=kv_token_count,
                                q_token_start=q_token_start,
                                q_token_count=q_token_count,
                                q_offset=q_offset,
                                dy_offset=dy_offset,
                                stats_tile_row=stats_tile_row,
                                stream_step=stream_step,
                            )
                            with tla.cube():
                                mm_12(
                                    score_tile,
                                    pipeline_delay,
                                    tiling_data,
                                    mm12_buffers,
                                    mm12_sync,
                                )
                            with tla.vector():
                                _produce_p_and_ds_tile(
                                    score_tile,
                                    io_dtype,
                                    tiling_data,
                                    vector_buffers,
                                    vector_sync,
                                )
                            with tla.cube():
                                if pending_valid != 0:
                                    pending_tile = _PendingGradientTile(
                                        kv_l1_slot=pending_kv_l1_slot,
                                        kv_token_start=pending_kv_token_start,
                                        kv_token_count=pending_kv_token_count,
                                        q_token_count=pending_q_token_count,
                                        dq_acc_offset=pending_dq_acc_offset,
                                        first_q_step=pending_first_q_step,
                                        is_last_q_tile=pending_is_last_q_tile,
                                    )
                                    mm345(
                                        pending_tile,
                                        stream_step,
                                        shard_token_start,
                                        dk_head_base,
                                        dv_head_base,
                                        dkv_acc_base,
                                        pipeline_delay,
                                        tiling_data,
                                        mm345_buffers,
                                        mm345_sync,
                                    )
                            if flat_q_tile_idx == first_valid_q:
                                next_qlo = 0
                                if tla.const_expr(tiling_data.prune_causal):
                                    next_qlo = _first_visible_q_tile(
                                        kv_tile_idx + 1,
                                        causal_offset,
                                        q_tile_count,
                                        tile_size,
                                    )
                                maximum_q = q_tile_count - 1
                                if head_begin == head_end:
                                    maximum_q = (owner_q_end - 1) % q_tile_count
                                if kv_local + 1 < owner_kv_count and next_qlo <= maximum_q:
                                    with tla.cube():
                                        next_kv_start = kv_token_start + tile_size
                                        next_kv_count = min(
                                            tile_size,
                                            tiling_data.actual_k - next_kv_start,
                                        )
                                        _prefetch_kv_tile(
                                            gm_k,
                                            gm_v,
                                            k_head_base,
                                            v_head_base,
                                            next_kv_start,
                                            next_kv_count,
                                            (kv_l1_slot + 1) % 2,
                                            l1_k_storage,
                                            l1_v_storage,
                                            mutex_l1_kv_0,
                                            mutex_l1_kv_1,
                                            tiling_data,
                                        )
                                    prefetched_kv = kv_tile_idx + 1
                            pending_valid = 1
                            pending_kv_l1_slot = kv_l1_slot
                            # Carry this tile's addresses through the lagged Cube stage.
                            pending_kv_token_start = kv_token_start
                            pending_kv_token_count = kv_token_count
                            pending_q_token_count = q_token_count
                            pending_dq_acc_offset = dq_acc_offset
                            pending_first_q_step = -1
                            if flat_q_tile_idx == first_valid_q:
                                pending_first_q_step = stream_step
                            pending_is_last_q_tile = 0
                            if flat_q_tile_idx == last_valid_q:
                                pending_is_last_q_tile = 1
                            stream_step = stream_step + 1
            with tla.cube():
                if pending_valid != 0:
                    final_tile = _PendingGradientTile(
                        kv_l1_slot=pending_kv_l1_slot,
                        kv_token_start=pending_kv_token_start,
                        kv_token_count=pending_kv_token_count,
                        q_token_count=pending_q_token_count,
                        dq_acc_offset=pending_dq_acc_offset,
                        first_q_step=pending_first_q_step,
                        is_last_q_tile=pending_is_last_q_tile,
                    )
                    mm345(
                        final_tile,
                        stream_step,
                        shard_token_start,
                        dk_head_base,
                        dv_head_base,
                        dkv_acc_base,
                        pipeline_delay,
                        tiling_data,
                        mm345_buffers,
                        mm345_sync,
                    )
            kv_parity = (kv_parity + owner_kv_count) % 2

    with tla.cube():
        if stream_step > 0:
            tla.cross_core_wait_flag(flag_score_slot_0, tla.pipes.FIX)
        if stream_step > 1:
            tla.cross_core_wait_flag(flag_score_slot_1, tla.pipes.FIX)
    with tla.vector():
        if stream_step > 0:
            tla.cross_core_wait_flag(flag_p_ds_l1_slot_0, tla.pipes.MTE3)
        if stream_step > 1:
            tla.cross_core_wait_flag(flag_p_ds_l1_slot_1, tla.pipes.MTE3)
        if stream_step > 2:
            tla.cross_core_wait_flag(flag_p_ds_l1_slot_2, tla.pipes.MTE3)
    with tla.cube():
        tla.sync_all()
    with tla.vector():
        tla.sync_all()
        ub_acc_ptr = ub_qk_ptr
        ub_stage_ptr = ub_dp_storage
        ub_io_ptr = ub_p_ptr
        _reduce_gradient_tiles(
            gm_dq_acc,
            gm_dk_acc,
            gm_dv_acc,
            gm_dq,
            gm_dk,
            gm_dv,
            tiling_data,
            ub_acc_ptr,
            ub_stage_ptr,
            ub_io_ptr,
            reduce_input_ping,
            reduce_input_pong,
            reduce_output,
        )
