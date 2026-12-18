"""单 token recurrent gated delta rule decode（A2 NPU Triton）。

kernel 主体是 week4 优化后的 A2 采纳版本（源快照 SHA256
``5b57767c41274b051a7bded853d06596d3c9abca83de3ce837a93934276f8882``）。host
侧按 mojo 约定收口：custom op 包装、buffer 分配内聚、去掉 device synchronize、
仅在 head 维度非 2 幂时把 padded state 拷回紧凑布局。

跨平台注意：A2 用 ``sigmoid(FP32) -> b.dtype -> FP32`` 走硬件舍入来物化 ``beta``，
A5 provider 用等价的 RNE 位运算手写舍入，两者可能差 1 ULP。因此 A2 与 A5 的
``output`` 只保证在容差内一致，**不可逐位比对**。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _recurrent_gated_delta_rule_decode_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    b_ptr,
    a_ptr,
    A_log_ptr,
    dt_bias_ptr,
    initial_state_ptr,
    beta_ptr,
    output_ptr,
    final_state_ptr,
    num_k_heads: tl.constexpr,
    num_v_heads: tl.constexpr,
    head_k_dim: tl.constexpr,
    head_v_dim: tl.constexpr,
    gqa_ratio: tl.constexpr,
    Q_NORM_SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    MERGE_HEADS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int32)
    if MERGE_HEADS == 5:
        # 64x64 GQA4：同组 4 个 value_head 共享 q/k，K 维分两段各 32 行。
        # tile 固定 [4, 32, 64]（32768B，与 r03 的 [2,64,64] 同面积），V 宽保持 64。
        CHUNK_K: tl.constexpr = 32
        num_quads = num_v_heads // 4
        batch = pid // num_quads
        quad = pid - batch * num_quads
        base_value_head = quad * 4

        offs_h = tl.arange(0, 4).to(tl.int32)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int32)
        offs_v = tl.arange(0, BLOCK_V).to(tl.int32)
        value_head = base_value_head + offs_h
        key_head = base_value_head // gqa_ratio
        mask_k = offs_k < head_k_dim
        mask_v = offs_v < head_v_dim

        qk_offsets = (batch * num_k_heads + key_head) * head_k_dim + offs_k
        q = tl.load(query_ptr + qk_offsets, mask=mask_k, other=0.0).to(tl.float32)
        k = tl.load(key_ptr + qk_offsets, mask=mask_k, other=0.0).to(tl.float32)
        q = tl.where(mask_k, q, 0.0)
        k = tl.where(mask_k, k, 0.0)
        q_scale = tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) / Q_NORM_SCALE
        k_scale = tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)

        gate_offset = batch * num_v_heads + value_head
        b_value = tl.load(b_ptr + gate_offset).to(tl.float32)
        beta = tl.sigmoid(b_value).to(b_ptr.dtype.element_ty)
        tl.store(beta_ptr + gate_offset, beta)
        # 寄存器内完成低精度 -> FP32 提升，与 GM 往返逐位等价，避免 store->load 串行等待。
        beta = beta.to(tl.float32)
        a_value = tl.load(a_ptr + gate_offset).to(tl.float32)
        a_log = tl.load(A_log_ptr + value_head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + value_head).to(tl.float32)
        softplus_input = a_value + dt_bias
        softplus_value = tl.where(
            softplus_input > 20.0,
            softplus_input,
            tl.log(1.0 + tl.exp(softplus_input)),
        )
        g = -tl.exp(a_log) * softplus_value
        decay = tl.exp(g)

        value_offsets = (
            (batch * num_v_heads + value_head)[:, None] * head_v_dim
            + offs_v[None, :]
        )
        value = tl.load(
            value_ptr + value_offsets, mask=mask_v[None, :], other=0.0
        ).to(tl.float32)
        value = tl.where(mask_v[None, :], value, 0.0)

        state_base = (
            (batch * num_v_heads + base_value_head) * head_k_dim * head_v_dim
        )
        final_base = (
            (batch * num_v_heads + base_value_head) * BLOCK_K * BLOCK_V
        )

        kv_mem = tl.zeros((4, BLOCK_V), dtype=tl.float32)
        for chunk in tl.static_range(0, BLOCK_K // CHUNK_K):
            offs_kc = chunk * CHUNK_K + tl.arange(0, CHUNK_K).to(tl.int32)
            mask_kc = offs_kc < head_k_dim
            k_offsets = (
                (batch * num_k_heads + key_head) * head_k_dim + offs_kc
            )
            k_chunk = tl.load(
                key_ptr + k_offsets, mask=mask_kc, other=0.0
            ).to(tl.float32)
            k_chunk = tl.where(mask_kc, k_chunk, 0.0) * k_scale
            state_offsets = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_kc[None, :, None] * head_v_dim
                + offs_v[None, None, :]
            )
            state_mask = mask_kc[None, :, None] & mask_v[None, None, :]
            state = tl.load(
                initial_state_ptr + state_base + state_offsets,
                mask=state_mask,
                other=0.0,
            ).to(tl.float32)
            decayed_state = state * decay[:, None, None]
            kv_mem += tl.sum(decayed_state * k_chunk[None, :, None], axis=1)

        delta = (value - kv_mem) * beta[:, None]

        output = tl.zeros((4, BLOCK_V), dtype=tl.float32)
        for chunk in tl.static_range(0, BLOCK_K // CHUNK_K):
            offs_kc = chunk * CHUNK_K + tl.arange(0, CHUNK_K).to(tl.int32)
            mask_kc = offs_kc < head_k_dim
            k_offsets = (
                (batch * num_k_heads + key_head) * head_k_dim + offs_kc
            )
            k_chunk = tl.load(
                key_ptr + k_offsets, mask=mask_kc, other=0.0
            ).to(tl.float32)
            k_chunk = tl.where(mask_kc, k_chunk, 0.0) * k_scale
            q_chunk = tl.load(
                query_ptr + k_offsets, mask=mask_kc, other=0.0
            ).to(tl.float32)
            q_chunk = tl.where(mask_kc, q_chunk, 0.0) * q_scale
            state_offsets = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_kc[None, :, None] * head_v_dim
                + offs_v[None, None, :]
            )
            state_mask = mask_kc[None, :, None] & mask_v[None, None, :]
            state = tl.load(
                initial_state_ptr + state_base + state_offsets,
                mask=state_mask,
                other=0.0,
            ).to(tl.float32)
            decayed_state = state * decay[:, None, None]
            new_state = (
                decayed_state + k_chunk[None, :, None] * delta[:, None, :]
            )
            output += tl.sum(new_state * q_chunk[None, :, None], axis=1)
            final_offsets = (
                offs_h[:, None, None] * BLOCK_K * BLOCK_V
                + offs_kc[None, :, None] * BLOCK_V
                + offs_v[None, None, :]
            )
            tl.store(
                final_state_ptr + final_base + final_offsets, new_state
            )

        tl.store(
            output_ptr + value_offsets,
            output.to(value_ptr.dtype.element_ty),
            mask=mask_v[None, :],
        )
        return

    if MERGE_HEADS == 3:
        # 非 64x64 形态：每个 program 处理相邻 2 个 value_head，V 维按
        # 8192/(2*BLOCK_K) 宽 chunk 串行，gate/QK 归一化只付一次固定开销。
        # 每个输出列仍沿完整 K 轴一次归约，不引入跨 chunk 求和。
        CHUNK_V: tl.constexpr = BLOCK_V if head_v_dim == BLOCK_V else 64
        num_pairs = num_v_heads // 2
        batch = pid // num_pairs
        pair = pid - batch * num_pairs
        base_value_head = pair * 2

        offs_h = tl.arange(0, 2).to(tl.int32)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int32)
        value_head = base_value_head + offs_h
        key_head = value_head // gqa_ratio
        mask_k = offs_k < head_k_dim

        qk_offsets = (
            (batch * num_k_heads + key_head)[:, None] * head_k_dim
            + offs_k[None, :]
        )
        q = tl.load(
            query_ptr + qk_offsets, mask=mask_k[None, :], other=0.0
        ).to(tl.float32)
        k = tl.load(
            key_ptr + qk_offsets, mask=mask_k[None, :], other=0.0
        ).to(tl.float32)
        q = tl.where(mask_k[None, :], q, 0.0)
        k = tl.where(mask_k[None, :], k, 0.0)
        q = q * tl.rsqrt(tl.sum(q * q, axis=1) + 1e-6)[:, None]
        k = k * tl.rsqrt(tl.sum(k * k, axis=1) + 1e-6)[:, None]
        q = q / Q_NORM_SCALE

        gate_offset = batch * num_v_heads + value_head
        b_value = tl.load(b_ptr + gate_offset).to(tl.float32)
        beta = tl.sigmoid(b_value).to(b_ptr.dtype.element_ty)
        tl.store(beta_ptr + gate_offset, beta)
        # 寄存器内完成低精度 -> FP32 提升，与 GM 往返逐位等价，避免 store->load 串行等待。
        beta = beta.to(tl.float32)
        a_value = tl.load(a_ptr + gate_offset).to(tl.float32)
        a_log = tl.load(A_log_ptr + value_head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + value_head).to(tl.float32)

        # r30：exact-V 形态只有一个 V chunk，把 state/value 的 GM 搬运提前到
        # gate 计算之前发出，与 softplus/exp 重叠；96 维仍走原 2-chunk 路径。
        single_v: tl.constexpr = head_v_dim == BLOCK_V
        state_base = (
            (batch * num_v_heads + base_value_head) * head_k_dim * head_v_dim
        )
        if single_v:
            offs_v0 = tl.arange(0, CHUNK_V).to(tl.int32)
            mask_v0 = offs_v0 < head_v_dim
            value_offsets0 = (
                (batch * num_v_heads + value_head)[:, None] * head_v_dim
                + offs_v0[None, :]
            )
            value_raw0 = tl.load(
                value_ptr + value_offsets0, mask=mask_v0[None, :], other=0.0
            )
            state_offsets0 = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_k[None, :, None] * head_v_dim
                + offs_v0[None, None, :]
            )
            state_mask0 = mask_k[None, :, None] & mask_v0[None, None, :]
            state_raw0 = tl.load(
                initial_state_ptr + state_base + state_offsets0,
                mask=state_mask0,
                other=0.0,
            )

        softplus_input = a_value + dt_bias
        softplus_value = tl.where(
            softplus_input > 20.0,
            softplus_input,
            tl.log(1.0 + tl.exp(softplus_input)),
        )
        g = -tl.exp(a_log) * softplus_value
        decay = tl.exp(g)

        final_base = (
            (batch * num_v_heads + base_value_head) * BLOCK_K * BLOCK_V
        )
        for chunk in tl.static_range(0, BLOCK_V // CHUNK_V):
            offs_v = chunk * CHUNK_V + tl.arange(0, CHUNK_V).to(tl.int32)
            mask_v = offs_v < head_v_dim
            value_offsets = (
                (batch * num_v_heads + value_head)[:, None] * head_v_dim
                + offs_v[None, :]
            )
            if single_v:
                value = value_raw0.to(tl.float32)
                value = tl.where(mask_v[None, :], value, 0.0)
            else:
                value = tl.load(
                    value_ptr + value_offsets, mask=mask_v[None, :], other=0.0
                ).to(tl.float32)
                value = tl.where(mask_v[None, :], value, 0.0)

            state_offsets = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_k[None, :, None] * head_v_dim
                + offs_v[None, None, :]
            )
            state_mask = mask_k[None, :, None] & mask_v[None, None, :]
            if single_v:
                state = state_raw0
            else:
                state = tl.load(
                    initial_state_ptr + state_base + state_offsets,
                    mask=state_mask,
                    other=0.0,
                ).to(tl.float32)

            decayed_state = state * decay[:, None, None]
            kv_mem = tl.sum(decayed_state * k[:, :, None], axis=1)
            delta = (value - kv_mem) * beta[:, None]
            new_state = decayed_state + k[:, :, None] * delta[:, None, :]
            output = tl.sum(new_state * q[:, :, None], axis=1)

            tl.store(
                output_ptr + value_offsets,
                output.to(value_ptr.dtype.element_ty),
                mask=mask_v[None, :],
            )
            final_offsets = (
                offs_h[:, None, None] * BLOCK_K * BLOCK_V
                + offs_k[None, :, None] * BLOCK_V
                + offs_v[None, None, :]
            )
            tl.store(
                final_state_ptr + final_base + final_offsets, new_state
            )
        return

    if MERGE_HEADS == 4:
        # r24 候选：K 维不分段，单 tile [2,128,64] 一次驻留，消除第二遍 state 读。
        CHUNK_K: tl.constexpr = 128
        num_pairs = num_v_heads // 2
        batch = pid // num_pairs
        pair = pid - batch * num_pairs
        base_value_head = pair * 2

        offs_h = tl.arange(0, 2).to(tl.int32)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int32)
        offs_v = tl.arange(0, BLOCK_V).to(tl.int32)
        value_head = base_value_head + offs_h
        key_head = value_head // gqa_ratio
        mask_k = offs_k < head_k_dim
        mask_v = offs_v < head_v_dim

        qk_offsets = (
            (batch * num_k_heads + key_head)[:, None] * head_k_dim
            + offs_k[None, :]
        )
        q_full = tl.load(
            query_ptr + qk_offsets, mask=mask_k[None, :], other=0.0
        ).to(tl.float32)
        k_full = tl.load(
            key_ptr + qk_offsets, mask=mask_k[None, :], other=0.0
        ).to(tl.float32)
        q_full = tl.where(mask_k[None, :], q_full, 0.0)
        k_full = tl.where(mask_k[None, :], k_full, 0.0)
        q_scale = (
            tl.rsqrt(tl.sum(q_full * q_full, axis=1) + 1e-6) / Q_NORM_SCALE
        )
        k_scale = tl.rsqrt(tl.sum(k_full * k_full, axis=1) + 1e-6)

        gate_offset = batch * num_v_heads + value_head
        b_value = tl.load(b_ptr + gate_offset).to(tl.float32)
        beta = tl.sigmoid(b_value).to(b_ptr.dtype.element_ty)
        tl.store(beta_ptr + gate_offset, beta)
        # 寄存器内完成低精度 -> FP32 提升，与 GM 往返逐位等价，避免 store->load 串行等待。
        beta = beta.to(tl.float32)
        a_value = tl.load(a_ptr + gate_offset).to(tl.float32)
        a_log = tl.load(A_log_ptr + value_head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + value_head).to(tl.float32)
        softplus_input = a_value + dt_bias
        softplus_value = tl.where(
            softplus_input > 20.0,
            softplus_input,
            tl.log(1.0 + tl.exp(softplus_input)),
        )
        g = -tl.exp(a_log) * softplus_value
        decay = tl.exp(g)

        value_offsets = (
            (batch * num_v_heads + value_head)[:, None] * head_v_dim
            + offs_v[None, :]
        )
        value = tl.load(
            value_ptr + value_offsets, mask=mask_v[None, :], other=0.0
        ).to(tl.float32)
        value = tl.where(mask_v[None, :], value, 0.0)

        state_base = (
            (batch * num_v_heads + base_value_head) * head_k_dim * head_v_dim
        )
        final_base = (
            (batch * num_v_heads + base_value_head) * BLOCK_K * BLOCK_V
        )

        kv_mem = tl.zeros((2, BLOCK_V), dtype=tl.float32)
        for chunk in tl.static_range(0, BLOCK_K // CHUNK_K):
            offs_kc = chunk * CHUNK_K + tl.arange(0, CHUNK_K).to(tl.int32)
            mask_kc = offs_kc < head_k_dim
            k_offsets = (
                (batch * num_k_heads + key_head)[:, None] * head_k_dim
                + offs_kc[None, :]
            )
            k_chunk = tl.load(
                key_ptr + k_offsets, mask=mask_kc[None, :], other=0.0
            ).to(tl.float32)
            k_chunk = k_chunk * k_scale[:, None]
            state_offsets = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_kc[None, :, None] * head_v_dim
                + offs_v[None, None, :]
            )
            state_mask = mask_kc[None, :, None] & mask_v[None, None, :]
            state = tl.load(
                initial_state_ptr + state_base + state_offsets,
                mask=state_mask,
                other=0.0,
            ).to(tl.float32)
            decayed_state = state * decay[:, None, None]
            kv_mem += tl.sum(decayed_state * k_chunk[:, :, None], axis=1)

        delta = (value - kv_mem) * beta[:, None]

        output = tl.zeros((2, BLOCK_V), dtype=tl.float32)
        for chunk in tl.static_range(0, BLOCK_K // CHUNK_K):
            offs_kc = chunk * CHUNK_K + tl.arange(0, CHUNK_K).to(tl.int32)
            mask_kc = offs_kc < head_k_dim
            k_offsets = (
                (batch * num_k_heads + key_head)[:, None] * head_k_dim
                + offs_kc[None, :]
            )
            k_chunk = tl.load(
                key_ptr + k_offsets, mask=mask_kc[None, :], other=0.0
            ).to(tl.float32)
            k_chunk = k_chunk * k_scale[:, None]
            q_chunk = tl.load(
                query_ptr + k_offsets, mask=mask_kc[None, :], other=0.0
            ).to(tl.float32)
            q_chunk = q_chunk * q_scale[:, None]
            state_offsets = (
                offs_h[:, None, None] * head_k_dim * head_v_dim
                + offs_kc[None, :, None] * head_v_dim
                + offs_v[None, None, :]
            )
            state_mask = mask_kc[None, :, None] & mask_v[None, None, :]
            state = tl.load(
                initial_state_ptr + state_base + state_offsets,
                mask=state_mask,
                other=0.0,
            ).to(tl.float32)
            decayed_state = state * decay[:, None, None]
            new_state = (
                decayed_state + k_chunk[:, :, None] * delta[:, None, :]
            )
            output += tl.sum(new_state * q_chunk[:, :, None], axis=1)
            final_offsets = (
                offs_h[:, None, None] * BLOCK_K * BLOCK_V
                + offs_kc[None, :, None] * BLOCK_V
                + offs_v[None, None, :]
            )
            tl.store(
                final_state_ptr + final_base + final_offsets, new_state
            )

        tl.store(
            output_ptr + value_offsets,
            output.to(value_ptr.dtype.element_ty),
            mask=mask_v[None, :],
        )
        return

    if MERGE_HEADS == 2:
        num_units = num_v_heads // 2
        batch = pid // num_units
        unit = pid - batch * num_units
        base_value_head = unit * 2
    else:
        batch = pid // num_v_heads
        base_value_head = pid - batch * num_v_heads
    key_head = base_value_head // gqa_ratio

    offs_k = tl.arange(0, BLOCK_K).to(tl.int32)
    offs_v = tl.arange(0, BLOCK_V).to(tl.int32)
    mask_k = offs_k < head_k_dim
    mask_v = offs_v < head_v_dim

    qk_offsets = (batch * num_k_heads + key_head) * head_k_dim + offs_k
    q = tl.load(query_ptr + qk_offsets, mask=mask_k, other=0.0).to(tl.float32)
    k = tl.load(key_ptr + qk_offsets, mask=mask_k, other=0.0).to(tl.float32)
    q = tl.where(mask_k, q, 0.0)
    k = tl.where(mask_k, k, 0.0)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
    q = q / Q_NORM_SCALE

    if MERGE_HEADS == 2:
        # GQA 组内两个 value_head 共享 q/k；head 独立成轴，归约仍只沿 K 轴。
        offs_h = tl.arange(0, 2).to(tl.int32)
        value_head = base_value_head + offs_h
        value_offsets = (
            (batch * num_v_heads + value_head)[:, None] * head_v_dim
            + offs_v[None, :]
        )
        # r29：只发起 value 的 GM 搬运，FP32 转换与 mask 修正推迟到 delta 前。
        value_raw = tl.load(
            value_ptr + value_offsets, mask=mask_v[None, :], other=0.0
        )

        gate_offset = batch * num_v_heads + value_head
        b_value = tl.load(b_ptr + gate_offset).to(tl.float32)
        # 与单 head 路径一致，先在输入 dtype 下物化 beta，再提升到 FP32。
        beta = tl.sigmoid(b_value).to(b_ptr.dtype.element_ty)
        tl.store(beta_ptr + gate_offset, beta)
        # 寄存器内完成低精度 -> FP32 提升，与 GM 往返逐位等价，避免 store->load 串行等待。
        beta = beta.to(tl.float32)
        a_value = tl.load(a_ptr + gate_offset).to(tl.float32)
        a_log = tl.load(A_log_ptr + value_head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + value_head).to(tl.float32)

        # r29：state 的 32KB GM 搬运提前到 gate 计算之前发出，与 softplus/exp 重叠；
        # FP32 转换延迟到首次使用处。
        state_offsets = (
            offs_h[:, None, None] * head_k_dim * head_v_dim
            + offs_k[None, :, None] * head_v_dim
            + offs_v[None, None, :]
        )
        state_mask = mask_k[None, :, None] & mask_v[None, None, :]
        state_base = (
            (batch * num_v_heads + base_value_head) * head_k_dim * head_v_dim
        )
        state_raw = tl.load(
            initial_state_ptr + state_base + state_offsets,
            mask=state_mask,
            other=0.0,
        )

        softplus_input = a_value + dt_bias
        softplus_value = tl.where(
            softplus_input > 20.0,
            softplus_input,
            tl.log(1.0 + tl.exp(softplus_input)),
        )
        g = -tl.exp(a_log) * softplus_value
        decay = tl.exp(g)

        state = state_raw.to(tl.float32)
        decayed_state = state * decay[:, None, None]
        kv_mem = tl.sum(decayed_state * k[None, :, None], axis=1)
        value = value_raw.to(tl.float32)
        value = tl.where(mask_v[None, :], value, 0.0)
        delta = (value - kv_mem) * beta[:, None]
        new_state = decayed_state + k[None, :, None] * delta[:, None, :]
        output = tl.sum(new_state * q[None, :, None], axis=1)

        tl.store(
            output_ptr + value_offsets,
            output.to(value_ptr.dtype.element_ty),
            mask=mask_v[None, :],
        )
        final_offsets = (
            offs_h[:, None, None] * BLOCK_K * BLOCK_V
            + offs_k[None, :, None] * BLOCK_V
            + offs_v[None, None, :]
        )
        final_base = (batch * num_v_heads + base_value_head) * BLOCK_K * BLOCK_V
        tl.store(final_state_ptr + final_base + final_offsets, new_state)
    else:
        value_offsets = (batch * num_v_heads + base_value_head) * head_v_dim + offs_v
        value = tl.load(value_ptr + value_offsets, mask=mask_v, other=0.0).to(tl.float32)
        value = tl.where(mask_v, value, 0.0)

        gate_offset = batch * num_v_heads + base_value_head
        b_value = tl.load(b_ptr + gate_offset).to(tl.float32)
        # 参考实现先在 b 的 dtype 下生成 beta，再于递推入口提升到 FP32。
        # 经 GM 物化阻止编译器消除低精度 round-trip cast。
        beta = tl.sigmoid(b_value).to(b_ptr.dtype.element_ty)
        tl.store(beta_ptr + gate_offset, beta)
        # 单 head 为标量 gate 路径：编译器会折叠 fp32->低精度->fp32 的连续 vcast，
        # 该 GM 往返在此分支同时承担反折叠屏障作用，必须保留。
        beta = tl.load(beta_ptr + gate_offset).to(tl.float32)
        a_value = tl.load(a_ptr + gate_offset).to(tl.float32)
        a_log = tl.load(A_log_ptr + base_value_head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + base_value_head).to(tl.float32)
        softplus_input = a_value + dt_bias
        softplus_value = tl.where(
            softplus_input > 20.0,
            softplus_input,
            tl.log(1.0 + tl.exp(softplus_input)),
        )
        g = -tl.exp(a_log) * softplus_value
        decay = tl.exp(g)

        state_offsets = offs_k[:, None] * head_v_dim + offs_v[None, :]
        state_mask = mask_k[:, None] & mask_v[None, :]
        state_base = (
            (batch * num_v_heads + base_value_head) * head_k_dim * head_v_dim
        )
        state = tl.load(
            initial_state_ptr + state_base + state_offsets,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)

        decayed_state = state * decay
        kv_mem = tl.sum(decayed_state * k[:, None], axis=0)
        delta = (value - kv_mem) * beta
        new_state = decayed_state + k[:, None] * delta[None, :]
        output = tl.sum(new_state * q[:, None], axis=0)

        output_base = (batch * num_v_heads + base_value_head) * head_v_dim
        tl.store(
            output_ptr + output_base + offs_v,
            output.to(value_ptr.dtype.element_ty),
            mask=mask_v,
        )

        # A2 不使用 masked 2D state store；padded state 以完整一维连续块写回。
        flat_offsets = tl.arange(0, BLOCK_K * BLOCK_V).to(tl.int32)
        final_state_base = (
            (batch * num_v_heads + base_value_head) * BLOCK_K * BLOCK_V
        )
        tl.store(
            final_state_ptr + final_state_base + flat_offsets,
            tl.reshape(new_state, [BLOCK_K * BLOCK_V]),
        )


@torch.library.custom_op("mojo_npu_triton_a2::recurrent_gated_delta_rule_decode_fwd", mutates_args=())
def recurrent_gated_delta_rule_decode_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # A2 走 ``sigmoid(FP32) -> b.dtype`` 的硬件舍入，只服务 16 位激活；
    # FP32 输入属于 CPU 高精度 golden，由公共入口分派给 torch provider。
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"A2 Triton decode requires float16 or bfloat16 inputs, got {query.dtype}"
        )
    if b.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"A2 Triton decode requires a float16 or bfloat16 b, got {b.dtype}"
        )

    batch, seq_len, num_k_heads, head_k_dim = query.shape
    num_v_heads, head_v_dim = value.shape[-2:]
    if seq_len != 1 or key.shape[1] != 1 or value.shape[1] != 1:
        raise ValueError("A2 Triton decode covers cached decode only (seq_len == 1)")
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("query/key/value must share one dtype")
    if num_v_heads < num_k_heads or num_v_heads % num_k_heads:
        raise ValueError("num_v_heads must be a positive multiple of num_k_heads")
    if b.shape != (batch, 1, num_v_heads) or a.shape != (batch, 1, num_v_heads):
        raise ValueError(f"b and a must have shape {(batch, 1, num_v_heads)}")
    if A_log.shape != (num_v_heads,) or dt_bias.shape != (num_v_heads,):
        raise ValueError(f"A_log and dt_bias must have shape {(num_v_heads,)}")
    if initial_state.shape != (batch, num_v_heads, head_k_dim, head_v_dim):
        raise ValueError(
            "initial_state must have shape "
            f"{(batch, num_v_heads, head_k_dim, head_v_dim)}, got {tuple(initial_state.shape)}"
        )
    if initial_state.dtype != torch.float32:
        raise ValueError(f"initial_state must be float32, got {initial_state.dtype}")

    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()
    b = b.contiguous()
    a = a.contiguous()
    A_log = A_log.contiguous()
    dt_bias = dt_bias.contiguous()
    initial_state = initial_state.contiguous()

    block_k = triton.next_power_of_2(head_k_dim)
    block_v = triton.next_power_of_2(head_v_dim)
    if block_k * block_v > 8192:
        raise ValueError(
            f"padded state tile {block_k}x{block_v} exceeds the 8192 element budget"
        )
    gqa_ratio = num_v_heads // num_k_heads
    merge_heads = 1
    if (
        block_k == 64
        and block_v == 64
        and num_v_heads == 4 * num_k_heads
        and batch * num_v_heads >= 4096
    ):
        merge_heads = 5
    elif (
        block_k == 64
        and block_v == 64
        and num_v_heads >= 2 * num_k_heads
        and gqa_ratio % 2 == 0
    ):
        # MERGE_HEADS=2 shares one scalar q/k across two adjacent value heads,
        # which is only valid when both heads map to the same key head:
        # an even gqa_ratio guarantees that (and also makes num_v_heads even).
        merge_heads = 2
    elif num_v_heads % 2 == 0:
        if block_k == 64 and block_v == 64:
            # MHA 64x64（gqa_ratio=1，上一分支已排除 GQA 101）：复用 MERGE_HEADS=3，
            # 每个 program 合并相邻 2 个 value_head；奇数 gqa_ratio 也落在这里，
            # 因为该分支按 value_head 向量加载 q/k，不假设两个 head 同组。
            merge_heads = 3
        elif block_k == 64 and block_v == 128:
            merge_heads = 3
        elif block_k == 128 and block_v == 64:
            merge_heads = 4

    output = torch.empty(value.shape, dtype=value.dtype, device=value.device)
    final_state_storage = torch.empty(
        (batch, num_v_heads, block_k, block_v),
        dtype=torch.float32,
        device=initial_state.device,
    )
    beta_storage = torch.empty(
        (batch, num_v_heads), dtype=b.dtype, device=b.device
    )
    if merge_heads == 5:
        grid = (batch * num_v_heads // 4,)
    elif merge_heads > 1:
        grid = (batch * num_v_heads // 2,)
    else:
        grid = (batch * num_v_heads,)
    _recurrent_gated_delta_rule_decode_kernel[grid](
        query,
        key,
        value,
        b,
        a,
        A_log,
        dt_bias,
        initial_state,
        beta_storage,
        output,
        final_state_storage,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        gqa_ratio,
        Q_NORM_SCALE=float(head_k_dim**0.5),
        BLOCK_K=block_k,
        BLOCK_V=block_v,
        MERGE_HEADS=merge_heads,
    )
    final_state = final_state_storage[:, :, :head_k_dim, :head_v_dim]
    if head_k_dim < block_k or head_v_dim < block_v:
        # 只有非 2 幂维度会落在 padded 区；2 幂 shape 的切片本身已连续。
        final_state = final_state.contiguous()
    return output, final_state


@recurrent_gated_delta_rule_decode_fwd.register_fake
def _recurrent_gated_delta_rule_decode_fwd_fake(
    query, key, value, b, a, A_log, dt_bias, initial_state
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, _, _, head_k_dim = query.shape
    num_v_heads, head_v_dim = value.shape[-2:]
    return (
        torch.empty(value.shape, dtype=value.dtype, device=value.device),
        initial_state.new_empty((batch, num_v_heads, head_k_dim, head_v_dim)),
    )
