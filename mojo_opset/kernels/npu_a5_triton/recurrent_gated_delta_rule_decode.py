"""Single-token recurrent gated delta rule decode (A5 NPU Triton).

The kernel body is the adopted week4 implementation (source snapshot SHA256
``6ec03c8e50bce505cc04ca157123c8e5f585935dff92f566119fbe44a19f9464``); only the
host plumbing moved: the buffer allocations live inside this module, the device
synchronize is gone, and the padded state slice is copied back only when the
head dimensions are not powers of two.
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
    BETA_RNE_SHIFT: tl.constexpr,
    BETA_RNE_MASK: tl.constexpr,
    BETA_MIN_NORMAL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int32)
    batch = pid // num_v_heads
    value_head = pid - batch * num_v_heads
    key_head = value_head // gqa_ratio

    offs_k = tl.arange(0, BLOCK_K).to(tl.int32)
    offs_v = tl.arange(0, BLOCK_V).to(tl.int32)
    mask_k = offs_k < head_k_dim
    mask_v = offs_v < head_v_dim

    qk_offsets = (batch * num_k_heads + key_head) * head_k_dim + offs_k
    q = tl.load(query_ptr + qk_offsets, mask=mask_k, other=0.0).to(tl.float32)
    k = tl.load(key_ptr + qk_offsets, mask=mask_k, other=0.0).to(tl.float32)

    # 所有独立 load 先发射：4 个门控标量、value 与 state，再进入归一化计算，
    # 让 state MTE2 与 q/k 归一化、标量 gate 链重叠。
    gate_offset = batch * num_v_heads + value_head
    b_value = tl.load(b_ptr + gate_offset).to(tl.float32)
    a_value = tl.load(a_ptr + gate_offset).to(tl.float32)
    a_log = tl.load(A_log_ptr + value_head).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + value_head).to(tl.float32)

    value_offsets = (batch * num_v_heads + value_head) * head_v_dim + offs_v
    value = tl.load(value_ptr + value_offsets, mask=mask_v, other=0.0).to(tl.float32)

    state_offsets = offs_k[:, None] * head_v_dim + offs_v[None, :]
    state_mask = mask_k[:, None] & mask_v[None, :]
    state_base = (batch * num_v_heads + value_head) * head_k_dim * head_v_dim
    state = tl.load(
        initial_state_ptr + state_base + state_offsets,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)

    q = tl.where(mask_k, q, 0.0)
    k = tl.where(mask_k, k, 0.0)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
    q = q / Q_NORM_SCALE
    value = tl.where(mask_v, value, 0.0)

    beta32 = tl.sigmoid(b_value)
    # 参考实现先在 b 的 dtype 下生成 beta，再于递推入口提升到 FP32。
    # 这里用寄存器内 RNE 位运算复现同一次低精度舍入，去掉 GM store→load 物化。
    if beta32 < BETA_MIN_NORMAL:
        # 次正规/下溢区回退设备 cast，保证任意输入下逐 bit 等价。
        tl.store(beta_ptr + gate_offset, beta32.to(b_ptr.dtype.element_ty))
        beta = tl.load(beta_ptr + gate_offset).to(tl.float32)
    else:
        beta_bits = beta32.to(tl.int32, bitcast=True)
        beta_bits = (
            beta_bits
            + ((1 << (BETA_RNE_SHIFT - 1)) - 1)
            + ((beta_bits >> BETA_RNE_SHIFT) & 1)
        )
        beta_bits = beta_bits & BETA_RNE_MASK
        beta = beta_bits.to(tl.float32, bitcast=True)
    softplus_input = a_value + dt_bias
    softplus_value = tl.where(
        softplus_input > 20.0,
        softplus_input,
        tl.log(1.0 + tl.exp(softplus_input)),
    )
    g = -tl.exp(a_log) * softplus_value
    decay = tl.exp(g)

    decayed_state = state * decay
    kv_mem = tl.sum(decayed_state * k[:, None], axis=0)
    delta = (value - kv_mem) * beta
    new_state = decayed_state + k[:, None] * delta[None, :]
    output = tl.sum(state * q[:, None], axis=0) * decay + tl.sum(k * q, axis=0) * delta

    output_base = (batch * num_v_heads + value_head) * head_v_dim
    tl.store(
        output_ptr + output_base + offs_v,
        output.to(value_ptr.dtype.element_ty),
        mask=mask_v,
    )

    # A2 不使用 masked 2D state store；padded state 以完整一维连续块写回。
    flat_offsets = tl.arange(0, BLOCK_K * BLOCK_V).to(tl.int32)
    final_state_base = (
        (batch * num_v_heads + value_head) * BLOCK_K * BLOCK_V
    )
    tl.store(
        final_state_ptr + final_state_base + flat_offsets,
        tl.reshape(new_state, [BLOCK_K * BLOCK_V]),
    )


@torch.library.custom_op("mojo_npu_triton_a5::recurrent_gated_delta_rule_decode_fwd", mutates_args=())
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
    # The RNE beta rounding branches on the ``b`` bit width, so the kernel only
    # serves 16-bit activations; FP32 inputs belong to the widened CPU golden.
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"A5 Triton decode requires float16 or bfloat16 inputs, got {query.dtype}"
        )
    if b.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"A5 Triton decode requires a float16 or bfloat16 b, got {b.dtype}"
        )

    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()
    b = b.contiguous()
    a = a.contiguous()
    A_log = A_log.contiguous()
    dt_bias = dt_bias.contiguous()
    initial_state = initial_state.contiguous()

    batch, _, num_k_heads, head_k_dim = query.shape
    num_v_heads, head_v_dim = value.shape[-2:]

    block_k = triton.next_power_of_2(head_k_dim)
    block_v = triton.next_power_of_2(head_v_dim)
    if block_k * block_v > 8192:
        raise ValueError(
            f"padded state tile {block_k}x{block_v} exceeds the 8192 element budget"
        )

    # b 的低精度尾数：bf16 去掉 16 位、fp16 去掉 13 位；次正规下界分别为 2^-126 / 2^-14。
    if b.dtype == torch.bfloat16:
        beta_rne_shift, beta_rne_mask, beta_min_normal = 16, -65536, 2.0 ** -126
    else:
        beta_rne_shift, beta_rne_mask, beta_min_normal = 13, -8192, 2.0 ** -14

    output = torch.empty(value.shape, dtype=value.dtype, device=value.device)
    final_state_storage = torch.empty(
        (batch, num_v_heads, block_k, block_v),
        dtype=torch.float32,
        device=initial_state.device,
    )
    beta_storage = torch.empty((batch, num_v_heads), dtype=b.dtype, device=b.device)
    _recurrent_gated_delta_rule_decode_kernel[(batch * num_v_heads,)](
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
        num_v_heads // num_k_heads,
        Q_NORM_SCALE=float(head_k_dim**0.5),
        BLOCK_K=block_k,
        BLOCK_V=block_v,
        BETA_RNE_SHIFT=beta_rne_shift,
        BETA_RNE_MASK=beta_rne_mask,
        BETA_MIN_NORMAL=beta_min_normal,
    )
    final_state = final_state_storage[:, :, :head_k_dim, :head_v_dim]
    if head_k_dim < block_k or head_v_dim < block_v:
        # 只有非 2 幂维度会切到 padded 区，2 幂 shape 的切片本身已连续。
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
