#pragma once
#include "rope_tiling.h"
#include "torch_utils.h"
#include <limits>
#include <tuple>

namespace mojo::native::a2 {
inline int32_t checked_rope_dim(int64_t value) {
  TORCH_CHECK(value >= 0 && value <= std::numeric_limits<int32_t>::max(), "A2 rope dimension exceeds int32");
  return static_cast<int32_t>(value);
}
inline void validate_rope(const at::Tensor &input, const at::Tensor &sin, const at::Tensor &cos,
                          int64_t rotary_dim) {
  tensor(input, "input");
  tensor(sin, "sin");
  tensor(cos, "cos");
  TORCH_CHECK(input.dim() == 3 && sin.dim() == 2 && cos.sizes() == sin.sizes(),
              "A2 rope expects input [T,H,D], tables [S,R]");
  TORCH_CHECK(input.device() == sin.device() && sin.device() == cos.device(),
              "A2 rope tensors must share device");
  TORCH_CHECK(sin.scalar_type() == cos.scalar_type(), "cos/sin must share dtype");
  TORCH_CHECK(rotary_dim > 0 && rotary_dim % 16 == 0 && rotary_dim <= input.size(2) &&
                  rotary_dim == sin.size(1),
              "rotary_dim must match tables, be a positive multiple of 16, and fit D");
  TORCH_CHECK(input.size(1) > 0 && input.size(2) > 0, "A2 rope requires nonempty heads");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kHalf ||
                  input.scalar_type() == at::kFloat,
              "A2 rope supports BF16/FP16/FP32");
  TORCH_CHECK(sin.scalar_type() == input.scalar_type() || sin.scalar_type() == at::kFloat,
              "A2 rope tables must have input dtype or FP32");
  checked_rope_dim(input.size(0));
  checked_rope_dim(input.size(1));
  checked_rope_dim(input.size(2));
  checked_rope_dim(input.size(1) * input.size(2));
}
inline RopeForwardTiling make_rope_tiling(const at::Tensor &input, int64_t rotary_dim, uint32_t &cores) {
  const int64_t ratio = (input.size(2) + rotary_dim - 1) / rotary_dim;
  const int64_t bytes_per_element = input.scalar_type() == at::kFloat ? 20 : 18;
  const int32_t valid_chunk = std::min<int64_t>(input.scalar_type() == at::kFloat ? 64 : 72,
                                                192 * 1024 / (bytes_per_element * rotary_dim * ratio));
  TORCH_CHECK(valid_chunk > 0 && rotary_dim <= 2032, "RoPE dimensions exceed the A2 UB/repeat-stride limits");
  RopeForwardTiling tiling{};
  tiling.token_num = checked_rope_dim(input.size(0));
  tiling.head_num = checked_rope_dim(input.size(1));
  tiling.head_dim = checked_rope_dim(input.size(2));
  tiling.seqlen_per_block = valid_chunk * 12;
  tiling.batch_size = (tiling.token_num + tiling.seqlen_per_block - 1) / tiling.seqlen_per_block;
  tiling.token_num_stride = tiling.head_num * tiling.head_dim;
  tiling.head_num_stride = tiling.head_dim;
  tiling.cut_head_dim = checked_rope_dim(rotary_dim);
  const int32_t total = checked_rope_dim(static_cast<int64_t>(tiling.batch_size) * tiling.head_num);
  cores = std::min<uint32_t>(core_counts(input.get_device()).vector, total);
  tiling.blocks_per_core = (total + cores - 1) / cores;
  tiling.blocks_per_core_tail = total / cores;
  tiling.normal_cores = total - tiling.blocks_per_core_tail * cores;
  tiling.tail_cores = cores - tiling.normal_cores;
  tiling.chunk_size =
      (tiling.token_num > valid_chunk * tiling.batch_size ? valid_chunk
                                                          : tiling.token_num / tiling.batch_size) *
      ((tiling.head_dim + tiling.cut_head_dim - 1) / tiling.cut_head_dim);
  // The explicit-stride vector instructions encode repeat count in uint8_t.
  tiling.chunk_size = std::min<int32_t>(tiling.chunk_size, 255);
  return tiling;
}
inline at::Tensor pad_rope_pair(const at::Tensor &value, int64_t padding, double fill) {
  auto chunks = value.chunk(2, -1);
  TORCH_CHECK_VALUE(chunks.size() == 2, "RoPE rotation width must be positive, even and fit the input");
  return at::cat({at::constant_pad_nd(chunks[0], {0, padding}, fill),
                  at::constant_pad_nd(chunks[1], {0, padding}, fill)},
                 -1);
}
template <typename LaunchFn>
inline at::Tensor rotate_rope_leaf(const at::Tensor &input, const at::Tensor &cos_in, const at::Tensor &sin_in,
                                   LaunchFn launch_fn) {
  const int64_t rotary = cos_in.size(-1);
  TORCH_CHECK_VALUE(rotary > 0 && rotary % 2 == 0 && rotary <= input.size(-1) && sin_in.size(-1) == rotary,
                    "RoPE rotation width must be positive, even and fit the input");
  const int64_t half = rotary / 2;
  const int64_t padded_half = ((half + 7) / 8) * 8;
  const int64_t prefix = input.size(-1) - rotary;
  at::Tensor output, cos = cos_in, sin = sin_in;
  if (padded_half != half) {
    const int64_t padding = padded_half - half;
    output = at::cat({input.slice(-1, 0, prefix), pad_rope_pair(input.slice(-1, prefix), padding, 0.0)}, -1);
    cos = pad_rope_pair(cos_in, padding, 1.0);
    sin = pad_rope_pair(sin_in, padding, 0.0);
  } else {
    output = input.clone(at::MemoryFormat::Contiguous);
  }
  launch_fn(output.reshape({-1, output.size(-2), output.size(-1)}), sin.contiguous(), cos.contiguous(),
            cos.size(-1));
  if (padded_half != half) {
    output = at::cat({output.slice(-1, 0, prefix), output.slice(-1, prefix, prefix + half),
                      output.slice(-1, prefix + padded_half, prefix + padded_half + half)},
                     -1);
  }
  return output;
}
template <typename LaunchFn>
inline std::tuple<at::Tensor, at::Tensor> rotate_rope_pair(const at::Tensor &q, const at::Tensor &k,
                                                           const at::Tensor &cos, const at::Tensor &sin,
                                                           int64_t unsqueeze_dim, LaunchFn launch_fn) {
  TORCH_CHECK_VALUE((q.dim() == 3 || q.dim() == 4) && k.dim() == q.dim() && (cos.dim() == 2 || cos.dim() == 3),
                    "native RoPE expects 3D/4D Q,K and 2D/3D tables");
  if (unsqueeze_dim < 0) {
    unsqueeze_dim += cos.dim() + 1;
  }
  TORCH_CHECK_VALUE(unsqueeze_dim == cos.dim() - 2 || unsqueeze_dim == cos.dim() - 1,
                    "unsqueeze_dim must identify the head axis");
  const bool head_first = unsqueeze_dim == cos.dim() - 2;
  auto process = [&](const at::Tensor &x) {
    auto original_shape = x.sizes();
    auto normalized = head_first ? x.transpose(-2, -3) : x;
    at::Tensor c, s;
    if (normalized.dim() == 3) {
      TORCH_CHECK_VALUE(cos.dim() == 2 && cos.size(0) == normalized.size(0),
                        "RoPE table sequence length must match input");
      c = cos.contiguous();
      s = sin.contiguous();
    } else {
      const int64_t batch = normalized.size(0);
      const int64_t seq = normalized.size(1);
      c = cos.expand({batch, seq, cos.size(-1)}).contiguous().reshape({batch * seq, cos.size(-1)});
      s = sin.expand({batch, seq, sin.size(-1)}).contiguous().reshape({batch * seq, sin.size(-1)});
    }
    auto y = rotate_rope_leaf(normalized, c, s, launch_fn);
    return head_first ? y.transpose(-2, -3).contiguous() : y.reshape(original_shape);
  };
  auto q_out = process(q);
  auto k_out = process(k);
  return {q_out, k_out};
}
} // namespace mojo::native::a2
