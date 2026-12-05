#pragma once
#include <ATen/ATen.h>
#include <tuple>
namespace mojo::native::a2 {
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
FlashAttentionForward(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                      const at::Tensor &cu_q_lens, const at::Tensor &cu_k_lens, int64_t maxq, int64_t maxk,
                      double scale, bool causal);
}
