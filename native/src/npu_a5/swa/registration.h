#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <optional>
#include <tuple>
#include <torch/library.h>

#ifdef MOJO_NATIVE_WITH_SWA
#include "host.h"
#endif
#ifdef MOJO_NATIVE_WITH_SWA_BACKWARD
#include "../swa_backward/host.h"
#endif

namespace mojo::native {

#ifdef MOJO_NATIVE_WITH_SWA
static inline at::Tensor NativeSwaInferOp(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &cu_q_lens, const at::Tensor &cu_k_lens, bool is_causal,
    std::optional<int64_t> local_window_size,
    std::optional<int64_t> global_window_size, double softmax_scale,
    bool gqa_interleave) {
  TORCH_CHECK_VALUE(local_window_size.has_value() && global_window_size.has_value(),
                    "AscendC SWA requires explicit local and global window sizes");
  return LaunchSwaCurrentStream(q, k, v, cu_q_lens, cu_k_lens, is_causal,
                                *local_window_size, *global_window_size,
                                softmax_scale, gqa_interleave ? 1 : 0, 0);
}

static inline at::Tensor SwaInferOp(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &cu_q_lens, const at::Tensor &cu_k_lens, bool is_causal,
    std::optional<int64_t> local_window_size,
    std::optional<int64_t> global_window_size, double softmax_scale,
    bool gqa_interleave, double softcap = 0.0) {
  return LaunchSwaInferCurrentStream(
      q, k, v, cu_q_lens, cu_k_lens, is_causal,
      local_window_size.value_or(-1), global_window_size.value_or(0),
      softmax_scale, gqa_interleave ? 1 : 0, 0, softcap);
}

static inline std::tuple<at::Tensor, at::Tensor, at::Tensor> SwaFwdOp(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &cu_q_lens, const at::Tensor &cu_k_lens, bool is_causal,
    std::optional<int64_t> local_window_size,
    std::optional<int64_t> global_window_size, double softmax_scale,
    bool gqa_interleave, bool output_f32, double softcap = 0.0) {
  return LaunchSwaTrainingCurrentStream(
      q, k, v, cu_q_lens, cu_k_lens, is_causal,
      local_window_size.value_or(-1), global_window_size.value_or(0),
      softmax_scale, gqa_interleave ? 1 : 0, output_f32, 0, softcap);
}
#endif

#ifdef MOJO_NATIVE_WITH_SWA_BACKWARD
static inline std::tuple<at::Tensor, at::Tensor, at::Tensor> SwaBwdOp(
    const at::Tensor &grad_output, const at::Tensor &q, const at::Tensor &k,
    const at::Tensor &v, const at::Tensor &output,
    const at::Tensor &softmax_lse, const at::Tensor &cu_q_lens,
    const at::Tensor &cu_k_lens, int64_t local_window_size,
    bool gqa_interleave, int64_t global_window_size, double softmax_scale,
    double softcap = 0.0) {
  auto [grad_q, grad_k, grad_v, workspace] = LaunchSwaBackwardCurrentStream(
      q, k, v, output, grad_output, softmax_lse, cu_q_lens, cu_k_lens,
      local_window_size, gqa_interleave ? 1 : 0, global_window_size,
      softmax_scale, softcap);
  (void)workspace;
  return {grad_q, grad_k, grad_v};
}
#endif

static inline void RegisterSwa(torch::Library &m) {
#ifdef MOJO_NATIVE_WITH_SWA
  m.impl("native_swa_infer", TORCH_FN(NativeSwaInferOp));
  m.impl("swa_infer", TORCH_FN(SwaInferOp));
#endif
#if defined(MOJO_NATIVE_WITH_SWA) && defined(MOJO_NATIVE_WITH_SWA_BACKWARD)
  m.impl("swa_fwd", TORCH_FN(SwaFwdOp));
#endif
#ifdef MOJO_NATIVE_WITH_SWA_BACKWARD
  m.impl("swa_bwd", TORCH_FN(SwaBwdOp));
#endif
}

}  // namespace mojo::native
