#include "../common/rope_host.h"
#include "host.h"

namespace mojo::native::a2 {
aclError LaunchRopeBackward(uint32_t cores, aclrtStream stream, int input_dtype, bool fp32_table, void *input,
                            void *sin, void *cos, const RopeForwardTiling &tiling);

namespace {
void LaunchRopeBackwardInplace(const at::Tensor &input, const at::Tensor &sin, const at::Tensor &cos,
                               int64_t rotary_dim) {
  validate_rope(input, sin, cos, rotary_dim);
  TORCH_CHECK(sin.size(0) >= input.size(0), "tables must cover all input tokens");
  if (!input.numel())
    return;
  c10::DeviceGuard guard(input.device());
  const auto npu_stream = c10_npu::getCurrentNPUStream(input.get_device());
  const auto stream = npu_stream.stream(false);
  uint32_t cores;
  auto tiling = make_rope_tiling(input, rotary_dim, cores);
  const auto in_dtype = input.scalar_type();
  const auto sin_dtype = sin.scalar_type();
  void *const in_ptr = input.data_ptr();
  void *const sin_ptr = sin.data_ptr();
  void *const cos_ptr = cos.data_ptr();
  submit("mojo_a2_rope_bwd", input.get_device(), retain_storages({&input, &sin, &cos}),
         [in_ptr, sin_ptr, cos_ptr, in_dtype, sin_dtype, tiling, cores, stream]() {
    if (in_dtype == at::kBFloat16 && (sin_dtype == at::kBFloat16 || sin_dtype == at::kFloat)) {
      CheckAcl(LaunchRopeBackward(cores, stream, 0, sin_dtype == at::kFloat, in_ptr, sin_ptr, cos_ptr, tiling),
               "A2 rope backward");
      return;
    }
    if (in_dtype == at::kHalf && (sin_dtype == at::kHalf || sin_dtype == at::kFloat)) {
      CheckAcl(LaunchRopeBackward(cores, stream, 1, sin_dtype == at::kFloat, in_ptr, sin_ptr, cos_ptr, tiling),
               "A2 rope backward");
      return;
    }
    if (in_dtype == at::kFloat && sin_dtype == at::kFloat) {
      CheckAcl(LaunchRopeBackward(cores, stream, 2, true, in_ptr, sin_ptr, cos_ptr, tiling),
               "A2 rope backward");
      return;
    }
    TORCH_CHECK(false, "unsupported A2 rope specialization");
  });
}
} // namespace

std::tuple<at::Tensor, at::Tensor> RopeBackward(const at::Tensor &q, const at::Tensor &k,
                                                const at::Tensor &cos, const at::Tensor &sin,
                                                int64_t unsqueeze_dim) {
  return rotate_rope_pair(q, k, cos, sin, unsqueeze_dim, LaunchRopeBackwardInplace);
}
} // namespace mojo::native::a2
