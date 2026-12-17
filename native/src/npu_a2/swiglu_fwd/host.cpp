#include "../common/swiglu_host.h"
#include "host.h"
#include <vector>

namespace mojo::native::a2 {
aclError LaunchSwigluForward(uint32_t cores, aclrtStream stream, int dtype, void *a, void *b, void *output,
                             uint64_t elements);

namespace {
at::Tensor LaunchSwigluForwardTensor(const at::Tensor &a, const at::Tensor &b) {
  validate_swiglu(a, b);
  auto output = at::empty_like(a);
  if (!a.numel())
    return output;
  c10::DeviceGuard guard(a.device());
  const auto npu_stream = c10_npu::getCurrentNPUStream(a.get_device());
  const auto stream = npu_stream.stream(false);
  const uint32_t cores = core_counts(a.get_device()).vector;
  const uint64_t elements = a.numel();
  const int dtype = a.scalar_type() == at::kBFloat16 ? 0 : (a.scalar_type() == at::kFloat ? 2 : 1);
  void *const a_ptr = a.data_ptr();
  void *const b_ptr = b.data_ptr();
  void *const out_ptr = output.data_ptr();
  submit("mojo_a2_swiglu", a.get_device(), retain_storages({&a, &b, &output}),
         [a_ptr, b_ptr, out_ptr, dtype, elements, stream, cores]() {
    CheckAcl(LaunchSwigluForward(cores, stream, dtype, a_ptr, b_ptr, out_ptr, elements), "A2 SwiGLU");
  });
  return output;
}
} // namespace

at::Tensor SwigluForward(const at::Tensor &a, const at::Tensor &b,
                         const std::optional<at::Tensor> &scales) {
  if (!scales.has_value()) {
    return LaunchSwigluForwardTensor(a.contiguous(), b.contiguous());
  }
  auto output = LaunchSwigluForwardTensor(a.to(at::kFloat).contiguous(), b.to(at::kFloat).contiguous());
  auto row_sizes = a.sizes().slice(0, a.dim() > 0 ? a.dim() - 1 : 0);
  std::vector<int64_t> scale_shape(row_sizes.begin(), row_sizes.end());
  scale_shape.push_back(1);
  return (output * scales->to(at::kFloat).reshape(scale_shape)).to(a.scalar_type());
}
} // namespace mojo::native::a2
