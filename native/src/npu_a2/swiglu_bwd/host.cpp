#include "../common/swiglu_host.h"
#include "../swiglu_fwd/host.h"
#include "host.h"
#include <vector>

namespace mojo::native::a2 {
aclError LaunchSwigluBackward(uint32_t cores, aclrtStream stream, int dtype, void *a, void *b, void *grad,
                              void *da, void *db, uint64_t elements);

namespace {
std::tuple<at::Tensor, at::Tensor> LaunchSwigluBackwardTensor(const at::Tensor &grad, const at::Tensor &a,
                                                              const at::Tensor &b) {
  validate_swiglu(a, b);
  validate_swiglu(a, grad);
  auto da = at::empty_like(a), db = at::empty_like(b);
  if (!a.numel())
    return {da, db};
  c10::DeviceGuard guard(a.device());
  const auto npu_stream = c10_npu::getCurrentNPUStream(a.get_device());
  const auto stream = npu_stream.stream(false);
  const uint32_t cores = core_counts(a.get_device()).vector;
  const uint64_t elements = a.numel();
  const int dtype = a.scalar_type() == at::kBFloat16 ? 0 : (a.scalar_type() == at::kFloat ? 2 : 1);
  void *const a_ptr = a.data_ptr();
  void *const b_ptr = b.data_ptr();
  void *const grad_ptr = grad.data_ptr();
  void *const da_ptr = da.data_ptr();
  void *const db_ptr = db.data_ptr();
  submit("mojo_a2_swiglu", a.get_device(), retain_storages({&a, &b, &grad, &da, &db}),
         [a_ptr, b_ptr, grad_ptr, da_ptr, db_ptr, dtype, elements, stream, cores]() {
           CheckAcl(LaunchSwigluBackward(cores, stream, dtype, a_ptr, b_ptr, grad_ptr, da_ptr, db_ptr, elements),
                    "A2 SwiGLU");
         });
  return {da, db};
}
} // namespace

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>>
SwigluBackward(const at::Tensor &grad, const at::Tensor &a, const at::Tensor &b,
               const std::optional<at::Tensor> &scales) {
  if (!scales.has_value()) {
    auto [da, db] = LaunchSwigluBackwardTensor(grad.contiguous(), a.contiguous(), b.contiguous());
    return {da, db, std::nullopt};
  }
  auto compute_a = a.to(at::kFloat).contiguous();
  auto compute_b = b.to(at::kFloat).contiguous();
  auto grad_f = grad.to(at::kFloat);
  auto row_sizes = a.sizes().slice(0, a.dim() > 0 ? a.dim() - 1 : 0);
  std::vector<int64_t> scale_shape(row_sizes.begin(), row_sizes.end());
  scale_shape.push_back(1);
  auto weighted = (grad_f * scales->to(at::kFloat).reshape(scale_shape)).contiguous();
  auto [da, db] = LaunchSwigluBackwardTensor(weighted, compute_a, compute_b);
  auto output = SwigluForward(compute_a, compute_b);
  auto ds = (output * grad_f).sum(-1).reshape(scales->sizes()).to(scales->scalar_type());
  return {da.to(a.scalar_type()), db.to(b.scalar_type()), ds};
}
} // namespace mojo::native::a2
