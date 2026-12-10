#include "../common/group_gemm_host.h"
#include "host.h"

namespace mojo::native::a2 {
aclError LaunchGroupGemmWgrad(uint32_t cores, aclrtStream stream, bool is_bf16, void *input, void *weight,
                              void *counts, void *output, const GroupTiling &tiling);

at::Tensor GroupGemmWgrad(const at::Tensor &x_in, const at::Tensor &w_in, const at::Tensor &counts_in) {
  auto x = x_in.contiguous();
  auto w = w_in.contiguous();
  auto counts = counts_in.to(x.device(), at::kInt).contiguous();
  validate_group(x, w, counts, true);
  c10::DeviceGuard guard(x.device());
  const int64_t m = x.size(1), n = w.size(1), k = x.size(0);
  TORCH_CHECK(w.size(0) == k, "group GEMM contraction dimensions differ");
  auto out = at::zeros({counts.numel(), m, n}, x.options());
  if (!m || !n || !k)
    return out;
  const auto ns = c10_npu::getCurrentNPUStream(x.get_device());
  const auto stream = ns.stream(false);
  const auto cores = core_counts(x.get_device()).cube;
  auto tiling = make_group_tiling(m, n, k, counts.numel(), x.scalar_type(), true, cores);
  const auto dtype = x.scalar_type();
  void *const x_ptr = x.data_ptr();
  void *const w_ptr = w.data_ptr();
  void *const counts_ptr = counts.data_ptr();
  void *const out_ptr = out.data_ptr();
  submit("mojo_a2_group_wgrad", x.get_device(), retain_storages({&x, &w, &counts, &out}),
         [x_ptr, w_ptr, counts_ptr, out_ptr, dtype, tiling, cores, stream]() {
           if (dtype == at::kBFloat16 || dtype == at::kHalf) {
             CheckAcl(LaunchGroupGemmWgrad(cores, stream, dtype == at::kBFloat16, x_ptr, w_ptr, counts_ptr,
                                           out_ptr, tiling),
                      "A2 grouped matmul launch");
             return;
           }
           TORCH_CHECK(false, "unsupported grouped matmul specialization");
         });
  return out;
}
} // namespace mojo::native::a2
