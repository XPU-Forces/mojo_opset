#include "../common/group_gemm_host.h"
#include "host.h"

namespace mojo::native::a2 {
aclError LaunchGroupGemmForward(uint32_t cores, aclrtStream stream, bool is_bf16, bool transpose_weight,
                                void *input, void *weight, void *counts, void *output,
                                const GroupTiling &tiling);

at::Tensor GroupGemm(const at::Tensor &x_in, const at::Tensor &w_in, const at::Tensor &counts_in,
                     bool transpose_weight) {
  auto x = x_in.contiguous();
  auto w = w_in.contiguous();
  auto counts = counts_in.to(x.device(), at::kInt).contiguous();
  validate_group(x, w, counts, false);
  c10::DeviceGuard guard(x.device());
  const int64_t m = x.size(0), n = w.size(transpose_weight ? 1 : 2), k = x.size(1);
  TORCH_CHECK(w.size(transpose_weight ? 2 : 1) == k, "group GEMM contraction dimensions differ");
  auto out = !k ? at::zeros({m, n}, x.options()) : at::empty({m, n}, x.options());
  if (!m || !n || !k)
    return out;
  const auto ns = c10_npu::getCurrentNPUStream(x.get_device());
  const auto stream = ns.stream(false);
  const auto cores = core_counts(x.get_device()).cube;
  auto tiling = make_group_tiling(m, n, k, counts.numel(), x.scalar_type(), false, cores);
  const auto dtype = x.scalar_type();
  void *const x_ptr = x.data_ptr();
  void *const w_ptr = w.data_ptr();
  void *const counts_ptr = counts.data_ptr();
  void *const out_ptr = out.data_ptr();
  submit("mojo_a2_group_gemm", x.get_device(), retain_storages({&x, &w, &counts, &out}),
         [x_ptr, w_ptr, counts_ptr, out_ptr, dtype, tiling, cores, stream, transpose_weight]() {
           if (dtype == at::kBFloat16 || dtype == at::kHalf) {
             CheckAcl(LaunchGroupGemmForward(cores, stream, dtype == at::kBFloat16, transpose_weight,
                                             x_ptr, w_ptr, counts_ptr, out_ptr, tiling),
                      "A2 grouped matmul launch");
             return;
           }
           TORCH_CHECK(false, "unsupported grouped matmul specialization");
         });
  return out;
}
} // namespace mojo::native::a2
