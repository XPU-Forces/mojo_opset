#include <torch/extension.h>
#include <torch/library.h>

#ifdef MOJO_NATIVE_WITH_TOPK
#include "topk/host.h"
#endif

#include "swa/registration.h"

#ifdef MOJO_NATIVE_WITH_DENSE_GEMM
#include "dense_gemm/host.h"
#endif

#ifdef MOJO_NATIVE_HAS_PRIVATE_BINDINGS
namespace mojo::native::a5 {
void BindPrivate(pybind11::module_& m);
}
#endif

namespace {
#ifdef MOJO_NATIVE_WITH_TOPK
std::tuple<std::optional<at::Tensor>, at::Tensor> TopKInferOp(
    const at::Tensor& input, int64_t topk, bool sorted, const std::optional<at::Tensor>& end,
    at::ScalarType indices_type, bool sorted_index, const std::optional<at::Tensor>& output_idx_offset,
    int64_t idx_oob_fill_value, double value_oob_fill_value, bool return_value,
    bool abort_when_nan_found) {
    return mojo::native::a5::TopKForward(
        input, topk, sorted, end, indices_type, sorted_index, std::nullopt, output_idx_offset,
        idx_oob_fill_value, value_oob_fill_value, return_value, abort_when_nan_found);
}
#endif
}  // namespace

// The module loads registrations; C++ dispatcher operators enter through torch.ops.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef MOJO_NATIVE_HAS_PRIVATE_BINDINGS
    mojo::native::a5::BindPrivate(m);
#else
    (void)m;
#endif
}

TORCH_LIBRARY_IMPL(mojo_npu_native_a5, PrivateUse1, m) {
#ifdef MOJO_NATIVE_WITH_TOPK
    m.impl("topk_infer", TORCH_FN(TopKInferOp));
#endif
    mojo::native::RegisterSwa(m);
#ifdef MOJO_NATIVE_WITH_DENSE_GEMM
    m.impl("dense_gemm", TORCH_FN(mojo::native::DenseGemm));
#endif
}
