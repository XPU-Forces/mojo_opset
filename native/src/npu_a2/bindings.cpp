#include <torch/extension.h>
#include <torch/library.h>

#ifdef MOJO_NATIVE_WITH_VARLEN_FA
#include "varlen_fa/host.h"
#endif

#ifdef MOJO_NATIVE_WITH_ROPE_FWD
#include "rope_fwd/host.h"
#endif
#ifdef MOJO_NATIVE_WITH_ROPE_BWD
#include "rope_bwd/host.h"
#endif
#ifdef MOJO_NATIVE_WITH_SWIGLU_FWD
#include "swiglu_fwd/host.h"
#endif
#ifdef MOJO_NATIVE_WITH_SWIGLU_BWD
#include "swiglu_bwd/host.h"
#endif

#ifdef MOJO_NATIVE_WITH_GROUP_GEMM_FWD
#include "group_gemm_fwd/host.h"
#endif
#ifdef MOJO_NATIVE_WITH_GROUP_GEMM_BWD
#include "group_gemm_bwd/host.h"
#endif

#ifdef MOJO_NATIVE_WITH_FA_FWD
#include "fa_fwd/host.h"
#endif
#ifdef MOJO_NATIVE_WITH_FA_BWD
#include "fa_bwd/host.h"
#endif

#ifdef MOJO_NATIVE_HAS_PRIVATE_BINDINGS
namespace mojo::native::a2 {
void BindPrivate(pybind11::module_& m);
}
#endif

TORCH_LIBRARY_IMPL(mojo_npu_native_a2, PrivateUse1, m) {
#ifdef MOJO_NATIVE_WITH_SWIGLU_FWD
  m.impl("swiglu_fwd", TORCH_FN(mojo::native::a2::SwigluForward));
#endif
#ifdef MOJO_NATIVE_WITH_SWIGLU_BWD
  m.impl("swiglu_bwd", TORCH_FN(mojo::native::a2::SwigluBackward));
#endif
#ifdef MOJO_NATIVE_WITH_ROPE_FWD
  m.impl("rope_fwd", TORCH_FN(mojo::native::a2::RopeForward));
#endif
#ifdef MOJO_NATIVE_WITH_ROPE_BWD
  m.impl("rope_bwd", TORCH_FN(mojo::native::a2::RopeBackward));
#endif
#ifdef MOJO_NATIVE_WITH_FA_FWD
  m.impl("flash_attention_fwd", TORCH_FN(mojo::native::a2::FlashAttentionForward));
#endif
#ifdef MOJO_NATIVE_WITH_FA_BWD
  m.impl("flash_attention_bwd", TORCH_FN(mojo::native::a2::FlashAttentionBackward));
#endif
#ifdef MOJO_NATIVE_WITH_GROUP_GEMM_FWD
  m.impl("group_gemm", TORCH_FN(mojo::native::a2::GroupGemm));
#endif
#ifdef MOJO_NATIVE_WITH_GROUP_GEMM_BWD
  m.impl("group_gemm_wgrad", TORCH_FN(mojo::native::a2::GroupGemmWgrad));
#endif
#ifdef MOJO_NATIVE_WITH_VARLEN_FA
  m.impl("varlen_fa_infer", TORCH_FN(mojo::native::VarlenFaInfer));
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef MOJO_NATIVE_HAS_PRIVATE_BINDINGS
  mojo::native::a2::BindPrivate(m);
#else
  (void)m;
#endif
}
