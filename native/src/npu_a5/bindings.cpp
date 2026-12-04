#include <torch/extension.h>
#include <torch/library.h>

#ifdef MOJO_NATIVE_WITH_TOPK
#include "topk/host.h"
#endif

#ifdef MOJO_NATIVE_WITH_LIGHTNING_INDEXER
#include "lightning_indexer/host.h"
#endif

#include "swa/registration.h"

#ifdef MOJO_NATIVE_WITH_MAGI_ATTENTION
#include "magi_attention/host.h"
#endif

#ifdef MOJO_NATIVE_WITH_VWN
#include "vwn/host.h"
#endif

#ifdef MOJO_NATIVE_WITH_DENSE_GEMM
#include "dense_gemm/host.h"
#endif

#ifdef MOJO_NATIVE_WITH_MOE_DISPATCH_COMBINE
#include "moe_dispatch_combine/host.h"
#endif

#ifdef MOJO_NATIVE_WITH_MOE_SCATTER
#include "moe_scatter/host.h"
#endif

#ifdef MOJO_NATIVE_WITH_DSA
#include "dsa/host.h"
#endif

#ifdef MOJO_NATIVE_WITH_SQRT_SOFTPLUS
#include "sqrt_softplus/host.h"
#endif

// The module loads registrations; C++ dispatcher operators enter through torch.ops.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef MOJO_NATIVE_WITH_MOE_DISPATCH_COMBINE
    mojo::native::ep::Bind(m);
#endif
#ifdef MOJO_NATIVE_WITH_DENSE_GEMM
    mojo::native::RegisterDenseGemm(m);
#endif
#ifdef MOJO_NATIVE_WITH_MAGI_ATTENTION
    m.def("magi_attention_cube_cores", &mojo::native::a5::MagiAttentionCubeCores);
    m.def("magi_attention_forward", &mojo::native::a5::MagiAttentionForward);
    m.def("magi_attention_forward_dropout", &mojo::native::a5::MagiAttentionForwardDropout);
    m.def("magi_attention_backward", &mojo::native::a5::MagiAttentionBackward);
    m.def("magi_attention_backward_dropout", &mojo::native::a5::MagiAttentionBackwardDropout);
#endif
}

TORCH_LIBRARY(mojo_native_a5, m) {
#ifdef MOJO_NATIVE_WITH_TOPK
    m.def("topk_forward(Tensor input, int k, Tensor? end, bool sorted_index, Tensor? output_idx, "
          "Tensor? output_idx_offset, int idx_fill, float value_fill, bool return_value, "
          "bool abort_when_nan_found) -> (Tensor?, Tensor)",
          &mojo::native::a5::TopKForward);
#endif
#ifdef MOJO_NATIVE_WITH_LIGHTNING_INDEXER
    m.def("lightning_indexer_forward(Tensor query, Tensor query_scale, Tensor key, Tensor key_scale) -> Tensor",
          &mojo::native::a5::LightningIndexerForward);
#endif
    mojo::native::RegisterSwa(m);
#ifdef MOJO_NATIVE_WITH_VWN
    using namespace mojo::native::vwn;
    m.def("vwn_width_infer(Tensor h, Tensor weight, Tensor fn, Tensor dynamic, Tensor statics, "
          "float eps, float? factor, float min_value, float max_value, bool rtz=True) "
          "-> (Tensor, Tensor)",
          &vwn_width_connection_infer_npu);
    m.def("vwn_width_fwd(Tensor h, Tensor weight, Tensor fn, Tensor dynamic, Tensor statics, "
          "float eps, float? factor, float min_value, float max_value, bool rtz=True) "
          "-> (Tensor, Tensor, Tensor, Tensor)",
          &vwn_width_connection_train_npu);
    m.def("vwn_width_bwd_partials(Tensor h, Tensor weight, Tensor fn, Tensor dynamic, Tensor statics, "
          "Tensor acc, Tensor invvar, Tensor u, Tensor v, Tensor? residual, float? factor, "
          "float min_value, float max_value, int workspace_blocks, ScalarType? grad_h_dtype=None, "
          "Tensor? sr_seed=None, bool rtz=True) "
          "-> (Tensor, Tensor, Tensor, Tensor)",
          &vwn_width_connection_backward_partials_npu);
    m.def("vwn_depth_fwd(Tensor h, Tensor ho, Tensor gates, Tensor? weight, float eps, "
          "bool output_fp32=False, Tensor? sr_seed=None, bool rtz=True) -> (Tensor, Tensor)",
          &vwn_depth_connection_train_npu);
    m.def("vwn_depth_infer(Tensor h, Tensor ho, Tensor gates, Tensor? weight, float eps, "
          "bool rtz=True) -> Tensor",
          &vwn_depth_connection_infer_npu);
    m.def("vwn_depth_bwd_partials(Tensor h, Tensor ho, Tensor gates, Tensor dy, Tensor? weight, "
          "Tensor? invvar, Tensor? clip_mask, float clip, ScalarType? grad_h_dtype, int workspace_blocks, "
          "bool rtz=True) "
          "-> (Tensor, Tensor, Tensor, Tensor)",
          &vwn_depth_connection_backward_partials_npu);
#endif
#ifdef MOJO_NATIVE_WITH_MOE_SCATTER
    m.def("scatter_forward(Tensor input, Tensor? logits, Tensor offsets, int output_rows, bool zero_unused=True) "
          "-> Tensor",
          &mojo::native::a5::ScatterForward);
    m.def("scatter_backward(Tensor input, Tensor? logits, Tensor offsets) -> Tensor",
          &mojo::native::a5::ScatterBackward);
#endif
#ifdef MOJO_NATIVE_WITH_DSA
    m.def("dsa_select_b1(Tensor q_idx, Tensor k_idx, Tensor cu_k, Tensor kpos, Tensor doc_of_q, "
          "int max_k, int top_k, int candidate_k, int num_sink, int num_local, int storage_k, "
          "float idx_scale) -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
          &mojo::native::a5::DsaLmSelectB1);
    m.def("dsa_extra_gate(Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse, Tensor delta, "
          "Tensor cand_sorted, Tensor logw, Tensor extra_pos, Tensor extra_cnt, Tensor cu_k, Tensor doc_of_q, "
          "float scale) -> (Tensor, Tensor, Tensor)",
          &mojo::native::a5::DsaLmExtraGate);
    m.def("dsa_attn_dkdv(Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse, Tensor delta, "
          "Tensor cu_k, Tensor active_slots, Tensor st, Tensor cnt, Tensor csr_q, Tensor csr_mask, "
          "int n_kb_per_seq, float scale) -> (Tensor, Tensor)",
          &mojo::native::a5::DsaLmAttnDkDv);
    m.def("dsa_attn_dq(Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse, Tensor delta, "
          "Tensor hard_idx, Tensor hard_valid, Tensor cu_k, Tensor doc_of_q, float scale) "
          "-> (Tensor, Tensor, Tensor)",
          &mojo::native::a5::DsaLmAttnDq);
    m.def("dsa_attn_fwd(Tensor q, Tensor k, Tensor v, Tensor hard_idx, Tensor hard_valid, "
          "Tensor cu_k, Tensor doc_of_q, float scale) -> (Tensor, Tensor)",
          &mojo::native::a5::DsaLmAttnFwd);
    m.def("dsa_router_prepare(Tensor q_idx, Tensor k_idx, Tensor cand_sorted, Tensor cand_valid, "
          "Tensor hard_valid, Tensor cu_k, Tensor kpos, Tensor doc_of_q, int cand_k, int num_sink, "
          "int num_local, float idx_scale, float inv_temp) -> (Tensor, Tensor)",
          &mojo::native::a5::DsaLmRouterPrepare);
    m.def("dsa_router_scores(Tensor q_idx, Tensor k_idx, Tensor cand_sorted, Tensor cand_valid, "
          "Tensor cu_k, Tensor doc_of_q, float idx_scale) -> Tensor",
          &mojo::native::a5::DsaLmRouterScores);
    m.def("dsa_router_dq2(Tensor q_idx, Tensor k_idx, Tensor cand_sorted, Tensor cand_valid, "
          "Tensor ds_cand, Tensor cu_k, Tensor doc_of_q, float idx_scale) -> Tensor",
          &mojo::native::a5::DsaLmRouterDq2);
    m.def("dsa_router_dk2(Tensor q_idx, Tensor k_idx, Tensor csr_ds, Tensor act_k, Tensor st, "
          "Tensor cnt, Tensor csr_q, float idx_scale) -> Tensor",
          &mojo::native::a5::DsaLmRouterDk2);
    m.def("dsa_compute_delta(Tensor out, Tensor dout, Tensor? dlse) -> Tensor",
          &mojo::native::a5::DsaLmComputeDelta);
    m.def("dsa_compact_extra(Tensor flags, Tensor cand_valid, Tensor cand_sorted, Tensor logw, int e_cap) "
          "-> (Tensor, Tensor, Tensor)",
          &mojo::native::a5::DsaLmCompactExtra);
    m.def("dsa_finish_delta_pack_edges(Tensor extra_a, Tensor extra_shift, Tensor extra_logm, "
          "Tensor hard_gate, Tensor hard_mass, Tensor flags, Tensor cand_valid, Tensor hard_valid, "
          "Tensor logw, Tensor sumw, Tensor cand_sorted, Tensor cu_k, Tensor kpos, Tensor doc_of_q, "
          "float inv_temp) -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
          &mojo::native::a5::DsaLmFinishDeltaPackEdges);
    m.def("dsa_pack_kblk16(Tensor hard_idx, Tensor hard_valid, Tensor cu_k, Tensor kpos, "
          "Tensor doc_of_q, int n_kb_per_seq, int n_slots) -> (Tensor, Tensor, Tensor, Tensor)",
          &mojo::native::a5::DsaLmPackKblk16);
#endif
#ifdef MOJO_NATIVE_WITH_SQRT_SOFTPLUS
    m.def("sqrt_softplus_forward(Tensor x) -> Tensor", &mojo::native::sqrt_softplus_forward);
    m.def("sqrt_softplus_backward(Tensor grad_output, Tensor x, Tensor output) -> Tensor",
          &mojo::native::sqrt_softplus_backward);
#endif
}
