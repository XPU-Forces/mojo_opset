# Operator support

Implementations by architecture; `—` means no enabled accelerator implementation.
All functions also support `torch`. See function docstrings for
supported shapes, dtypes and options.

| Function | `npu.a2` | `npu.a5` |
| --- | --- | --- |
| `apply_penalties_temperature` | triton | triton |
| `causal_conv1d` | triton | triton |
| `causal_conv1d_update_state_infer` | triton | triton |
| `combine_topk_swa_indices` | triton | triton |
| `dequant` | triton | triton |
| `dequant_swiglu_quant` | torch_npu | torch_npu |
| `diffusion_attention` | triton | triton |
| `dynamic_quant` | triton, torch_npu | triton, torch_npu |
| `embedding_nf4_dequant` | triton | triton |
| `fill_short_context_topk` | triton | triton |
| `flash_attention` | triton, torch_npu, native | triton, torch_npu |
| `flash_attention_infer` | triton | triton |
| `flex_attention` | triton | triton |
| `flex_attention_v2` | triton | triton |
| `flex_attention_v2_fwd` | triton | triton |
| `flex_attention_v2_bwd` | triton | triton |
| `gelu` | triton, torch_npu | triton, torch_npu |
| `gemm`, `mxfp8_dequant_gemm`, `mxfp4_gemm` | — | native, tla |
| `group_gemm` | triton, torch_npu, native | triton, torch_npu |
| `group_gemm_wgrad` | triton, torch_npu, native | triton, torch_npu |
| `group_rms_norm_infer` | triton, torch_npu | triton, torch_npu |
| `hc_collapse` | triton | triton |
| `indexed_gate_infer` | triton | triton |
| `indexer` | triton components | triton components |
| `indexer_k_norm_rope_store` | — | triton |
| `join_prob_reject_sampling` | triton | triton |
| `layer_norm_gated` | triton | triton |
| `layer_norm_infer` | triton | triton |
| `layer_norm_quant` | torch_npu | torch_npu |
| `lightning_indexer` | triton | triton |
| `mhc_post` | triton | triton |
| `moe_dynamic_quant` | triton, torch_npu | triton, torch_npu |
| `moe_finalize_routing` | triton | triton |
| `multimodal_rope_infer` | triton | triton |
| `n_gram_decode` | triton | triton |
| `n_gram_prefill` | triton | triton |
| `native_swa_infer` | — | native |
| `over_encoding_decode` | triton | triton |
| `paged_decode_gqa_infer` | triton, torch_npu | triton, torch_npu |
| `paged_decode_swa_infer` | triton, torch_npu | triton, torch_npu |
| `paged_prefill_gqa_infer` | triton, torch_npu | triton, torch_npu |
| `paged_prefill_swa_infer` | triton, torch_npu | triton, torch_npu |
| `prefill_gqa_infer` | torch_npu | torch_npu |
| `qk_norm_rope` | triton, torch_npu | triton, torch_npu |
| `qk_norm_rope_infer` | triton, torch_npu | triton, torch_npu |
| `quant_batch_gemm_reduce_sum` | — | — |
| `quant_gemm` | triton, torch_npu | triton, torch_npu |
| `reject_sampling` | triton | triton |
| `residual_add_layer_norm_infer` | triton | triton |
| `residual_add_layer_norm_quant` | torch_npu | torch_npu |
| `residual_add_rms_norm_infer` | triton, torch_npu | triton, torch_npu |
| `residual_add_rms_norm_quant` | torch_npu | torch_npu |
| `rms_norm` | triton | triton |
| `rms_norm_indexed_scale_shift` | triton | triton |
| `rms_norm_infer` | triton, torch_npu | triton, torch_npu |
| `rms_norm_quant` | torch_npu | torch_npu |
| `rope` | triton, native | triton |
| `rope_cos_sin` | triton | triton |
| `rope_infer` | triton, torch_npu | triton, torch_npu |
| `rope_quant_insert` | triton | triton |
| `rotate_activation` | torch | torch |
| `sdpa_infer` | triton | triton |
| `silu` | triton, torch_npu | triton, torch_npu |
| `situ_and_mul` | triton | triton |
| `static_quant` | triton | triton |
| `store_lowrank` | triton | triton |
| `store_paged_kv_cache` | triton | triton |
| `swa` | triton, torch_npu | triton, torch_npu, native, tla |
| `swa_infer` | triton | triton, native |
| `swiglu` | triton, torch_npu, native | triton, torch_npu |
| `top_k_sampling` | triton | triton |
| `topk_infer` | — | native, tla |
| `top_p_filter` | triton | triton |
| `top_p_sampling` | triton | triton |
| `varlen_fa_infer` | native | — |
| `vision_pos_embed_interp` | triton | triton |
| `vision_pos_embed_interp_batch` | triton | triton |
| `vision_rope_2d_infer` | triton, torch_npu | triton, torch_npu |
| `vision_rope_cos_sin_2d` | triton | triton |

On 950PR, select `implementation="tla"` with Triton Ascend supporting TLA sorting, MX and pipeline APIs.
The provider covers contiguous NT GEMM with BF16 output, dense NaN-free TopK, and causal BF16 SWA
with head dimension 128 and four global keys. SWA reads packed offsets on cache misses and cannot
be captured in an NPU graph.
