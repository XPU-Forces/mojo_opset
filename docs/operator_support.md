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

## A5 TLA SWA

Select `functions.swa(..., implementation="tla")` on A5 with a Triton Ascend
build providing `triton.language.extra.tla`. Defaults are unchanged.

- Use contiguous BF16 TND inputs with head dimension 128 and matching query and
  KV lengths. Both GQA head orders are supported. Cumulative lengths must be
  1D int32 tensors on the same NPU, starting at zero and ending at the token
  count. Empty sequences and unequal sequence lengths within a batch are allowed.
- Set `is_causal=True`, `global_window_size=4`, an explicit nonnegative local
  radius below 2³⁰ and the default scale. Padded per-launch offsets must fit in
  signed int32. Dropout, softcap, FP32 output caching, LSE output and cached KV
  prefixes are unsupported.
- On a metadata cache miss the provider reads the offsets on the host. Reuse
  the same tensors across layers and use versioned PyTorch writes for updates.
  Inference tensors are checked on every call. NPU graph replay is unsupported.
  For `torch.compile`, preload `swa` with the same implementation first.
- The fast backward uses FP32 atomic adds. With deterministic algorithms
  enabled, each KV head has a single writer or a fixed sequence of segment
  writers for radius 1023. Segment boundaries and global keys use private
  FP32 gradient storage and are reduced in a fixed order.

## A5 TLA inference

Use `implementation="tla"` explicitly on 950PR. The TLA backend is optional.
Preload the selected operator before tracing. The bindings reject unsupported
layouts or options without switching providers.

- `gemm`, `mxfp8_dequant_gemm` and `mxfp4_gemm` use contiguous logical
  [M,K] and [N,K] operands, BF16 output and no bias, residual or alpha.
  The tuned (M,N,K) shapes are (256,256,256), (1024,1024,1024),
  (32,4096,4096) and (4096,4096,4096). Use recipe (1,1,32), contiguous
  FP32 powers of two or a transposed contiguous int16 matrix of E8M0 pairs.
  Only the mixed weight expansion and FP32 weight scale conversion are cached. Update
  weights through versioned writes, never through `.data`. Graph capture,
  inference tensors and stream changes bypass reuse.
- `topk_infer` requires contiguous, NaN-free rows, 1 ≤ K ≤ N and a signed
  32-bit flat input index. A partial tile must contain at least K entries.
  BF16 supports K ≤ 4096 and int32 indices with optional values and
  ascending indices on merged rows. FP32 supports K ≤ 512, descending
  values and int64 indices. The partial-tile check uses a base width of
  8192 for BF16 and 4096 for FP32. Larger tiles are selected only when
  the final tile can still provide K entries. Row strides must be
  32-byte aligned except for FP32 N ≤ 1024, K ≤ 32. Per-row lengths,
  offsets, output buffers and NaN sentinel handling are unsupported.
  Use a Triton Ascend build with `tla.simd.chistv2`, `tla.vbs32`,
  `tla.sort_pairs` and `tla.LoadL2CachePolicy`. Batch sizes share compiled
  kernels within each schedule. Changing N, K or layout can trigger compilation.
  Large FP32 rows may use a sampled cutoff. All columns are scanned and
  rows with too few candidates or a buffer overflow are recomputed exactly
  on device. Candidate buffers and flags are private to each invocation.
