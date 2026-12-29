# A5 TopK inference

This operator provides DeepSelect BF16 TopK, DeepSelect FP32 TopK, and FP32
rescan TopK through `functions.topk_infer` on 950PR and 950DT. It is
forward-only; A5 defaults to `native`, with `implementation="torch"` selecting
the independent reference.

BF16 supports `[B,N]`, `N < 2**21`, K=1–4096, `sorted=False` and int32 indices.
Options include `end`, `output_idx_offset`, `sorted_index`, `return_value=False`
and K>N with padding.

FP32 supports `[B,N]`, `N < 2**21`, K=1–4096, `indices_type` in `{int32, int64}`,
`sorted` (descending by value, requires `return_value=True`) or `sorted_index`
(ascending by index, mutually exclusive with `sorted`), `end`,
`output_idx_offset`, `return_value=False`, and K>N with padding:

- Small-axis FP32 (`N=1–1024`, `K=1–min(N,32)`, `sorted=True`, `int64` indices,
  `return_value=True`, without `end`, offsets, or `sorted_index`) dispatches to
  the specialized warp-rescan kernel (`topk_rescan_fp32.asc`). Input row strides
  need not be aligned, and ties choose the smaller original index.
- All other FP32 requests (including large-vocabulary TopK such as `V ~ 155k`)
  dispatch to the DeepSelect FP32 kernel (`deepselect_fp32.asc`). Input row
  strides must be 32-byte aligned (multiple of 8 FP32 elements). Ties are not
  guaranteed to break by smaller original index; selected value multisets,
  `(value, index)` pairing, and descending order (`sorted=True`) are exact.

Inputs require ND storage and a contiguous last dimension. All output row
strides must be aligned to 32 bytes; outputs may be noncontiguous.

Build with:

    bash native/build.sh npu_a5 topk

All paths compile ahead of time into `libmojo_topk.so` for the shared A5
`dav-3510` architecture. The small-axis FP32 rescan path queries the vector core
count at runtime; there is no PR/DT-specific launch path. The ASC target uses
C++20 and supports CANN 9.2.x with GCC 12.2 default headers.
Torch/torch-npu/CANN must match the build environment. Inference uses packaged
binaries without a compiler or device headers; release wheels require a complete
`npu_a5 all` provider build.

BF16 and large/general FP32 use threshold filtering and radix selection with
512/1024/4096 capacity tiers (FP32 uses four 8-bit radix passes and optional
descending merge sort or index radix sort). Small-axis FP32 caches each row in a
32-lane warp and selects K winners through repeated max/index reductions across
256/512/640/1024 capacity tiers.

Functional calls (`output_idx=None`) support fake tensors, forward fullgraph
tracing and NPU Graph capture/replay. Import and fake execution do not load the
native library. Warm dispatch, the library and Dynamo before capture; shapes,
dtypes, strides, K, options and buffer addresses stay fixed during replay.
Preallocated `output_idx` is eager-only. No backward is registered.

NaNs in the valid range abort native execution by default. Setting
`abort_when_nan_found=False` writes index sentinel `0x3f3f3f3f` for the affected
row; its values are unspecified.
