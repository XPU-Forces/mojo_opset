# mojo_opset Operator Accuracy Testing Specification

This specification applies to inference and training operators in `mojo_opset`. Pure integer data-movement and routing operators require exact equality; sampling operators are validated separately via fixed-seed replay or statistical distribution checks.

---

## 1. Dual-Reference Model

Evaluate three outputs on the same input:

| Role | Device | Precision | Purpose |
| :--- | :--- | :--- | :--- |
| **`y` (candidate)** | Accelerator | Operator input/output dtypes | Forward outputs and backward gradients from the kernel under test |
| **`b` (same-precision ref)** | CPU | Same as `y` | Runs the CPU reference to measure inherent rounding and reduction noise for the input |
| **`g` (high-precision ref)** | CPU | `FP8 / BF16 / FP16` $\rightarrow$ `float32`<br>`float32 / float64` $\rightarrow$ `float64` | Higher-precision CPU reference serving as the shared ground truth for `y` and `b` |

CPU references must match the operator's numerical definition:
- **GEMM precision**: Low-precision matmuls in `b` quantize operands to the target low-precision dtype, accumulate in `float32`, and round back; TF32 / HF32 paths match operand pre-rounding (`RTZ` vs `RNE`).
- **Fusion & reductions**: Match residual and multi-branch rounding boundaries; accumulate statistics (`mean / rstd`, online Softmax statistics) and cross-head/chunk gradients in `float32` (`float64` in `g` for `float32` ops) before casting.
- **PRNG**: Fix PRNG algorithms and seed protocols for Dropout and stochastic rounding so identical seeds produce identical results.

---

## 2. Error Metrics and Two-Tier Thresholds

### 2.1 Single-End Errors and Relative Ratio Bounds

Let `N` be the number of finite elements and `tau = atol + rtol * abs(g)` be the per-element base tolerance (with differences evaluated in `float64`):

- **Single-end errors**: `peak(u) = max(abs(u - g) / tau)`, `rmse(u) = sqrt(mean((u - g) ** 2))`, `bias(u) = abs(mean(u - g))`
- **Relative ratios (all three must hold simultaneously)**:
  - **Peak ratio**: `r_peak = peak(y) / max(peak(b), p0 / k_max) <= k_max`
  - **RMSE ratio**: `r_rmse = rmse(y) / max(rmse(b), rmse_floor / k_rmse) <= k_rmse`
  - **Bias ratio**: `r_bias = bias(y) / max(bias(b), bias_floor / k_bias) <= k_bias`
  - With floors `rmse_floor = max(rms(tau) / sqrt(N), 0.20 * rms(tau))` and `bias_floor = max(rms(tau) / N, 4 * rmse_floor / sqrt(N), 0.05 * rms(tau))` (simplifying to `0.20 * rms(tau)` and `0.05 * rms(tau)` on standard tensor sizes).

### 2.2 Base Tolerances and Tier Parameters

| Compute Dtype | **FLOAT64** | **FLOAT32** | **HiFLOAT32 / TF32** | **FLOAT16** | **BFLOAT16** | **FLOAT8 E4M3** | **FLOAT8 E5M2** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rtol` / `atol`** | `1e-7` / `1e-9` | `1e-4` / `1e-4` | `1e-3` / `1e-3` | `1e-3` / `1e-3` | `1e-2` / `1e-2` | `1.25e-1` / `1.25e-1` | `2.5e-1` / `2.5e-1` |

| Tier | `k_max` | `p0` | `k_rmse` | `k_bias` | Applicable Scope |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Tier 1** | `2.5` | `1.8` | `2.0` | `5.0` | Repository default |
| **Tier 2** | `4.5` | `2.5` | `3.5` | `5.0` | Complex operators with inherent rescaling or chained error amplification |

- **Tier selection**: Use `Tier 1` by default; `Tier 2` may be specified for complex operators once reference alignment is verified; failing `Tier 2` fails accuracy validation.
- **Quantization & special values**: Deterministic quantized integers allow $\le 1\text{ LSB}$ ($\le 2\text{ LSB}$ for fused residual Norm quant), with `Tier 1` on `scale` and dequantized values; outputs must contain no unexpected `NaN` and match reference `±inf` signs.

---

## 3. Training Operator Requirements

1. **Joint forward/backward checks**: Validate forward outputs, input gradients, and parameter gradients together; when saved statistics amplify backward drift, add isolated backward checks sharing identical saved states.
2. **Deterministic execution**: Repeated forward/backward runs under identical inputs and seeds must produce identical outputs and gradients.
3. **`autocast` and `torch.compile`**: Internal high-precision accumulations and explicit `output_dtype` must not downgrade under `torch.autocast`; compilable operators must match eager accuracy, `dtype`, and `stride` under `fullgraph=True`.

---

## 4. Test Coverage Requirements

1. **Shapes, layouts, and options**: Cover representative model shapes, unaligned tile tails (`tile_size ± 1`), variable-length & empty groups, empty and minimal shapes, non-contiguous views, and key option boundaries without redundant combinations.
2. **Input distributions**: Use normal or uniform inputs spanning non-zero means and varied scales rather than solely zero-mean unit-variance inputs; add large-mean low-variance cases for Norm / Softmax ops and magnitude-disparate cases for residual-add fusions.

---

## 5. Implementation Notes

1. **Test environment**: Enable deterministic algorithms, fix RNG seeds, and disable implicit reduced-precision flags (`allow_hf32 = False`, `allow_tf32 = False`).
2. **Upcast before reference calls**: Upcast inputs before calling the reference when constructing `g`, rather than casting low-precision outputs afterward.
3. **CPU GEMM execution**: After quantizing operands to the contract dtype, promote via `torch.promote_types(x.dtype, torch.float32)` for BLAS execution before rounding back, preserving both x86/ARM speed and `float64` high-precision reference accuracy.
4. **Mixed-precision tolerances**: Select base tolerances from the narrowest floating-point precision in the compute path.
5. **Chunked long-sequence references**: Compute Attention CPU references in query chunks to avoid materializing full sequence-by-sequence matrices.
