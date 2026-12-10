"""Lazy A5 native wrappers for the migrated DeepGEMM dense kernels."""

import torch

from mojo_opset.kernels._dense_gemm import logical_shape

from ._extension import define
from ._extension import register_lazy

define(
    "dense_gemm(Tensor input, Tensor weight, Tensor? input_scale, Tensor? weight_scale, "
    "bool trans_input, bool trans_weight, ScalarType output_dtype, Tensor? c, float? alpha, "
    "int gran_m, int gran_n, str compiled_dims) -> Tensor"
)


@torch.library.register_fake("mojo_npu_native_a5::dense_gemm")
def _fake(
    input,
    weight,
    input_scale,
    weight_scale,
    trans_input,
    trans_weight,
    output_dtype,
    c,
    alpha,
    gran_m,
    gran_n,
    compiled_dims,
):
    a = input.t() if trans_input else input
    b = weight if trans_weight else weight.t()
    return input.new_empty((logical_shape(a)[0], logical_shape(b)[0]), dtype=output_dtype)


_dense_gemm = register_lazy("dense_gemm")

gemm_fwd = _dense_gemm
mxfp8_dequant_gemm_fwd = _dense_gemm
mxfp4_gemm_fwd = _dense_gemm
