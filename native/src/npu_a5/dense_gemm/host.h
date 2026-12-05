#pragma once
#include <ATen/ATen.h>
#include <optional>
#include <string>

namespace mojo::native {
at::Tensor DenseGemm(const at::Tensor& input, const at::Tensor& weight,
                     const std::optional<at::Tensor>& input_scale,
                     const std::optional<at::Tensor>& weight_scale,
                     bool trans_input, bool trans_weight,
                     c10::ScalarType output_dtype,
                     const std::optional<at::Tensor>& c,
                     const std::optional<double>& alpha,
                     int64_t gran_m, int64_t gran_n,
                     const std::string& compiled_dims);
}
