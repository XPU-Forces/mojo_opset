#pragma once
#include <ATen/ATen.h>
#include <optional>
#include <tuple>
namespace mojo::native::a2 {
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>>
SwigluBackward(const at::Tensor &grad, const at::Tensor &a, const at::Tensor &b,
               const std::optional<at::Tensor> &scales = std::nullopt);
}
