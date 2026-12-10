#pragma once
#include <ATen/ATen.h>
#include <optional>
namespace mojo::native::a2 {
at::Tensor SwigluForward(const at::Tensor &a, const at::Tensor &b,
                         const std::optional<at::Tensor> &scales = std::nullopt);
}
