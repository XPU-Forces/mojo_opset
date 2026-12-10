#pragma once
#include <ATen/ATen.h>
#include <tuple>
namespace mojo::native::a2 {
std::tuple<at::Tensor, at::Tensor> RopeBackward(const at::Tensor &q, const at::Tensor &k,
                                                const at::Tensor &cos, const at::Tensor &sin,
                                                int64_t unsqueeze_dim);
}
