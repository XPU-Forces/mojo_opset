#pragma once
#include "torch_utils.h"
#include <climits>
#include <map>
#include <mutex>
#include <utility>
namespace mojo::native::a2 {
inline at::Tensor fa_causal_mask(bool causal, const at::Tensor &q) {
  if (!causal) {
    return q.new_empty({0}, q.options().dtype(at::kBool));
  }
  const auto ns = c10_npu::getCurrentNPUStream(q.get_device());
  const std::pair<c10::DeviceIndex, c10::StreamId> key{q.get_device(), ns.id()};
  static std::mutex mutex;
  static std::map<std::pair<c10::DeviceIndex, c10::StreamId>, at::Tensor> masks;
  std::lock_guard<std::mutex> lock(mutex);
  if (auto it = masks.find(key); it != masks.end()) {
    return it->second;
  }
  auto mask = at::ones({2048, 2048}, q.options().dtype(at::kBool)).triu_(1);
  masks.emplace(key, mask);
  return mask;
}
inline at::Tensor fa_sequence_ends(const at::Tensor &cu) {
  TORCH_CHECK(cu.defined() && !cu.is_conj() && !cu.is_neg(),
              "FA sequence ends requires a defined non-conjugated/non-negated tensor");
  return cu.slice(0, 1).to(at::kInt).contiguous();
}
inline void validate_fa(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &mask,
                        const at::Tensor &cuq, const at::Tensor &cuk, bool causal) {
  for (const auto &x : {q, k, v, mask, cuq, cuk}) {
    tensor(x, "FA input");
    TORCH_CHECK(x.device() == q.device(), "FA inputs must share a device");
  }
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.sizes() == k.sizes(),
              "FA requires packed q[Tq,Hq,D] and k/v[Tkv,Hkv,D]");
  TORCH_CHECK(q.size(0) > 0 && k.size(0) > 0 && q.size(1) > 0 && k.size(1) > 0 && q.size(1) % k.size(1) == 0,
              "FA requires nonempty inputs and divisible GQA heads");
  TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type() &&
                  (q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kHalf),
              "FA requires matching BF16/FP16 inputs");
  TORCH_CHECK(q.size(2) == k.size(2) && q.size(2) >= 64 && q.size(2) <= 128 && q.size(2) % 16 == 0,
              "FA native supports head_dim 64/80/96/112/128");
  TORCH_CHECK(cuq.dim() == 1 && cuq.numel() > 0 && cuq.sizes() == cuk.sizes() &&
                  cuq.scalar_type() == at::kInt && cuk.scalar_type() == at::kInt,
              "FA native sequence ends must be equally sized nonempty int32 vectors without a leading zero");
  TORCH_CHECK(mask.scalar_type() == at::kBool &&
                  (!causal || (mask.dim() == 2 && mask.size(0) == 2048 && mask.size(1) == 2048)),
              "causal FA requires the packed 2048x2048 bool mask");
  for (auto size : q.sizes())
    TORCH_CHECK(size <= INT_MAX, "FA dimension exceeds int32");
  for (auto size : k.sizes())
    TORCH_CHECK(size <= INT_MAX, "FA dimension exceeds int32");
}
} // namespace mojo::native::a2
