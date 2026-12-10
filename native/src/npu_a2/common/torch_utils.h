#pragma once
#include "common/npu.h"
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <algorithm>
#include <c10/core/DeviceGuard.h>
#include <cstdint>
#include <memory>
#include <optional>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <utility>

namespace mojo::native::a2 {
struct CoreCounts {
  uint32_t cube, vector;
};
inline CoreCounts core_counts(c10::DeviceIndex device) {
  thread_local c10::DeviceIndex cached_device = -1;
  thread_local CoreCounts counts{};
  if (cached_device != device) {
    int64_t cube = 0, vector = 0;
    CheckAcl(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_CUBE_CORE_NUM, &cube), "query cube cores");
    CheckAcl(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector), "query vector cores");
    TORCH_CHECK(cube > 0 && vector > 0, "invalid A2 core counts");
    counts = {static_cast<uint32_t>(cube), static_cast<uint32_t>(vector)};
    cached_device = device;
  }
  return counts;
}
inline void tensor(const at::Tensor &value, const char *name) {
  TORCH_CHECK(value.defined() && is_npu(value), name, " must be an NPU tensor");
  TORCH_CHECK(value.is_contiguous(), name, " must be contiguous");
}
using mojo::native::SharedStorageList;
using mojo::native::StorageList;
using mojo::native::append_storage;
using mojo::native::retain_storages;
using mojo::native::share_storages;
using mojo::native::submit;
} // namespace mojo::native::a2
