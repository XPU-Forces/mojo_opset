#pragma once

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mojo::native {

inline bool is_npu(const at::Tensor &tensor) {
  return tensor.is_privateuseone();
}

inline bool is_npu(const c10::Device &device) {
  return device.type() == c10::DeviceType::PrivateUse1;
}

inline c10::Device npu_device(c10::DeviceIndex index = -1) {
  return c10::Device(c10::DeviceType::PrivateUse1, index);
}

inline void CheckAcl(aclError ret, const char *what) {
  if (ret == ACL_ERROR_NONE) {
    return;
  }
  const char *recent = aclGetRecentErrMsg();
  std::string message = std::string(what) + " failed: " + std::to_string(static_cast<int>(ret));
  if (recent && recent[0]) {
    message += ", recent acl error: ";
    message += recent;
  }
  throw std::runtime_error(message);
}

template <class Launch>
inline void submit(const char *name, Launch &&launch) {
  // Captured tensors/storages stay alive until the handler enqueues device work.
  // Legacy OpCommand::SetCustomHandler().Run() left completed handlers in the
  // 4096-slot ring buffer until that slot wrapped around, which previously
  // required manual payload->reset() inside the callback. OpCommand::RunOpApiV2
  // fixes this by moving the completed handler out of the ring buffer into
  // ReleaseQueue for immediate destruction on release_thread, so manual reset
  // is no longer needed.
  at_npu::native::OpCommand::RunOpApiV2(
      name, [launch = std::forward<Launch>(launch)]() mutable -> int {
        launch();
        return ACL_SUCCESS;
      });
}

// Callers validate that cumulative lengths are contiguous int32 tensors.
inline std::vector<int64_t> ReadCuLens(const at::Tensor &cu_lens) {
  auto cu_cpu = cu_lens.to(at::kCPU).contiguous();
  const auto *data = cu_cpu.data_ptr<int32_t>();
  std::vector<int64_t> result(cu_cpu.numel());
  for (int64_t i = 0; i < cu_cpu.numel(); ++i) {
    result[i] = data[i];
  }
  return result;
}

}  // namespace mojo::native
