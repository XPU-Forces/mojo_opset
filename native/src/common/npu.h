#pragma once

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/util/SmallVector.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace mojo::native {

using StorageList = c10::SmallVector<c10::Storage, 32>;
using SharedStorageList = std::shared_ptr<const StorageList>;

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

inline void append_storage(StorageList &storages, const at::Tensor &tensor) {
  if (tensor.defined() && tensor.has_storage()) {
    storages.push_back(tensor.storage());
  }
}

inline void append_storage(StorageList &storages, const std::optional<at::Tensor> &tensor) {
  if (tensor.has_value()) {
    append_storage(storages, *tensor);
  }
}

inline void append_storage(StorageList &storages, const c10::Storage &storage) {
  if (storage.unsafeGetStorageImpl() != nullptr) {
    storages.push_back(storage);
  }
}

inline StorageList retain_storages(std::initializer_list<const at::Tensor *> tensors) {
  StorageList storages;
  storages.reserve(tensors.size());
  for (const at::Tensor *tensor : tensors) {
    if (tensor != nullptr) {
      append_storage(storages, *tensor);
    }
  }
  return storages;
}

inline SharedStorageList share_storages(StorageList storages) {
  return std::make_shared<const StorageList>(std::move(storages));
}

inline SharedStorageList share_storages(std::initializer_list<const at::Tensor *> tensors) {
  return share_storages(retain_storages(tensors));
}

namespace detail {

enum class SubmitMode {
  kRunOpApiV2 = 0,
  kCustomHandler = 1,
  kSync = 2,
};

inline SubmitMode submit_mode() {
  static const SubmitMode mode = []() {
    const char *env = std::getenv("MOJO_NATIVE_SUBMIT_MODE");
    if (env == nullptr || env[0] == '\0') {
      return SubmitMode::kRunOpApiV2;
    }
    if (std::strcmp(env, "custom_handler") == 0) {
      return SubmitMode::kCustomHandler;
    }
    if (std::strcmp(env, "sync") == 0) {
      return SubmitMode::kSync;
    }
    return SubmitMode::kRunOpApiV2;
  }();
  return mode;
}

inline bool check_acl_error_enabled() {
  static const bool enabled = []() {
    const char *env = std::getenv("MOJO_NATIVE_CHECK_ACL_ERROR");
    if (env == nullptr || env[0] == '\0') {
      return true;
    }
    return !(env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

inline void ensure_acl_device(c10::DeviceIndex device_index) {
  if (device_index < 0) {
    return;
  }
  const int32_t target = static_cast<int32_t>(device_index);
  // OpCommand::RunOpApiV2's ExecFuncOpApi does not call aclrtSetDevice on
  // ACL_THREAD before invoking the functor. Bind once per thread and re-check
  // via TLS aclrtGetDevice so multi-device single-process runs stay correct.
  thread_local bool thread_bound = false;
  if (!thread_bound) {
    CheckAcl(aclrtSetDevice(target), "aclrtSetDevice in task queue");
    thread_bound = true;
    return;
  }
  int32_t current = -1;
  if (aclrtGetDevice(&current) != ACL_ERROR_NONE || current != target) {
    CheckAcl(aclrtSetDevice(target), "aclrtSetDevice in task queue");
  }
}

inline aclError peek_acl_error_if_enabled() {
  if (!check_acl_error_enabled()) {
    return ACL_ERROR_NONE;
  }
  // Read-only peek so we never mutate or clear ACL_THREAD's thread-local error
  // state shared with aclnn / OpExecCache.
  return aclrtPeekAtLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL);
}

inline void maybe_check_acl_error(const char *name, aclError pre_err) {
  if (!check_acl_error_enabled()) {
    return;
  }
  // Compare post-launch vs pre-launch peeked status so a pre-existing sticky
  // error left by an upstream aclnn op is not misattributed to `name`.
  const aclError post_err = aclrtPeekAtLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL);
  if (post_err != ACL_ERROR_NONE && post_err != pre_err) {
    CheckAcl(post_err, name);
  }
}

template <class StorageHolder, class Launch>
inline void submit_impl(
    const char *name,
    c10::DeviceIndex device_index,
    StorageHolder storages,
    Launch &&launch) {
  using LaunchT = std::decay_t<Launch>;
  struct Payload {
    StorageHolder storages;
    mutable LaunchT launch;
  };
  const auto mode = submit_mode();
  if (mode == SubmitMode::kSync) {
    (void)c10_npu::getCurrentNPUStream(device_index).stream(true);
    ensure_acl_device(device_index);
    const aclError pre_err = peek_acl_error_if_enabled();
    launch();
    maybe_check_acl_error(name, pre_err);
    return;
  }

  if (mode == SubmitMode::kCustomHandler) {
    auto holder = std::make_shared<std::optional<Payload>>(
        std::in_place, Payload{std::move(storages), std::forward<Launch>(launch)});
    auto runner = [holder = std::move(holder), device_index, name]() -> int {
      struct ResetGuard {
        std::optional<Payload> *payload;
        ~ResetGuard() { payload->reset(); }
      } reset_guard{holder.get()};
      ensure_acl_device(device_index);
      const aclError pre_err = peek_acl_error_if_enabled();
      (*holder)->launch();
      maybe_check_acl_error(name, pre_err);
      return ACL_SUCCESS;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name(name).SetCustomHandler(std::move(runner)).Run();
    return;
  }

  Payload payload{std::move(storages), std::forward<Launch>(launch)};
  at_npu::native::OpCommand::RunOpApiV2(
      name, [payload = std::move(payload), device_index, name]() -> int {
        ensure_acl_device(device_index);
        const aclError pre_err = peek_acl_error_if_enabled();
        payload.launch();
        maybe_check_acl_error(name, pre_err);
        return ACL_SUCCESS;
      });
}

}  // namespace detail

// Unified single-stream native kernel submission to torch_npu's async task queue.
//
// All A2 and A5 single-stream compute operators must follow these invariants:
//   1. Extract all raw data_ptr() pointers on the submitting thread before
//      calling submit() (protects against FSDP untyped_storage().resize_(0)).
//   2. Pass participating buffer lifetimes ONLY via `storages` (c10::Storage
//      handles — pure C++, no TensorImpl / AutogradMeta / PyObjectSlot) and
//      NEVER capture at::Tensor objects inside `launch`.
//   3. Keep `launch` bounded to a single kernel (or small fixed launch pair);
//      split per-head / per-chunk loops outside submit().
//   4. Under default `OpCommand::RunOpApiV2`, do not destroy `storages` inside
//      `execF` on ACL_THREAD before the main task-queue read_idx advances.
//      torch_npu's `releaseF` immediately swaps the completed functor out of the
//      4096-entry main queue into `ReleaseQueue` and destroys `storages` on
//      `release_thread` after `read_idx` advances. Because `c10::Storage` is
//      pure C++, `release_thread` destruction is GIL-free, returns freed
//      blocks to the same-stream freelist within microseconds, and prevents
//      ACL_THREAD self-deadlock when freeing the last storage reference
//      enqueues `record_stream` events onto a full queue or synchronizes the
//      device under `PYTORCH_NO_NPU_MEMORY_CACHING=1`.
//   5. Hot-path <<<>>> wrappers must not call aclrtGetLastError(ACL_RT_THREAD_LEVEL),
//      which mutates ACL_THREAD TLS error state shared with aclnn / OpExecCache.
//      submit() performs read-only pre/post-launch aclrtPeekAtLastError checks by
//      default (set MOJO_NATIVE_CHECK_ACL_ERROR=0 to disable).
template <class Launch>
inline void submit(
    const char *name,
    c10::DeviceIndex device_index,
    StorageList storages,
    Launch &&launch) {
  detail::submit_impl(name, device_index, std::move(storages), std::forward<Launch>(launch));
}

// Overload for multi-launch loops (e.g. per-head / per-chunk) sharing one
// immutable StorageList without copying per-tensor Storage refcounts each turn.
template <class Launch>
inline void submit(
    const char *name,
    c10::DeviceIndex device_index,
    SharedStorageList storages,
    Launch &&launch) {
  detail::submit_impl(name, device_index, std::move(storages), std::forward<Launch>(launch));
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
