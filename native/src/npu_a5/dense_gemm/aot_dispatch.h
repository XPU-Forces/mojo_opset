#pragma once
#include <acl/acl_rt.h>
#include "common/npu.h"
#include "host/config.h"
namespace deep_gemm {
void launch_aot_gemm(const GemmDesc& desc, int kind, c10::DeviceIndex device_index,
                     aclrtStream stream, mojo::native::StorageList storages = {});
}
