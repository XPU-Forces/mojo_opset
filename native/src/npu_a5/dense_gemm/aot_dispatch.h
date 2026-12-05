#pragma once
#include <acl/acl_rt.h>
#include <array>
#include <c10/core/Storage.h>
#include "host/config.h"
namespace deep_gemm {
void launch_aot_gemm(const GemmDesc& desc, int kind, aclrtStream stream,
                     std::array<c10::Storage, 6> keep = {});
}
