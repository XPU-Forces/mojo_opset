#pragma once

#include <acl/acl.h>
#include "structs.h"

namespace mojo::native::a5 {
aclError LaunchTopK(const TopkSelectArgs& args);
aclError LaunchRescanTopK(const TopkSelectArgs& args, uint32_t cores);
aclError LaunchDeepSelectFp32TopK(const TopkSelectArgs& args, bool out_idx_int64);
}
