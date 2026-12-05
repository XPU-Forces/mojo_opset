#include <torch/extension.h>
#include <torch/library.h>

#include "../swa/registration.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { (void)m; }

// Keep the public provider independent so it can coexist with the shared lib.
TORCH_LIBRARY_IMPL(mojo_npu_native_a5_950pr, PrivateUse1, m) {
    mojo::native::RegisterSwa(m);
}
