# Native operators

[中文](README.zh-CN.md)

The main package contains Python/Triton code. Separate provider lib packages
supply native binaries, built under `native/mojo_opset_lib/<provider>/`. C/C++ sources and build recipes live in `native/`.
Here `<provider>` is an architecture or architecture/SKU path, for example
`npu_a2`, private shared `npu_a5`, or public `npu_a5/sku_950pr`.
Public functions dispatch to Python kernel
wrappers, which lazily load the matching extension; users do not import these
extensions directly. A2 and A5 host functions are registered as C++ dispatcher
operators and called through `torch.ops`. The
extension module itself only loads registrations. PyTorch releases the GIL
when entering these C++ operators; host launchers submit kernels to the NPU task
queue via `mojo::native::submit(name, device_index, storages, launch)`,
extracting raw pointers before enqueueing and retaining only participating
`c10::Storage` handles (never `at::Tensor`) without redundant `recordStream`
calls.

```text
native/
  CMakeLists.txt          # platform-independent build entry
  build.sh
  cmake/npu.cmake         # NPU toolchain and helpers
  src/                   # C/C++ sources only
    common/npu.h
    npu_a2/              # bindings.cpp + varlen_fa/
    npu_a5/               # shared A5 sources and private provider binding
      sku_950pr/          # public package facade over shared SWA sources
  third_party/catlass/    # pinned public submodule
  mojo_opset_lib/         # package layout and generated binaries
    npu_a2/
    npu_a5/               # private shared A5 package
      sku_950pr/          # public 950PR package
```

## Native operator implementation rules

All NPU native operators must follow these rules so compilation, GIL safety,
stream ordering, allocator reuse, and process teardown stay consistent across A2
and A5:

1. **Compilation and launch (ASC CMake + `<<<...>>>`)**:
   - Build device kernels with `mojo_native_asc_library` (`.asc` sources) and
     `<<<...>>>` launches. Do not add legacy `ascendc_library` targets or
     standalone `bisheng` build scripts.
   - Hot-path `<<<...>>>` launch wrappers must **not** call
     `aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL)`. That call
     clears and mutates `ACL_THREAD`'s thread-local error state shared with
     `aclnn` / `OpExecCache`. Instead, `mojo::native::submit` compares
     read-only `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)` before and after
     `launch()` by default (set `MOJO_NATIVE_CHECK_ACL_ERROR=0` to disable)
     so host-side launch errors are caught without misattributing
     pre-existing sticky upstream errors.
2. **Registration and GIL safety (`TORCH_LIBRARY_IMPL`)**:
   - Register compute operators and any planner/helper that allocates or copies
     NPU tensors via Python `define` / `register_lazy` and C++
     `TORCH_LIBRARY_IMPL` (`PrivateUse1` or `CPU`). PyTorch releases the GIL
     automatically before entering `torch.ops` C++ kernels.
   - Do not expose new compute or allocator-touching entries through
     `PYBIND11_MODULE` `m.def` without releasing the GIL. Pure read-only
     metadata queries are acceptable; custom stateful bindings must guard
     blocking or device-synchronizing methods with `py::gil_scoped_release`.
3. **Async queue submission and memory lifetime (`mojo::native::submit`)**:
   - Every single-stream compute operator across A2 and A5 must use the single
     canonical API
     `mojo::native::submit(name, device_index, storages, launch)` in
     `native/src/common/npu.h` (backed by `OpCommand::RunOpApiV2`). Obtain the
     caller's stream with `c10_npu::getCurrentNPUStream(device_index).stream(false)`
     on the submitting thread before enqueueing. Do not flush the queue with
     `stream(true)` and do not bypass the task queue with direct host launches.
   - Extract all raw `data_ptr()` pointers on the submitting thread before
     calling `mojo::native::submit` so FSDP `untyped_storage().resize_(0)`
     cannot zero aliased storage pointers before the worker thread launches.
   - Pass all participating buffer lifetimes (inputs, outputs, internal
     `.contiguous()` / `.to(...)` temporaries, and workspaces) **only** as
     `c10::Storage` handles in `mojo::native::StorageList` (via
     `retain_storages` / `append_storage`), and capture only POD / plain host
     metadata (including `aclrtStream`) in `launch`. **Never capture
     `at::Tensor` inside `launch`**: `mojo::native::submit` binds the device
     context on `ACL_THREAD` (`aclrtSetDevice` once per thread/device switch)
     and, under default `OpCommand::RunOpApiV2`, does not destroy `StorageList`
     inside `execF` on `ACL_THREAD` before the main task-queue `read_idx`
     advances. Instead, `torch_npu`'s `releaseF` immediately swaps the completed
     functor out of the 4096-entry main queue into `ReleaseQueue` and destroys
     `StorageList` on `release_thread` after `read_idx` advances. Because
     `c10::Storage` is pure C++ (no `TensorImpl`, `AutogradMeta`, or
     `PyObjectSlot`), `release_thread` destruction is GIL-free, returns freed
     blocks to the same-stream freelist within microseconds, and prevents
     `ACL_THREAD` self-deadlock when releasing the last storage reference
     enqueues `record_stream` events onto a full task queue or synchronizes the
     device under `PYTORCH_NO_NPU_MEMORY_CACHING=1`.
   - Keep each `submit()` callback bounded to a single kernel (or small fixed
     launch pair); split per-head, per-chunk, or multi-stage loops outside
     `submit()` so `ACL_THREAD` does not burst-launch large kernel sequences in
     one callback. When multiple loop iterations share the same buffer set,
     wrap the storage list once with `share_storages(...)`
     (`mojo::native::SharedStorageList`) to avoid copying per-tensor
     `c10::Storage` refcounts on every iteration.
   - Omit unconditional `NPUCachingAllocator::recordStream` on single-stream
     compute operators so freed blocks can be reused immediately on the same
     stream. Cross-stream or communication operators manage their own stream
     synchronization and are outside this single-stream compute rule.
   - Diagnostic environment toggles centralized in `native/src/common/npu.h`:
     `MOJO_NATIVE_SUBMIT_MODE=custom_handler|sync` (default `RunOpApiV2`) and
     `MOJO_NATIVE_CHECK_ACL_ERROR=0|1` (default `1`; read-only pre/post-launch
     `aclrtPeekAtLastError` diff check so sticky upstream errors are not
     misattributed).
4. **Process-wide C++ caches and teardown safety**:
   - Do not store NPU `at::Tensor` objects directly inside global or
     function-local `static` containers whose destructors run during C++ static
     teardown after `torch_npu` / ACL finalization. If a process-wide cache is
     required, bound its capacity (e.g., LRU) and heap-allocate the cache state
     (or cache host-only metadata) so device tensors are not freed during static
     teardown.
5. **Regression tests and CI selection**:
   - Single-stream NPU native compute operators must be covered by the four
     queue and lifetime regression helpers in `tests/_checks.py`:
     `check_nondefault_stream_lifetime`, `check_interleaved_streams`,
     `check_queued_storage_resize`, and `check_stream_storage_retirement`.
   - Keep `tests/ci/test_selection_public.yaml` (and the internal CI selection
     table for private bindings) updated whenever native source files, bindings,
     wrappers, or tests are added, moved, or removed.

## Adding an operator

### 1. Sources and compilation

For a new operator on an existing architecture, add
`native/src/<provider>/<operator>/`, following
[A2 Varlen FA](src/npu_a2/varlen_fa) or [A5 SWA](src/npu_a5/swa).

- `kernel/`: device implementation and private headers.
- `host.h`: declaration of the C++ host function.
- `host.cpp`: validate dtype/device/layout/options, allocate outputs/workspace,
  obtain the input device's current stream, extract raw tensor pointers and
  `c10::Storage` handles (`retain_storages` / `append_storage`) before
  enqueueing, and submit the selected kernel via
  `mojo::native::submit(name, device_index, storages, launch)`.
- `CMakeLists.txt`: kernel targets, specializations and extension linkage.

Do not introduce a separate Python module entry for each operator. C++ names
and signatures may differ across architectures; Python wrappers must align
the public contract. Reuse `common/npu.h` only for genuinely shared NPU helpers.

In `host.cpp`, follow the [Native operator implementation rules](#native-operator-implementation-rules)
below for ASC kernel launches, `TORCH_LIBRARY_IMPL` registration, queue
submission, memory retention, C++ caches, and regression tests.

An operator's `CMakeLists.txt` typically contains:

```cmake
mojo_native_asc_library(example_kernel kernel/entry.asc
    DEFINITIONS EXAMPLE_OPTION=1
)
mojo_native_operator(example example_kernel)
```

`mojo_native_asc_library` creates an ASC kernel library; add `CATLASS` or
`TORCH` if needed.
`mojo_native_operator` links `host.cpp` and the listed kernel libraries into
`_native`, enabling `MOJO_NATIVE_WITH_EXAMPLE`. The top level discovers
operator recipes automatically.

### 2. Architecture binding

Update `native/src/<provider>/bindings.cpp` (or `bindings_private.cpp` for
internal operators). For an A5 example with `mojo::native::ExampleForward`
declared in `example/host.h`:

```cpp
#ifdef MOJO_NATIVE_WITH_EXAMPLE
#include "example/host.h"
#endif

TORCH_LIBRARY_IMPL(mojo_npu_native_a5, PrivateUse1, m) {
#ifdef MOJO_NATIVE_WITH_EXAMPLE
  m.impl("example", TORCH_FN(mojo::native::ExampleForward));
#endif
  // Other operators in this architecture.
}
```

Add to the existing `TORCH_LIBRARY_IMPL` registration block; keep the existing,
empty `PYBIND11_MODULE` as the module import entry. Operator schemas and fake
implementations are declared in Python (`FRAGMENT` library), while C++ binaries
register backend implementations on `PrivateUse1` (or `CPU` for host-side
planners). A2 uses `mojo_npu_native_a2`, the shared A5 provider uses
`mojo_npu_native_a5`, and the public 950PR SWA provider uses
`mojo_npu_native_a5_950pr` so both A5 libraries can be loaded in one process
without duplicate registration. Their SWA registrations share
`src/npu_a5/swa/registration.h`.

The macro is enabled automatically by the recipe. It selects operators within
one build selection, while CMake selects the architecture/SKU's binding/source files.

### 3. Python interface and tests

Add `mojo_opset/kernels/<arch>_native/[sku_<name>/]<operator>.py`; use
[A2 SwiGLU](../mojo_opset/kernels/npu_a2_native/swiglu.py) or
[the SWA wrapper](../mojo_opset/kernels/npu_a5_native/swa.py) as an example:

```python
import torch

from ._extension import define
from ._extension import register_lazy

define("example(Tensor input) -> Tensor")


@torch.library.register_fake("mojo_npu_native_a5::example")
def _fake_example(input):
    return torch.empty_like(input, memory_format=torch.contiguous_format)


example_fwd = register_lazy("example")
```

1. Declare the operator schema with `define(...)` from `._extension` and
   register a `@torch.library.register_fake` implementation describing output
   metadata without importing native binaries.
2. Bind the operator through `register_lazy(...)` from `._extension` (or
   `load_ops(...)` when resolving across multiple providers, as in
   [the SWA wrapper](../mojo_opset/kernels/npu_a5_native/swa.py)). The
   `CompositeExplicitAutograd` fallback lazily imports
   `mojo_opset_lib.<provider>._native` on the first real call and verifies the
   `PrivateUse1` registration; subsequent calls dispatch directly to C++
   through `torch.ops` without a Python callback on the hot path.
3. Export `{op_id}_fwd` and, when needed, `{op_id}_bwd` with the functional
   layer's expected signatures. Leaf wrappers do not register backward.
4. Add `op_id: module_name` to the provider's `__init__.py` `OPS` mapping.
   Use an exact-target `OVERRIDES` entry for SKU-only code, as
   [A5 native](../mojo_opset/kernels/npu_a5_native/__init__.py) does for 950PR.
5. Update the appropriate `mojo_opset/config/*.yaml` entry if this should be
   the default implementation.
6. Register the operator's Python wrapper (and `._extension.py`), native source
   directories/headers (such as `native/src/<provider>/<operator>/**`) and
   accuracy/performance test files in
   [tests/ci/test_selection_public.yaml](../tests/ci/test_selection_public.yaml)
   (or the corresponding internal CI table for private bindings), and remove
   stale paths when deleting or migrating an implementation.

For an existing public operator, preserve its semantics without changing the
public API. For a new semantic operation, also add a `torch_reference`
implementation, a public function and exports, and a module only if useful.
Do not force incompatible native semantics into an existing interface:
`native_swa_infer` and `varlen_fa_infer` are temporary standalone migration APIs.

Inference operators currently run accuracy only; training operators also have
separate bitwise checks using the same case/input builders. Cover supported dtypes,
layouts/options, gradients where applicable, mutation, current-stream use and
fake/fullgraph behavior.

## Build and validate

Use the matching Python/PyTorch/vendor environment. For NPU this includes
torch-npu and CANN. `build.sh` loads the conventional CANN environment only
for NPU providers when `ASCEND_HOME_PATH` is unset.

```sh
python -m pip install -e .
bash build.sh --native npu_a5/sku_950pr

# Build selected operators and install the editable lib
bash build.sh --native npu_a2 --ops rope_fwd,rope_bwd

bash native/build.sh npu_a5/sku_950pr swa        # selected operator

pytest -q tests/functions/test_attention.py --check accuracy -k native_swa_infer \
  --mojo-target npu.a5.950pr --mojo-implementation native
```

Cover all required native directories in the existing selection table **paths**, including backward and cross-operator dependencies. **--ops** accepts comma-separated directory names. Each build replaces the extension for that provider. Wheel builds require a complete provider and reject **--ops**.

Root `build.sh --native <provider>` compiles one provider and installs its lib package
in editable mode. This makes its artifacts importable alongside an editable
main package, including from outside the checkout. It leaves `dist/` untouched.
C/C++ edits require a rebuild and a new Python process; Python/Triton edits do not.

For a selected-operator build using `native/build.sh` directly, install the lib
editable once:

```sh
MOJO_NATIVE_PROVIDER=npu_a2 python -m pip install --no-build-isolation --no-deps -e ./native
```

The lib can be installed editable before compilation; its binaries are required
only when the native operator runs.

A selected-operator build **replaces** that architecture/SKU's extension with the
selected subset; it does not append to an existing binary. Use `all` or omit
the operator before packaging the complete architecture. Avoid concurrent
builds writing the same output directory.

Intermediates live in `build/native/<provider>/<operator>/build.XXXXXX` and are
removed on success, retained on failure. Use `MOJO_NATIVE_KEEP_BUILD=1` to keep
them or `BUILD_JOBS` to control parallelism.

A2 `flash_attention` uses the training kernels in `fa_fwd/` and `fa_bwd/`.
The existing `varlen_fa_infer` API continues to use `varlen_fa/`; dispatch
selects by operator name, not by `requires_grad`.

For A2 Varlen FA, initialize the public CATLASS submodule (pinned to the tested
v1.1.0 commit `3a28eb7bfc5fe4621f13d7aa5d39ccabd163e191`):

```sh
git submodule update --init native/third_party/catlass
CATLASS_ROOT="$PWD/native/third_party/catlass" \
  bash native/build.sh npu_a2 varlen_fa
```

CATLASS uses the public [upstream](https://gitee.com/ascend/catlass), with no
automatic build-time fetch. An external `CATLASS_ROOT` is supported. Wheels
include its license, not its source tree.
ASC target architectures are selected by `<provider>` (`dav-2201` for `npu_a2`,
`dav-3510` for `npu_a5` and `npu_a5/sku_950pr`), while kernels query runtime
core resources.

## Artifacts and packaging

```text
native/mojo_opset_lib/<provider>/
  _native.<Python ABI>.so     # binding + selected operators' host functions
  lib<kernel-target>.so      # linked device-kernel libraries
  _build_info.json           # successful build's provider, ABI and artifact list
```

The main `mojo-opset` wheel contains Python/Triton code and configuration. Its
`npu` extra depends on both `mojo-opset-lib-npu-a2` and
`mojo-opset-lib-npu-a5-950pr`, plus the NPU compiler. Users install
`mojo-opset[npu]`; dispatch lazily imports only the current device's extension.

Lib names follow the provider hierarchy: `npu_a2` becomes `npu-a2`, and
`npu_a5/sku_950pr` becomes `npu-a5-950pr`. The A2 lib currently targets 910B;
the architecture name alone does not establish compatibility with every SKU.
CPU architectures and Python ABIs use different wheel tags under the same lib name.

Each lib distribution owns one provider directory under the `mojo_opset_lib`
namespace. They have distinct names and disjoint files, so they can be installed
and upgraded independently. There is one Python extension per provider, not per
operator. Its runtime search path uses `$ORIGIN` for adjacent kernel libraries;
Torch/vendor runtime paths are also configured.

Build each distribution in a separate checkout with its matching environment:

```sh
# Main Python wheel: no native compilation or accelerator toolchain required.
bash build.sh --wheel

# A2 lib wheel: use the A2 build environment.
bash build.sh --native npu_a2 --wheel

# 950PR lib wheel: use the 950PR build environment.
bash build.sh --native npu_a5/sku_950pr --wheel
```

Each release command creates only its distribution's wheel in root `dist/`.
An existing `.whl` or `.tar.gz` causes an error rather than mixing releases.
There is no default `all` provider or cross-toolchain compilation. Without
`--wheel`, a provider is required and the command builds/installs an editable lib.
Operator CI follows this development path, without creating a release wheel.

To package an already compiled provider without rebuilding:

```sh
MOJO_NATIVE_PROVIDER=npu_a2 python -m pip wheel ./native \
  --no-build-isolation --no-deps -w dist
```

`native/setup.py` never runs CMake. It validates the selected provider's receipt,
complete operator build, Python ABI, CPU platform, libraries and license notices.
The main wheel is platform-independent; each lib wheel is specific to its
Python ABI and CPU platform. Each lib must publish a compatible wheel for every
Python/CPU platform supported by the `npu` extra; otherwise installation fails
even if that lib's device is not present. Pip does not select dependencies by
NPU model. Installed inactive providers are not imported or initialized.
Torch, torch-npu/CANN and device compatibility must still be verified separately;
matching wheel tags alone do not establish binary compatibility.

Root `packaging.json` owns the main version and Python dependency constraints.
`native/packaging.json` maps provider paths to independent lib versions; package
name suffixes are derived from those paths. Adjacent `packaging_*.json` overlays
add or override provider versions in filename order. Main and lib builds use the
same merged mapping.
Main packaging automatically adds exact lib dependencies to the corresponding
platform extra, using the same names and versions as lib packaging. The initial
`npu` extra pins both libs to `1.0.0rc1`. A main-only release changes only the root
version; updating a lib's version automatically updates its main extra dependency.
Libs do not depend back on the main distribution. Main builds need the lib metadata
file, but do not need native sources, binaries or an accelerator toolchain.
Root `packaging_*.json` overlays replace supplied metadata fields and individual
extra groups in filename order; they cannot override the main version. Lib names
combine the resolved main distribution name with the derived provider suffix.

Publish the required lib versions before publishing a main release that depends
on them. Prepare Python >=3.10, pip, setuptools >=64 and wheel for all builds;
native builds additionally need CMake and the matching Torch/torch-npu/CANN
toolchain. Initialize CATLASS before A2 builds. Scripts do not install vendor
dependencies or fetch submodules. Source distributions are unsupported; use an
editable repository checkout for source development.

For another platform, add `cmake/<platform>.cmake` and provider sources. Keep
vendor/toolchain setup there, not unconditionally in the top-level CMake.

## Current native implementations

| API | Target | Main restrictions |
| --- | --- | --- |
| `varlen_fa_infer` / `VarlenFAInfer` | `npu.a2` | BF16/FP16, contiguous TND, D=128, int32 offsets on the input device, nonempty sequences; causal requires Q≤KV. Supports AABB/ABAB and uneven GQA groups. |
| `native_swa_infer` | `npu.a5` (950PR/950DT) | BF16, contiguous TND, D=128, causal, scale=1/√128, global window=4; int32 offsets on the input device, 0<Q≤KV, Q≤1024, KV≤9216. |

SWA's four compiled combinations are:

| Q heads | KV heads | `gqa_interleave` | Local window |
| --- | --- | --- | --- |
| 16 | 4 | False | 1023 |
| 16 | 4 | True | 255 |
| 8 | 1 | False | 1023 |
| 8 | 1 | True | 255 |

These are launch constraints, not exhaustive correctness guarantees. The
shared A5 implementation is covered by tolerance checks and repeated raw-bit
comparisons on 950DT, including single-sequence Q=129/KV=257 and lengths up to
32768.

Neither native inference API registers backward. Host launchers read cumulative
lengths on CPU; leaf custom ops permit compiler graph inclusion, but that does
not establish NPU execution-graph capture/replay support. SWA sources live in
`native/src/npu_a5/`; the public 950PR binary remains isolated in
`native/mojo_opset_lib/npu_a5/sku_950pr/`. The private shared A5 package is
declared only by internal provider metadata, so public packages do not depend
on it.

## Dense GEMM

A5 BF16, FP8, FP8 x FP4 and FP4 dense GEMMs use the architecture-wide native
library. See the [dense GEMM build and API guide](src/npu_a5/dense_gemm/README.md).
