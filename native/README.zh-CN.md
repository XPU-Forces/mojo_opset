# Native 算子

[English](README.md)

主包包含 Python/Triton 代码。独立的 provider 二进制库包提供预编译的 Native 二进制产物，构建在 **native/mojo_opset_lib/&lt;provider&gt;/** 下；C/C++ 源码与构建配置位于 **native/**。其中 **&lt;provider&gt;** 是架构或「架构/SKU」路径，例如 **npu_a2**、内部共享的 **npu_a5** 或公开的 **npu_a5/sku_950pr**。公共函数分派至 Python 算子包装层，由包装层按需懒加载对应的扩展模块，用户无需直接导入这些扩展。A2 与 A5 Host 函数均注册为 C++ Dispatcher 算子并通过 **torch.ops** 调用，扩展模块本身仅负责加载算子注册。PyTorch 在进入这些 C++ 算子时会释放 GIL；Host 启动函数统一通过 **mojo::native::submit(name, device_index, storages, launch)** 将算子提交至 NPU 任务队列，在入队前提取裸指针并仅通过 **c10::Storage** 列表持有参与计算的底层存储引用（禁止在回调中捕获 **at::Tensor**），不调用冗余的 **recordStream**。

```text
native/
  CMakeLists.txt          # 平台无关的构建入口
  build.sh
  cmake/npu.cmake         # NPU 工具链与编译辅助函数
  src/                    # 仅存放 C/C++ 源码
    common/npu.h
    npu_a2/               # bindings.cpp + varlen_fa/
    npu_a5/               # 共享 A5 源码与内部 provider 绑定
      sku_950pr/          # 复用共享 SWA 源码的公开包入口
  third_party/catlass/    # 固定版本的公开子模块
  mojo_opset_lib/         # 包目录结构与生成的二进制产物
    npu_a2/
    npu_a5/               # 内部共享 A5 包
      sku_950pr/          # 公开 950PR 包
```

## Native 算子实现规范

所有 NPU Native 算子须遵循以下规范，以保证 A2 与 A5 在编译方式、GIL 安全、流保序、显存复用及进程退出阶段的行为一致：

1. **编译与启动（ASC CMake + `<<<...>>>`）**：
   - 统一通过 **mojo_native_asc_library**（**.asc** 源码）和 **`<<<...>>>`** 方式编译与启动核函数，不再新增旧式 **ascendc_library** 目标或分散手写的 **bisheng** 脚本。
   - 热路径上的 **`<<<...>>>`** 启动包装函数**禁止**调用 **aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL)**：该接口会读取并清空 `ACL_THREAD` 上与 `aclnn` / `OpExecCache` 共享的线程局部错误状态。**mojo::native::submit** 默认开启基于只读 **aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)** 的启动前后对比检查（可通过 **MOJO_NATIVE_CHECK_ACL_ERROR=0** 显式关闭），仅报告本次启动新增的错误，不误归因上游遗留的 sticky 错误。
2. **注册与 GIL 安全（TORCH_LIBRARY_IMPL）**：
   - 所有计算算子以及涉及 NPU 显存分配/拷贝的规划器，必须通过 Python 侧 **define** / **register_lazy** 与 C++ 侧 **TORCH_LIBRARY_IMPL**（**PrivateUse1** 或 **CPU**）注册；通过 **torch.ops** 进入 C++ 实现时 PyTorch 会自动释放 GIL。
   - 禁止通过 **PYBIND11_MODULE** 的 **m.def** 为计算算子或触碰 NPU 分配器/任务队列的函数新增未释放 GIL 的入口；仅纯只读元数据查询例外，自定义有状态绑定中的阻塞或同步方法须显式加 **py::gil_scoped_release**。
3. **异步队列提交与显存生命周期（mojo::native::submit）**：
   - 全仓 A2 与 A5 单流计算算子统一调用 **native/src/common/npu.h** 中唯一的规范接口 **mojo::native::submit(name, device_index, storages, launch)**（默认经 **OpCommand::RunOpApiV2** 异步入队）。必须在提交线程通过 **c10_npu::getCurrentNPUStream(device_index).stream(false)** 获取原始 **aclrtStream**；禁止用 **stream(true)** 强制排空队列引入同步气泡，也禁止跳过任务队列在主线程直发核函数。
   - 必须在提交线程入队前提取全部 **data_ptr()** 裸指针，防止 FSDP 调用 **untyped_storage().resize_(0)** 在后台线程执行前将复用存储的指针置空（触发 AICore 507015）。
   - 所有参与计算的缓冲区生命周期（输入、输出、内部 **.contiguous()** / **.to(...)** 临时张量及 workspace）必须**仅**通过 **mojo::native::StorageList**（使用 **retain_storages** / **append_storage**）按值持有 **c10::Storage** 句柄，**launch** 回调内仅捕获纯 POD / 主机侧标量元数据与 **aclrtStream**，**严禁在回调中捕获 at::Tensor**。**mojo::native::submit** 在 **ACL_THREAD** 上按线程/设备懒绑定 **aclrtSetDevice**，且在默认 **OpCommand::RunOpApiV2** 路径下不在 **ACL_THREAD** 的 **execF** 内（主队列 **read_idx** 推进前）直接析构 **StorageList**，而是由 **torch_npu** 的 **releaseF** 将执行完毕的函数对象立即移入 **ReleaseQueue** 并在 **release_thread** 上异步析构。由于 **c10::Storage** 为纯 C++ 对象（不含 **TensorImpl** / **AutogradMeta** / **PyObjectSlot**），在 **release_thread** 析构既无 GIL 死锁风险、又能让释放后的显存块在微秒级回到同流 freelist，同时彻底避免最后一个 **c10::Storage** 引用在 **record_stream** 满队列或 **PYTORCH_NO_NPU_MEMORY_CACHING=1** 下触发 **ACL_THREAD** 队列自锁。
   - 单次 **submit()** 回调仅允许发射单个核函数（或固定极小数量配对核函数）；按 head、按 chunk 或多阶段循环必须拆到 **submit()** 外部，避免单个任务队列回调内突发连续 launch 大量核函数。多次循环共享同一组缓冲区时，使用 **share_storages(...)**（**mojo::native::SharedStorageList**）共享一份不可变存储列表，避免每次迭代重复拷贝并增减逐张量的 **c10::Storage** 引用计数。
   - 单流计算算子禁止无条件调用 **NPUCachingAllocator::recordStream**，使释放后的显存块可在同一条流上立即原地复用。跨流或通信类算子自行维护流同步，不适用该单流计算算子约定。
   - 统一诊断环境变量由 **native/src/common/npu.h** 集中提供：**MOJO_NATIVE_SUBMIT_MODE=custom_handler|sync**（默认 **RunOpApiV2**）与 **MOJO_NATIVE_CHECK_ACL_ERROR=0|1**（默认 **1**，启动前后只读 **aclrtPeekAtLastError** 对比检查）。
4. **C++ 进程级缓存与退出期析构安全**：
   - 禁止在全局或函数局部 **static** 容器中直接持有 NPU **at::Tensor**，避免进程退出时在 **torch_npu** / ACL 运行时 teardown 之后触发静态析构崩溃。如确需进程级缓存，应限制缓存容量（如 LRU）并采用堆分配避免静态析构，或仅缓存纯主机侧元数据。
5. **回归测试与 CI 选例**：
   - 单流 NPU Native 计算算子须覆盖 **tests/_checks.py** 中的 4 项队列与显存回归校验：**check_nondefault_stream_lifetime**、**check_interleaved_streams**、**check_queued_storage_resize** 与 **check_stream_storage_retirement**。
   - 新增、迁移或删除 Native 源码、绑定文件、Python 包装层或测试文件时，须同步维护 **tests/ci/test_selection_public.yaml**（内部绑定同步维护内部 CI 选例表）。

## 新增算子

### 1. 源码与编译

在已有架构上新增算子时，参考 [A2 Varlen FA](src/npu_a2/varlen_fa) 或 [A5 SWA](src/npu_a5/swa)，新增 **native/src/&lt;provider&gt;/&lt;operator&gt;/**：

- **kernel/**：设备端实现与私有头文件。
- **host.h**：C++ Host 函数声明。
- **host.cpp**：校验 dtype/device/layout/options，分配输出与 workspace，获取输入设备的当前流，在入队前提取张量裸指针与 **c10::Storage** 列表（**retain_storages** / **append_storage**），并通过 **mojo::native::submit(name, device_index, storages, launch)** 下发所选 Kernel。
- **CMakeLists.txt**：Kernel 目标、特化实例以及扩展模块链接。

不要为每个算子单独引入新的 Python 扩展模块入口。C++ 函数名与签名在不同架构间可以存在差异，由 Python 包装层对齐公共接口契约。仅将真正跨算子共享的 NPU 辅助函数放入 **common/npu.h**。

在 **host.cpp** 与核函数包装层中，需遵循下文[Native 算子实现规范](#native-算子实现规范)中关于 ASC 启动、**TORCH_LIBRARY_IMPL** 注册、异步队列提交、显存生命周期、C++ 进程级缓存与回归测试的统一约定。

算子的 **CMakeLists.txt** 通常包含：

```cmake
mojo_native_asc_library(example_kernel kernel/entry.asc
    DEFINITIONS EXAMPLE_OPTION=1
)
mojo_native_operator(example example_kernel)
```

**mojo_native_asc_library** 用于创建 ASC Kernel 库目标（如需使用 CATLASS 或 Torch 可追加 **CATLASS** 或 **TORCH**）。**mojo_native_operator** 将 **host.cpp** 与列出的 Kernel 库链接至 **_native**，并启用宏 **MOJO_NATIVE_WITH_EXAMPLE**。顶层构建脚本会自动发现各算子的编译配置。

### 2. 架构绑定

更新 **native/src/&lt;provider&gt;/bindings.cpp**（内部算子则更新 **bindings_private.cpp**）。以在 **example/host.h** 中声明了 **mojo::native::ExampleForward** 的 A5 算子为例：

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

在已有的 **TORCH_LIBRARY_IMPL** 注册块中追加条目，保留现有的空 **PYBIND11_MODULE** 作为模块导入入口。算子 schema 与 Fake 实现在 Python 侧（**FRAGMENT** 库）声明，C++ 动态库在 **PrivateUse1**（或 Host 侧规划器的 **CPU**）分发键上注册后端实现。A2 使用 **mojo_npu_native_a2**，共享 A5 provider 使用 **mojo_npu_native_a5**，公开 950PR SWA provider 使用 **mojo_npu_native_a5_950pr**，以便两个 A5 动态库可在同一进程中加载而不触发重复注册；两者的 SWA 注册逻辑共用 **src/npu_a5/swa/registration.h**。

编译宏由构建规则自动开启，用于在单次构建选择中筛选算子，同时由 CMake 选择对应架构/SKU 的绑定与源码文件。

### 3. Python 接口与测试

新增 **mojo_opset/kernels/&lt;arch&gt;_native/[sku_&lt;name&gt;/]&lt;operator&gt;.py**，可参考 [A2 SwiGLU](../mojo_opset/kernels/npu_a2_native/swiglu.py) 或 [SWA 包装层](../mojo_opset/kernels/npu_a5_native/swa.py)：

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

1. 使用 **._extension** 中的 **define(...)** 声明算子 schema，并注册 **@torch.library.register_fake** 实现以在不导入 Native 二进制库的前提下描述输出张量元数据。
2. 通过 **._extension** 中的 **register_lazy(...)** 绑定算子（跨多个 provider 解析时使用 **load_ops(...)**，参考 [SWA 包装层](../mojo_opset/kernels/npu_a5_native/swa.py)）。**CompositeExplicitAutograd** 回退实现会在首次真实调用时按需导入 **mojo_opset_lib.&lt;provider&gt;._native** 并校验 **PrivateUse1** 注册状态；后续调用通过 **torch.ops** 直接分发至 C++ 实现，热路径不经过 Python 回调。
3. 按功能层期望的函数签名导出 **{op_id}_fwd** 以及（按需）**{op_id}_bwd**。叶子包装层不注册 backward。
4. 将 **op_id: module_name** 添加到对应 provider 的 **__init__.py** 的 **OPS** 映射中；仅针对特定 SKU 的代码使用精确匹配目标的 **OVERRIDES** 条目（如 [A5 native](../mojo_opset/kernels/npu_a5_native/__init__.py) 对 950PR 的配置）。
5. 若该实现需作为默认后端，更新对应的 **mojo_opset/config/*.yaml** 条目。
6. 在 [tests/ci/test_selection_public.yaml](../tests/ci/test_selection_public.yaml)（内部绑定则对应内部 CI 映射表）中登记算子的 Python 包装层（及 **._extension.py**）、Native 源码目录/头文件（如 **native/src/&lt;provider&gt;/&lt;operator&gt;/**）以及精度/性能测试文件；删除或迁移算子实现时同步清理失效路径。

对于已有公共算子，应在保持公共 API 不变的前提下维护其语义一致；对于全新的语义操作，还需补充 **torch_reference** 参考实现、公共函数与导出项（仅在必要时新增 Module）。不要将不兼容的 Native 语义强行塞入现有接口：**native_swa_infer** 与 **varlen_fa_infer** 均为临时的独立迁移接口。

推理算子目前仅运行精度测试；训练算子还会复用相同的用例与输入构造函数运行独立的按位确定性测试。测试需覆盖受支持的 dtype、布局/选项、梯度（如适用）、原地修改、当前流执行以及 FakeTensor/fullgraph 行为。

## 编译与验证

需使用匹配的 Python/PyTorch/厂商软件栈环境（NPU 环境包括 torch-npu 与 CANN）。当未设置 **ASCEND_HOME_PATH** 时，**build.sh** 仅在编译 NPU provider 时自动加载默认路径下的 CANN 环境。

```sh
python -m pip install -e .
bash build.sh --native npu_a5/sku_950pr

# 编译指定算子并以 editable 模式安装
bash build.sh --native npu_a2 --ops rope_fwd,rope_bwd

bash native/build.sh npu_a5/sku_950pr swa        # selected operator

pytest -q tests/functions/test_attention.py --check accuracy -k native_swa_infer \
  --mojo-target npu.a5.950pr --mojo-implementation native
```

在选例表原有的 **paths** 中覆盖当前算子用到的所有 native 目录，包括反向和跨算子依赖。**--ops** 接受逗号分隔的目录名，每次编译会替换该 provider 的扩展。生成 wheel 时必须完整构建，不能指定 **--ops**。

根目录的 **build.sh --native &lt;provider&gt;** 会编译单个 provider 并以 editable 模式安装其二进制库包，使编译产物可与 editable 安装的主包配合导入（包括在代码仓目录之外导入），同时保持 **dist/** 目录不变。修改 C/C++ 代码后需重新编译并启动新的 Python 进程；修改 Python/Triton 代码则无需重新编译。

若直接调用 **native/build.sh** 进行单算子编译，需提前执行一次二进制库包的 editable 安装：

```sh
MOJO_NATIVE_PROVIDER=npu_a2 python -m pip install --no-build-isolation --no-deps -e ./native
```

二进制库包可在编译前先行以 editable 模式安装，其二进制产物仅在 Native 算子实际执行时才被加载。

单算子构建会用所选子集**替换**该架构/SKU 的扩展二进制库，而非向已有二进制库追加算子。在打包完整架构前，请使用 **all** 或省略算子参数。避免对同一输出目录发起并发构建。

中间编译产物位于 **build/native/&lt;provider&gt;/&lt;operator&gt;/build.XXXXXX**，构建成功时自动清理，失败时保留；可设置 **MOJO_NATIVE_KEEP_BUILD=1** 保留中间目录，或通过 **BUILD_JOBS** 控制编译并发度。

A2 **flash_attention** 使用 **fa_fwd/** 与 **fa_bwd/** 中的训练 Kernel；现有的 **varlen_fa_infer** 接口继续使用 **varlen_fa/**，分派逻辑按算子名称而非 **requires_grad** 选择实现。

编译 A2 Varlen FA 前，需初始化公开的 CATLASS 子模块（固定在已验证的 v1.1.0 提交 **3a28eb7bfc5fe4621f13d7aa5d39ccabd163e191**）：

```sh
git submodule update --init native/third_party/catlass
CATLASS_ROOT="$PWD/native/third_party/catlass" \
  bash native/build.sh npu_a2 varlen_fa
```

CATLASS 使用公开[上游仓库](https://gitee.com/ascend/catlass)，构建期间不会自动联网拉取；支持通过外部 **CATLASS_ROOT** 指定路径，发布的 Wheel 包仅包含其许可证而不打包其源码树。ASC 目标架构由 **&lt;provider&gt;** 自动选择（**npu_a2** 对应 **dav-2201**，**npu_a5** 与 **npu_a5/sku_950pr** 对应 **dav-3510**），Kernel 在运行时查询硬件核心资源。

## 产物与打包

```text
native/mojo_opset_lib/<provider>/
  _native.<Python ABI>.so     # 绑定入口 + 所选算子的 Host 函数
  lib<kernel-target>.so       # 链接的设备端 Kernel 动态库
  _build_info.json            # 成功构建的 provider、ABI 与产物清单
```

主包 **mojo-opset** Wheel 包含 Python/Triton 代码与配置文件，其 **npu** 扩展依赖同时包含 **mojo-opset-lib-npu-a2**、**mojo-opset-lib-npu-a5-950pr** 以及 NPU 编译器。用户安装 **mojo-opset[npu]** 后，分派层仅会按需懒加载当前设备对应的扩展库。

二进制库包名遵循 provider 层级：**npu_a2** 对应 **npu-a2**，**npu_a5/sku_950pr** 对应 **npu-a5-950pr**。A2 二进制库目前面向 910B；架构名称本身并不代表兼容该架构下的所有 SKU。不同 CPU 架构与 Python ABI 在同一包名下通过不同的 Wheel 标签区分。

每个二进制库发行包独占 **mojo_opset_lib** 命名空间下的一个 provider 子目录，包名与文件集合互不重叠，因此可独立安装与升级。每个 provider 仅生成一个 Python 扩展模块（而非每个算子一个），运行时通过 **$ORIGIN** 查找同目录下的 Kernel 动态库，并同时配置 Torch 与厂商运行时库搜索路径。

在匹配各自工具链环境的独立工作树中构建各发行包：

```sh
# 主包 Python Wheel：无需 Native 编译或加速器工具链。
bash build.sh --wheel

# A2 二进制库 Wheel：使用 A2 构建环境。
bash build.sh --native npu_a2 --wheel

# 950PR 二进制库 Wheel：使用 950PR 构建环境。
bash build.sh --native npu_a5/sku_950pr --wheel
```

每条发布命令仅在根目录 **dist/** 下生成对应发行包的 Wheel；若 **dist/** 中已存在 **.whl** 或 **.tar.gz** 则直接报错，防止混入不同发行产物。不支持默认的 **all** provider 或跨工具链交叉编译。不带 **--wheel** 参数时必须指定 provider，此时命令执行编译并以 editable 模式安装二进制库，算子 CI 即采用该开发流而不生成发布 Wheel。

对已编译完成的 provider 直接打包而不重新构建：

```sh
MOJO_NATIVE_PROVIDER=npu_a2 python -m pip wheel ./native \
  --no-build-isolation --no-deps -w dist
```

**native/setup.py** 不会调用 CMake，而是校验所选 provider 的构建回执、全量算子构建状态、Python ABI、CPU 平台、动态库列表以及许可证声明。主包 Wheel 与平台无关；每个二进制库 Wheel 则绑定具体的 Python ABI 与 CPU 平台。对于 **npu** 扩展依赖支持的每一个 Python/CPU 平台，各二进制库都必须发布兼容的 Wheel，否则即便当前机器上不存在该二进制库对应的设备，pip 安装也会失败（pip 不会根据 NPU 型号筛选依赖）。已安装但未激活的 provider 不会被导入或初始化；Torch、torch-npu/CANN 与硬件设备的兼容性仍需单独确认，仅凭 Wheel 标签匹配并不能保证二进制兼容。

根目录 **packaging.json** 维护主包版本号与 Python 依赖约束；**native/packaging.json** 将 provider 路径映射为独立的二进制库版本号，包名后缀由 provider 路径派生。同目录下的 **packaging_*.json** 覆盖文件按文件名顺序新增或覆盖 provider 版本，主包与二进制库构建共用合并后的映射。主包打包时会自动将精确匹配的二进制库版本依赖加入对应的平台 extra 中（初始 **npu** extra 将两个二进制库固定为 **1.0.0rc1**）。仅发布主包时只需更新根目录版本号；更新某个二进制库版本号时会自动同步更新主包 extra 中的依赖版本。二进制库不反向依赖主包；主包构建需要读取二进制库元数据文件，但不需要 Native 源码、二进制产物或加速器工具链。根目录 **packaging_*.json** 覆盖文件按文件名顺序替换提供的元数据字段与单个 extra 分组，但不可覆盖主包版本号；二进制库包名由解析后的主包发行名与派生的 provider 后缀拼接而成。

在发布依赖新版二进制库的主包之前，需先发布对应版本的二进制库。所有构建均需准备 Python >=3.10、pip、setuptools >=64 与 wheel；Native 构建还需额外准备 CMake 及匹配的 Torch/torch-npu/CANN 工具链，且在构建 A2 前需初始化 CATLASS。构建脚本不会自动安装厂商依赖或拉取子模块。不支持源码发行包（sdist），源码开发请使用代码仓的 editable 安装。

若需接入其他硬件平台，新增 **cmake/&lt;platform&gt;.cmake** 与对应的 provider 源码，并将厂商工具链配置收敛在该平台文件中，不要无条件写入顶层 CMake。

## 当前 Native 实现

| API | 目标平台 | 主要约束 |
| --- | --- | --- |
| **varlen_fa_infer** / **VarlenFAInfer** | **npu.a2** | BF16/FP16，连续 TND 布局，D=128，输入设备上的 int32 偏移，非空序列；causal 要求 Q≤KV。支持 AABB/ABAB 与非均匀 GQA 分组。 |
| **native_swa_infer** | **npu.a5** (950PR/950DT) | BF16，连续 TND 布局，D=128，causal，scale=1/√128，global window=4；输入设备上的 int32 偏移，0<Q≤KV，Q≤1024，KV≤9216。 |

SWA 预编译的四种参数组合如下：

| Q 头数 | KV 头数 | gqa_interleave | 局部窗口 |
| --- | --- | --- | --- |
| 16 | 4 | False | 1023 |
| 16 | 4 | True | 255 |
| 8 | 1 | False | 1023 |
| 8 | 1 | True | 255 |

上表为启动约束而非完备的正确性保证。共享 A5 实现已在 950DT 上通过容差检验与重复按位一致性比对，覆盖单序列 Q=129/KV=257 以及最长至 32768 的序列长度。

上述两个 Native 推理接口均不注册 backward。Host 启动函数在 CPU 上读取累积序列长度；叶子 custom op 允许纳入编译器计算图，但这并不代表支持 NPU 执行图捕获与重放（Graph Capture/Replay）。SWA 源码位于 **native/src/npu_a5/**，公开 950PR 二进制产物则隔离在 **native/mojo_opset_lib/npu_a5/sku_950pr/** 下；内部共享 A5 包仅由内部 provider 元数据声明，因此公开包不依赖它。

## 稠密矩阵乘（Dense GEMM）

A5 BF16、FP8、FP8 x FP4 与 FP4 稠密矩阵乘使用架构级共享 Native 库，详见 [Dense GEMM 构建与接口指南](src/npu_a5/dense_gemm/README.md)。
