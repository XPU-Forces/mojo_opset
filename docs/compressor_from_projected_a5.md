# compressor_from_projected 的 Ascend 950 适配与验证

2026-12-21 · 基线 `dc51e4f` · 仅 A5。**已做离线编译、软件模型和 CPU 检查，尚无真机验收结论。** 采用 12 月 21 日任务书的 K2、K3 独立验收口径。

## 问题与设计

PR559 已有公开函数、torch 登记和两套测试，缺少 A5 实现及分派。上游 [投影后入口与两个 kernel](https://github.com/vllm-project/vllm-ascend/blob/fc871e304/vllm_ascend/ops/triton/compressor/compressor_triton.py#L737-L827) 依赖 vLLM，按单对和单行调度。这里按[调用方](https://github.com/vllm-project/vllm-ascend/blob/fc871e304/vllm_ascend/models/deepseek_v41/compressor.py#L57-L74)的 token 对齐契约独立实现。投影、RMSNorm 和 PCP 的全局尾部回写仍由外部负责。参考了 [Triton-Ascend 3.6 向量算子指南](https://triton-ascend.readthedocs.io/en/v3.6.0/programming_guide/vector_operator.html) 和 [优化指南](https://triton-ascend.readthedocs.io/en/v3.6.0/programming_guide/performance.html)。另查阅了公开 PR 的工程经验，包括 [#622](https://github.com/XPU-Forces/mojo_opset/pull/622) 的回绕与大页测试注意事项，未移用其实现或性能数字。

- [函数入口](../mojo_opset/functions/compressor.py) 的签名、参数校验和 torch OPS 保持原样。校验 dtype、形状、连续性、同设备、可选参数配对及启动边界后才分派。新增 A5 OPS 和 YAML 绑定。[实现](../mojo_opset/kernels/npu_a5_triton/compressor.py) 直连 Triton，本地固定 `STATE_RING_ROWS=32`，无 vLLM 和 torch_npu 导入。host 只使用形状和标量。先执行一次 `out.zero_()` 并返回同一 storage。T、R 或最大长度为零，或 B≤1 时不发 K2/K3。
- K2 在设备读取 metadata 第 0、1、3、4 行。非法页、非正长度、超过上界或越出输入行范围的请求在访问历史和投影前退出。奇数 start 只有第 0 条分带读取前驱，优先选合法 gathered 行，-1 回退到旧 ring 的 `(start-1)%32`。不构造 base−1。其余完整对按两组行距 2D 的连续列读入，在 FP32 中依次求最大值、两个指数、和、两次归一化、乘积及和，最后转一次 BF16。保留 Inf/NaN 算术传播，不改写成 sigmoid。只写全局奇数位置，末尾不足一对不写。尾块采用前缀掩码，起始地址有效，编译 IR 中为裁剪后的 DMA 子视图。
- K3 和 K2 同流顺序提交，gathered 即使全为 -1 也不启动 K3。只搬运最后 `min(used,32)` 行。先分别对 start 和 tail 取模，避免二者相加溢出。完整块直接写 KV 和 scores 两个半行，回绕块拆成两段有界拷贝。全程不变换 FP32 数值。页号、输入基址和 metadata 行距在乘法前扩展为 INT64。D=512 时第 65536 页首元素偏移为 2³¹。
- 页号严格递增时并行写不同请求和互斥槽。每个 program 按 256 个相邻比较一组检查此条件，掩码外用 0 和 1。否则按 `block % programs` 指定唯一写者，按请求顺序处理，后请求仅覆盖其触及的槽。代价是乱序表需各核扫描请求。输入请求在输出载体中的区间按调用方约定互不重叠。原 torch 循环可能让同页的后请求读到新状态，已仅将写回延迟至全部读取之后。torch 参考保留原有 host 循环，A5 路径无此同步。

## 调度和编译

CANN 9.2.0 的 `Ascend950PR_9579.ini` 列出 56 个 vector core、128 MiB L2 和每核 253952 B UB。这是目标配置。运行时使用调用者传入的核数，无 dot。K2 每个 FP32 平面最多 8 KiB，K3 每个输入最多 16 KiB，为双缓冲和尾块留出 UB。早期较大的间接寻址试验遇到 UB 分配失败，交付版改用仿射访存与较小分块。

`_plan` 按 R、核数和每请求最大对数或最大尾行数选块。分带数受块数、核数与 R 的最大公因数以及约四轮调度上限约束。网格不超过 num_cores。设备按实际 used 收缩循环，避免 host 同步。

| 编译期参数 | D=128 | D=512 |
|---|---|---|
| K2 PAIRS | 1、4、16 | 1、4 |
| K3 ROWS | 1、4、32 | 1、4、8 |

其余 constexpr 为 D、RING=32、K2 RATIO=2、GATHERED 和 K3 CHECK=256。tokens、requests、blocks、max_query_len、stripes 及 K2 的 gathered_rows 标为 `do_not_specialize`。实际 used 来自设备 load，无 host 值参数。只有形状引起分块切换、路径、签名类型、目标、源码、编译选项或缓存环境改变时才预期需要新变体。离线枚举了 10 个 K2 和 6 个 K3 绑定。**真机 JIT 次数、缓存命中、是否出现 ccec C 编译以及 507014/507034 超时均待查。**

## 本地验证记录

Windows Python 3.12 与 WSL Ubuntu 隔离环境，torch 2.10.0+cpu、pytest 8.4.2、Triton / Triton-Ascend 3.6.0、CANN 9.2.0 x86_64 工具包。无 NPU 和可执行的 torch_npu 设备环境。仓库根目录执行以下命令。

```bash
python -m unittest tests.cpu.test_compressor_msprof -v
files="mojo_opset/kernels/npu_a5_triton/compressor.py scripts/compressor tests/cpu/test_compressor*.py tests/functions/test_compressor_from_projected_edges.py"
ruff check $files mojo_opset/kernels/torch/compressor.py mojo_opset/kernels/npu_a5_triton/__init__.py
ruff format --check $files
python -m compileall -q $files mojo_opset/kernels/torch/compressor.py mojo_opset/kernels/npu_a5_triton/__init__.py
pytest -q tests/cpu/test_compressor.py tests/cpu/test_compressor_msprof.py
python .github/scripts/check_api_coverage.py
git diff --exit-code dc51e4f -- tests/functions/test_compressor_from_projected.py tests/performance/functions/test_compressor_from_projected.py
git diff --check
```

- Windows 纯 Python 7 项通过，使用临时合成 CSV 验证公式、独立失败、时间排序、预热剔除和错误输入。WSL 38 项通过，含上述 7 项及 26 个无部分写入异常检查。3 条 Triton 扩展弃用警告。API 声明覆盖 115/115，收集 3992 项，未执行这 3992 项。语法、Ruff 和原套件差异检查通过。
- 本地复核材料保存在仓库旁的 `../a5-evidence/`，未将机器相关的私有 ABI 适配或二进制放入生产包。离线脚本使用真实 JIT 参数绑定、ASTSource 和 triton.compile，指定 9579，注入解包后的 CANN 版本文件位置并关闭无设备时的限制查询。提交版与模型受测版仅调用排版不同，AST 一致，`jit_final.log` 与 `jit1.log` 的 16 个 ELF SHA-256 和 UB 需求逐个相同。最大 K2/K3 需求分别为 1605632 / 1605888 bit，均生成 SIMD 产物。
- CANN dav_3510 软件模型自报 950PR_9589，默认按 56 核规划，部分边界另指定核数。模型适配器替换传输与 launch，沿用原用例数据和断言。`matrix1.log` 37 项通过，含 12 ring、12 gathered、2 大均值和 11 个边界。注入 Inf 时模型记录 `vec_err_idata_inf_nan_t0` 诊断，输出符号和状态断言通过。`extra1.log` 24 项通过，含 5 个新增边界、18 个分块组合和 1 个载体越界防护检查。`boundary2.log` 的 2 项高页检查用稀疏映射，start=0/1，仅核对页 0、65535、65536 及输出。原全表检查和 10 个设备异常用例仍待上机，以上不能计作 48 例通过。
- `inst_v1.log` 另对 8×8、32×16、8×1024、64×63 的完整形状做软件功能检查，逐请求双参考、零行及 ring 检查通过。相对 CPU FP32 结果转 BF16 的元素差异依次为 0、0、14、11。模型时间不用于性能判定。未纳入后续实验版的验证数字。

本机已有 WSL 隔离环境的离线复核命令如下。模型命令仅供复核，需保留同一版工具包和仓库旁脚本。

```bash
export A5="$HOME/.cache/mojo-a5.Vv7T1WFi" EVI="$(cd ../a5-evidence && pwd)"
export RUN="$A5/cann/runtimes/x86_64-linux" SIM="$A5/cann/simulator/x86_64-linux/simulator"
export PATH="$A5/venv/bin:$A5/cann/cc/bin:$PATH" PYTHONPATH="$PWD:$A5"
export ASCEND_HOME_PATH="$RUN" TRITON_CACHE_DIR="$A5/clean1" ENABLE_PRINT_UB_BITS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u "$EVI/offline.py" compile
export LD_LIBRARY_PATH="$SIM/dav_3510/lib:$RUN/lib64:$RUN/devlib/linux/x86_64"
export ASCEND_TOOLKIT_HOME="$RUN" ASCEND_AICPU_PATH="$RUN" ASCEND_PROCESS_LOG_PATH="$A5/sim/log"
export CAMODEL_LOG_PATH="$A5/sim/simlog" STARS_LOG_PATH="$A5/sim/simlog"
cd "$A5/sim"
python -u "$EVI/offline.py" matrix
python -u "$EVI/offline.py" extra
python -u "$EVI/offline.py" boundary
```

## 真机复现与验收表

在独立的 Ascend 950 真机终端加载 CANN ≥9.2.0、torch-npu ≥2.10.0 和 Triton-Ascend 3.6.0，勿继承模拟器环境。使用同一张卡、无并发 profiling 的新目录。原高页测试单份 state 超过 8 GiB，CPU 还需容纳克隆和 FP64 参考。检查每个 pytest 的实际通过数、跳过和错误。

```bash
mkdir -p artifacts/c2
pytest -q tests/functions/test_compressor_from_projected.py
pytest -q tests/functions/test_compressor_from_projected_edges.py
P=tests/performance/functions/test_compressor_from_projected.py
pytest "$P" --perf-device 0 --perf-output artifacts/c2/suite.json
pytest "$P" --perf-device 0 --mojo-implementation torch -k decode --perf-output artifacts/c2/torch.json
python -m scripts.compressor.collect artifacts/c2/after --suite artifacts/c2/suite.json --warmup 5 --repeats 10
python -m scripts.compressor.report artifacts/c2/after
# 在安装了对应上游 fc871e304 的环境中另采现役对照
python -m scripts.compressor.collect artifacts/c2/before --suite artifacts/c2/suite.json --provider upstream --warmup 5 --repeats 10
python -m scripts.compressor.report artifacts/c2/after --before artifacts/c2/before
# 单份独立 CSV 的提取示例，次数必须与实际采集相符
python -m scripts.compressor.op_summary path/to/op_summary.csv --warmup 5 --repeats 10
```

[采集器](../scripts/compressor/collect.py) 每档单独调用 msprof，使用 seed=7、偶数起点、ring、连续页。测前按原套件策略刷新缓存，K2/K3 之间不刷新。保留原始 CSV、npu-smi、版本、命令及 profile.json。核查编译回调中的 phase、iteration、constants、key、cache_hit，分别统计冷缓存编译与缓存命中，测量期发生编译查找即拒绝汇总。另在同环境用 `strace -f -e trace=execve -o artifacts/c2/exec.log python -m scripts.compressor.collect artifacts/c2/audit --suite artifacts/c2/suite.json` 做独立进程审计，检索 ccec 和 C 源文件参数，保留完整记录。审计采集不用于计时。

[报告器](../scripts/compressor/report.py) 从原套件 JSON 读取现场 BF16 连续 copy_ 带宽，2²⁶ 个元素，热身 5 次，有效 30 次，读写双计。主指标取 op_summary 中两个同名 kernel 的 Task Duration(us) 各自算术均值，至少预热 2 次、有效 5 次。旧 profiler_span_us 只留作参考。K2 字节为 `10*T*D + 8*D*R*residual`，K3 为 `8*D*R*min(used,32)`。不额外计清零或重复计 K3 读。MBU 为 `bytes * 1e6 / mean_us / bandwidth_bytes_per_s`。A 同时要求 K2 不慢于向量化 torch 池化且同步墙钟 E2E 不慢于含清零、打包和更新的 eager 组合。B 要求 K3 不慢于预打包的同等 index_copy_。对照设备时间求两次标记间任务耗时之和，不含标记。任一项失败即该档失败。汇总输出 report.json 和 report.md，失败返回非零。

现场带宽、下表时间（上游→交付版，µs）、MBU 和结论均待采集。字节来自脚本公式。

| R×used / D | K2 字节 | K2 线 | K2 前→后 / MBU | K3 字节 | K3 线 | K3 前→后 / MBU | 结论 |
|---|---:|---|---|---:|---|---|---|
| 8×8 / 128 | 81920 | A | 待测 | 65536 | B | 待测 | 待测 |
| 32×16 / 128 | 655360 | A | 待测 | 524288 | B | 待测 | 待测 |
| 8×1024 / 512 | 41943040 | 60% | 待测 | 1048576 | B | 待测 | 待测 |
| 32×512 / 512 | 83886080 | 60% | 待测 | 4194304 | B | 待测 | 待测 |
| 8×8192 / 512 | 335544320 | 60% | 待测 | 1048576 | B | 待测 | 待测 |
| 256×128 / 512 | 167772160 | 60% | 待测 | 33554432 | 60% | 待测 | 待测 |
| 512×128 / 128 | 83886080 | 60% | 待测 | 16777216 | 60% | 待测 | 待测 |
| 64×63 / 512 | 20643840 | 50% | 待测 | 8388608 | B | 待测 | 待测 |

**Profiling 分析边界。** 软件指令记录显示 K2 有跨两行的 DMA、指数和双除法，尾块 K3 有分段及临时填充。上机后对小档核对启动与零填充占比，对长档检查向量流水和内存带宽，对多请求和尾块检查各核负载、回绕拷贝及缓存命中。每个失守项记录相对预算的超时量、原始 trace 和待验证原因。未经硬件采集不能据此声称加速或达标。

## PR 草稿

**标题**  `[Feat] support compressor_from_projected on Ascend 950.`

**正文**

PR559 提供了接口、参考和测试，A5 尚缺 Triton 分派。此变更新增向量化 C2 池化和 32 行 ring 更新，支持 gathered 前驱、无效页、64 位偏移及重复页有序写回。torch 参考延迟写回，保证后续请求看到入口历史。原精度和性能套件保持不变。

本地 38 项 CPU 检查通过，API 声明覆盖 115/115，16 个离线编译绑定通过。CANN 软件模型完成 37 个原用例、24 个补充检查和 2 个稀疏高页检查。命令、约束和验收表见本文件。发布前补齐 Ascend 950 原 48 例和新增 5 例真机结果、8 档 K2/K3 数据、上游对照、标定带宽、原始 op_summary、npu-smi、编译与稳定性记录。验收后按 triton-ascend-kernels 的 pooling 目录规范同步同一实现和套件，分别申请合入。
