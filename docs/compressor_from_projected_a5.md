# compressor_from_projected 的 Ascend 950 适配与验证

按 2026-12-21 任务书分别验收 K2 和 K3。当前实现 `8469d64` 在 Ascend 950PR 上通过了 48 个原用例和 5 个新增用例，默认刷缓存下仍有三档 K2 未达线。见 [950PR 实测报告与原始数据](compressor_from_projected_950pr.md)、[910B3 历史补充报告](compressor_from_projected_910b3.md) 和 [PR #623](https://github.com/XPU-Forces/mojo_opset/pull/623)。

## 问题与设计

PR559 已有公开函数、torch 登记和两套测试，缺少 A5 实现及分派。上游 [投影后入口与两个 kernel](https://github.com/vllm-project/vllm-ascend/blob/fc871e304/vllm_ascend/ops/triton/compressor/compressor_triton.py#L737-L827) 依赖 vLLM，按单对和单行调度。这里按[调用方](https://github.com/vllm-project/vllm-ascend/blob/fc871e304/vllm_ascend/models/deepseek_v41/compressor.py#L57-L74)的 token 对齐契约独立实现。投影、RMSNorm 和 PCP 的全局尾部回写仍由外部负责。参考了 [Triton-Ascend 3.6 向量算子指南](https://triton-ascend.readthedocs.io/en/v3.6.0/programming_guide/vector_operator.html) 和 [优化指南](https://triton-ascend.readthedocs.io/en/v3.6.0/programming_guide/performance.html)。另查阅了公开 PR 的工程经验，包括 [#622](https://github.com/XPU-Forces/mojo_opset/pull/622) 的回绕与大页测试注意事项，未移用其实现或性能数字。

- [函数入口](../mojo_opset/functions/compressor.py) 的签名、参数校验和 torch OPS 保持原样。校验 dtype、形状、连续性、同设备、可选参数配对及启动边界后才分派。新增 A5 OPS 和 YAML 绑定。[实现](../mojo_opset/kernels/npu_a5_triton/compressor.py) 直连 Triton，本地固定 `STATE_RING_ROWS=32`，无 vLLM 和 torch_npu 导入。host 只使用形状和标量。先执行一次 `out.zero_()` 并返回同一 storage。T、R 或最大长度为零，或 B≤1 时不发 K2/K3。
- K2 在设备读取 metadata 第 0、1、3、4 行。非法页、非正长度、超过上界或越出输入行范围的请求在访问历史和投影前退出。奇数 start 只有第 0 条分带读取前驱，优先选合法 gathered 行，-1 回退到旧 ring 的 `(start-1)%32`。不构造 base−1。完整分块对每个输入一次读入相邻的两行，在 UB 用 `extract_slice` 分成两组，余块按行距 2D 掩码读取，在 FP32 中依次求最大值、两个指数、和、两次归一化、乘积及和，最后转一次 BF16。保留 Inf/NaN 算术传播，不改写成 sigmoid。只写全局奇数位置，末尾不足一对不写。尾块采用前缀掩码，起始地址有效，编译 IR 中为裁剪后的 DMA 子视图。
- K3 和 K2 同流顺序提交，gathered 即使全为 -1 也不启动 K3。只搬运最后 `min(used,32)` 行。先分别对 start 和 tail 取模，避免二者相加溢出。完整块直接写 KV 和 scores 两个半行，回绕块拆成两段有界拷贝。全程不变换 FP32 数值。页号、输入基址和 metadata 行距在乘法前扩展为 INT64。D=512 时第 65536 页首元素偏移为 2³¹。
- 页号严格递增时并行写不同请求和互斥槽。K2 最后一个 program 按 256 个相邻比较一组检查此条件，掩码外用 0 和 1。严格递增只是无重复的充分条件。无法证明时，按 `block % programs` 指定唯一写者，按请求顺序处理，后请求仅覆盖其触及的槽。代价是乱序表需各核扫描请求。输入请求在输出载体中的区间按调用方约定互不重叠。原 torch 循环可能让同页的后请求读到新状态，已仅将写回延迟至全部读取之后。torch 参考保留原有 host 循环，A5 路径无此同步。

K2 和 K3 共享的 INT64 临时区有 `1 + 4R` 个元素，首项为页序标志，其后是每请求的源行、页号、起始槽和行数。每请求的第 0 条带是该记录的唯一写者。无效请求写入零行数和页号 0，K3 的拷贝循环不执行。每个槽由唯一条带覆盖，回绕时两段总长度不超过 32。gathered 分支在编译期移除全部临时区访问，调用者也不分配临时区。将页检查结果从 K2 传给 K3 的思路受 [#608 的公开说明](https://github.com/XPU-Forces/mojo_opset/pull/608) 启发。此处沿用本实现的严格递增判定和重复页所有者规则。

## 调度和编译

950PR 实机报告 56 个 vector core、128 MiB L2。CANN 9.2.0 的 `Ascend950PR_9579.ini` 列出每核 253952 B UB。无 dot，运行时采用调用方传入的核数。所有分块按 D 和任务规模在 host 选择，实际长度、页号与前驱索引在设备侧读取。

- K2 的 `_plan` 以请求数、最大配对数、核数和 UB 上限选择 PAIRS。每个 FP32 平面最多 8 KiB。条带数同时受分块数、核数与请求数的最大公因数及约四轮调度限制。当 `pairs > 2 * stripes * chunk` 时启用多缓冲，短循环减少流水线启动开销。
- K3 的 `_tail_schedule` 让少量请求分摊空闲核，密集批次通常每请求一个任务。请求数在一到两轮之间时，将尾部再分带，避免少数核承担两整页。每个 FP32 输入块最多 32 KiB，`ROWS * D <= 4096` 时启用多缓冲。网格不超过 num_cores。

| 参数 | K2 | K3 |
|---|---|---|
| 编译期 | D、RING=32、RATIO=2、PAIRS、GATHERED，内部页检查 CHECK=256 | D、RING=32、ROWS |
| D=128 的可选行块 | PAIRS ∈ {1,4,16} | ROWS ∈ {1,2,4,8,16,32} |
| D=512 的可选行块 | PAIRS ∈ {1,4} | ROWS ∈ {1,2,4,8,16} |
| `do_not_specialize` | tokens、requests、blocks、max_query_len、gathered_rows、stripes | requests、stripes |

这些是可选值。是否出现新编译还取决于缓冲选项、签名、目标、源码和缓存。实测冷启动、回放和热循环见 [950PR 报告](compressor_from_projected_950pr.md)。早期离线绑定数只对当时的内核有效。

## 早期本地验证记录

下列命令和数字保留自首次提交 `7dd8427` 之前的开发记录。后续 `924fe7f` 的前驱修复见 [910B3 报告](compressor_from_projected_910b3.md)。本次优化后的真机结果单独记录。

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
- CANN dav_3510 软件模型自报 950PR_9589，默认按 56 核规划，部分边界另指定核数。模型适配器替换传输与 launch，沿用原用例数据和断言。`matrix1.log` 37 项通过，含 12 ring、12 gathered、2 大均值和 11 个边界。注入 Inf 时模型记录 `vec_err_idata_inf_nan_t0` 诊断，输出符号和状态断言通过。`extra1.log` 24 项通过，含 5 个新增边界、18 个分块组合和 1 个载体越界防护检查。`boundary2.log` 的 2 项高页检查用稀疏映射，start=0/1，仅核对页 0、65535、65536 及输出。当时的模型未覆盖全表检查和 10 个设备异常用例。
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

## 真机复现

[实测报告](compressor_from_projected_950pr.md) 给出了完整命令和逐档结果。[采集器](../scripts/compressor/collect.py) 每档单独调用 msprof，使用 seed=7、偶数起点、ring 和连续页。采集器从套件 JSON 读取 profiler 的刷新字节数，在每次调用前为候选和 torch 使用同一策略，K2 和 K3 之间不刷新。独立进程交替执行同步的端到端对照。

[汇总器](../scripts/compressor/report.py) 检查硬件、标定、源码、预热次数和测量期编译事件，拒绝混合不同缓存条件。分项判定失败时仍保留 `report.json` 和 `report.md` 并返回 1。单份 CSV 可用下列命令查看，次数须与采集一致。

```bash
python -m scripts.compressor.op_summary path/to/op_summary.csv --warmup 5 --repeats 10
```
