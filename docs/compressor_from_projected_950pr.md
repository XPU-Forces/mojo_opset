# compressor_from_projected 在 Ascend 950PR 的真机复验

2026-12-30 · [受测提交 8469d64](https://github.com/xiaowei2025cqu23phy/mojo_opset/commit/8469d64f4896c99dc01acb3f29af4c5c138f4f7c) · [设计与历史验证](compressor_from_projected_a5.md) · [原始测量附件](compressor_from_projected_950pr.zip)

**原 48 例和新增 5 例全部通过。** 按 12 月 21 日任务书分别比较 K2 和 K3。套件默认每次刷 512 MiB 时，5/8 档通过，K2 三档未达 60%。用套件的 `--no-perf-flush-l2` 连续调用，8/8 档通过。任务书规定预热和有效次数，未指定是否刷 L2。两种条件分别标定、分别判定。保留 Draft，提交刷缓存的差距供验收方裁定。

## 环境与精度

- 单卡 NPU 0，`npu-smi 25.7.rc1.10` 报 Ascend950PR、健康 OK、HBM 131072 MiB。torch_npu 识别 `Ascend950PR_9579`，56 个 vector core、28 个 cube core、L2 128 MiB。自动检测为 `npu.a5.950pr`，显式选择 `npu.a5` / `triton`，分派到 `mojo_opset.kernels.npu_a5_triton.compressor`。
- Linux x86_64，主机内存 754 GiB，容器限额 64 GiB。使用镜像已有的 Python 3.11.15、torch 2.10.0+cpu、torch-npu 2.10.0.post7、Triton 和 Triton-Ascend 3.6.0、CANN 9.2.0、msprof 26.2.0、pytest 8.4.2。未更换系统包。设备属性查询有 507899 警告并回退到 `aclrtGetMemInfo`，另有三条 Triton 扩展弃用警告。
- 已合入 master `fb0ff78`，同时保留两项视觉插值和 compressor 登记。远端仓库从 Git bundle 克隆。首次用 Windows archive 核验，650 处 CRLF 差异均可由换行解释。改用 Git blob 字节校验，660/660 个文件在上机前和性能采集后均一致。两份套件 JSON 记录的提交均为 `8469d64` 且工作树干净。内核文件 SHA-256 为 `9c072529e8a1dbb9d266023823c0728abca0421d57ebc46a2a70cd0de36112f6`。

| 项目 | 设备 UTC 开始至结束 | pytest 时间 | 通过 | 失败 | 跳过 | 错误 |
|---|---|---:|---:|---:|---:|---:|
| 原精度套件 | 12:24:39–12:25:12 | 27.30 s | 48 | 0 | 0 | 0 |
| 新增边界套件 | 12:25:12–12:25:22 | 5.16 s | 5 | 0 | 0 | 0 |

两次进程均返回 0，JUnit 用例标识与起点版本相同。原套件的 `test_int32_page_boundary` 实际执行 18.52 s，B=65537、block=65536、D=512，检查完整状态。此时 cgroup 记录的历史高水位为 55,082,881,024 B，failcnt=0。保留 #559 的原断言、容差和跳过逻辑。

另外在同卡对拍 [vllm-ascend fc871e304 的原函数](https://github.com/vllm-project/vllm-ascend/blob/fc871e304/vllm_ascend/ops/triton/compressor/compressor_triton.py#L737-L827)。对照环境没有整套 vLLM，隔离目录仅补齐 `vllm.triton_utils` 的 triton/tl 导入和 `cache_config.STATE_RING_ROWS=32`。原文件 SHA-256 为 `0277b3037e4aa4810619acc4e1640b68c84c92e4aca41d88230e688b98a71d82`。8 档标准输入及两种宽度的奇数起点 ring、gathered 全有效、混合和全回退共 16 组，74,106,880 个 BF16 输出和 17,940,480 个 FP32 状态元素按位比较均无差异，gathered 未改动任何状态。两实现共 32 次 K2、20 次 K3，符合每个 ring 调用多一次写回的预期。该对照仅覆盖所列样本。双参考套件独立检查特殊值、无效页和大偏移。

## 编译与稳定性

独立进程用 `triton.knobs.compilation.listener` 和 `strace -f -s 3072 -e trace=execve,execveat` 记录。冷进程使用空的 `TRITON_CACHE_DIR`，回放进程复用同一目录。审计用 strace 仅解包在隔离区。审计耗时包括 Python、输入生成、编译、同步和检查，不能视为单个 kernel 耗时。

| 阶段 | K2 新编译 | K3 新编译 | 回放磁盘命中 | 触发条件 |
|---|---:|---:|---:|---|
| 八档 ring 首见 | 5 | 5 | 10 | 宽度、PAIRS / ROWS、K2 短循环多缓冲选项 |
| 额外形状与标量扰动 | 1 | 1 | 2 | 9×1001、D=128 首次用 PAIRS=16 且关闭多缓冲、ROWS=8 |
| gathered | 3 | 0 | 3 | GATHERED 切换及三组 D / PAIRS |
| 两个进程各重复 20×8 次 | 0 | 0 | 0 | 复用进程内对象，无新回调 |

冷进程 24.420 s，15 次未命中。回放 10.781 s，15 个键全部匹配并命中，重新编译 0 次。上述 15 次含首次构建，不应解读为每次调用都重新编译。改变 T、R、B 或最大长度而保持签名、分块和编译选项的探针未额外编译。两轮各 160 次热调用输出和状态逐位一致。正式两套性能采集的 32 次候选内核查找均在预热时命中，测量阶段无编译回调。

在被跟踪的进程树内，未见 `ccec` 或以 `.c` 结尾的源文件参数。冷进程有 4 次 `clang++`，输入为运行时工具及启动器的 C++ 文件，另有 BiShengIR 编译链活动。未将编译器子进程数等同于 Triton 变体数。正式测试与审计日志未检出 507014、507034 或编译器崩溃。

## 分 kernel 结果

[采集与计算代码](../scripts/compressor/) 使用原八档数据构造方式，seed=7，FP32 输入、BF16 输出、偶数起点、连续独立页。每档单独启动 msprof，对 `_pool_kernel`、`_cache_update_kernel` 各取 15 行 `Task Duration(us)`，前 5 行预热，后 10 行算术平均。两个阶段必须分别过线。不用套件的 `profiler_span_us` 评分。

- 套件 `copy_bandwidth` 连续拷贝 2²⁶ 个 BF16 元素，每次一读一写，5 次预热、30 次标定。两个模式分别运行原 Triton 性能套件，均 8 passed。torch 两个 decode 对照每轮 2 passed、6 deselected。套件退出成功只说明测量完成。
- 由脚本计算 K2 字节 `10TD + 8DR × residual`，本表 residual=0。K3 字节 `8DR × min(used,32)`，不重复计入 KV 和 scores 读取。清零开销不计入分子。MBU = 字节数 ÷ 秒数 ÷ 本轮标定带宽。数据可能命中片上缓存，该比例可超过 100%，不能据此推断物理 HBM 峰值。
- K2 的 8×8、32×16 要同时胜过或持平于 torch 向量化池化及同步端到端时间，64×63 要求 50%，其余档 60%。K3 的 256×128、512×128 要求 60%，其余对照预打包、相同目标槽的 `index_copy_`。表中上限为标定字节预算或同轮相对线。结果由未舍入均值判定。
- 设备相对线只累计两个边界标记之间的 torch 任务，不含标记。候选和对照在每次调用前采用同一刷新策略，K2 和 K3 之间不刷新。另起无 profiler 进程交替计时，从调用前同步到调用后同步。候选包含清零、池化和写回，eager 包含清零、池化、拼接和写回。按套件 E2E 策略两者都不强制刷 L2。

### 默认刷缓存 · 1435.6376 GB/s

| R×used / D | K2 字节 | K2 µs | MBU | K2 上限 µs | K3 字节 | K3 µs | MBU | K3 上限 µs | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 8×8 / 128 | 81920 | 4.3805 | 1.30% | 16.7367 | 65536 | 2.4285 | 1.88% | 4.4118 | 通过 |
| 32×16 / 128 | 655360 | 5.9096 | 7.72% | 22.0215 | 524288 | 2.6701 | 13.68% | 4.9858 | 通过 |
| 8×1024 / 512 | 41943040 | 50.9020 | 57.40% | 48.6927 | 1048576 | 2.8395 | 25.72% | 5.5096 | K2 未过 |
| 32×512 / 512 | 83886080 | 97.8644 | 59.71% | 97.3854 | 4194304 | 5.6222 | 51.96% | 11.8034 | K2 未过 |
| 8×8192 / 512 | 335544320 | 288.4007 | 81.04% | 389.5416 | 1048576 | 2.9604 | 24.67% | 5.4408 | 通过 |
| 256×128 / 512 | 167772160 | 179.9143 | 64.95% | 194.7708 | 33554432 | 18.5114 | 126.26% | 38.9542 | 通过 |
| 512×128 / 128 | 83886080 | 101.2184 | 57.73% | 97.3854 | 16777216 | 16.4606 | 71.00% | 19.4771 | K2 未过 |
| 64×63 / 512 | 20643840 | 27.1480 | 52.97% | 28.7591 | 8388608 | 12.9746 | 45.04% | 20.6358 | 通过 |

同步端到端均值（本实现 / eager）中，8×8 为 62.8593 / 97.9970 µs，32×16 为 70.7431 / 125.5505 µs，均通过。

### 连续调用 · 1433.6856 GB/s

| R×used / D | K2 字节 | K2 µs | MBU | K2 上限 µs | K3 字节 | K3 µs | MBU | K3 上限 µs | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 8×8 / 128 | 81920 | 3.7669 | 1.52% | 11.6888 | 65536 | 2.3463 | 1.95% | 2.9926 | 通过 |
| 32×16 / 128 | 655360 | 5.4435 | 8.40% | 17.2771 | 524288 | 2.4830 | 14.73% | 3.4588 | 通过 |
| 8×1024 / 512 | 41943040 | 12.8314 | 228.00% | 48.7590 | 1048576 | 2.7166 | 26.92% | 3.2895 | 通过 |
| 32×512 / 512 | 83886080 | 27.1133 | 215.80% | 97.5180 | 4194304 | 4.1480 | 70.53% | 5.1809 | 通过 |
| 8×8192 / 512 | 335544320 | 240.5286 | 97.30% | 390.0719 | 1048576 | 2.8206 | 25.93% | 3.3253 | 通过 |
| 256×128 / 512 | 167772160 | 116.2141 | 100.69% | 195.0360 | 33554432 | 20.5698 | 113.78% | 39.0072 | 通过 |
| 512×128 / 128 | 83886080 | 34.6285 | 168.97% | 97.5180 | 16777216 | 9.0437 | 129.40% | 19.5036 | 通过 |
| 64×63 / 512 | 20643840 | 12.9090 | 111.54% | 28.7983 | 8388608 | 6.0752 | 96.31% | 6.4707 | 通过 |

同步端到端均值（本实现 / eager）中，8×8 为 65.6856 / 104.1884 µs，32×16 为 70.5357 / 126.1313 µs，均通过。

## 优化前后与瓶颈

下表为同卡默认刷新条件下的均值，单位 µs。“旧版”是收到的 `f333a31`，“上游”是上述 `fc871e304` 对照。保留起点整轮结果，上游和旧版共用起点夹具的 1445.3588 GB/s。合入 master 后交付版重新标定为 1435.6376 GB/s。逐项比较的是原始设备时间，带宽仅用于各自的达标判定。三者分别通过 1、1、5 档。

| R×used | 上游 K2 | 旧版 K2 | 当前 K2 | 上游 K3 | 旧版 K3 | 当前 K3 | 旧版 → 当前 K3 加速 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8×8 | 4.1317 | 3.1918 | 4.3805 | 3.8477 | 4.8484 | 2.4285 | 2.00× |
| 32×16 | 6.7567 | 5.0390 | 5.9096 | 6.1507 | 6.1945 | 2.6701 | 2.32× |
| 8×1024 | 56.4143 | 50.9674 | 50.9020 | 5.5929 | 5.3058 | 2.8395 | 1.87× |
| 32×512 | 106.5449 | 99.1297 | 97.8644 | 11.2898 | 7.6375 | 5.6222 | 1.36× |
| 8×8192 | 331.2697 | 290.0380 | 288.4007 | 5.8330 | 5.8244 | 2.9604 | 1.97× |
| 256×128 | 194.3103 | 175.6366 | 179.9143 | 67.0565 | 23.0962 | 18.5114 | 1.25× |
| 512×128 | 182.6086 | 105.1945 | 101.2184 | 85.8387 | 17.5317 | 16.4606 | 1.07× |
| 64×63 | 29.6063 | 29.5121 | 27.1480 | 19.0816 | 11.6853 | 12.9746 | 0.90× |

K3 在 7 档缩短，两个 decode 约为旧版的 1/2 和 1/2.32。64×63 的 K3 多用 1.2893 µs，仍比相对线快 7.6612 µs。同档 K2 少用 2.3641 µs，整档过线。小档 K2 和 256×128 的 K2 也有回退，均保留在表内。

七个候选在隔离副本上各自通过原 48 例和新增 5 例，再按相同初始标定和默认缓存策略测八档。附件的 `diagnostics/candidates.json` 保留各版源码摘要、用例数和完整分项结果。

| 候选 | 修改与取舍 | 默认通过档数 |
|---|---|---:|
| v1 | 连续读入完整对并在 UB 切分。K3 按一轮核数选择小请求的行块。K3 全部过线 | 4 |
| v2 | 改按连续 tile 区间分工并节约 UB，未改善档数 | 4 |
| v3 | [SIMT-only 缓存修饰符](https://triton-ascend.readthedocs.io/en/latest/python-api/generated/triton.language.load.html) 实验，短预填充仍慢，放弃 | 4 |
| v4 | K2 单次检查页序，K3 复用标志。中预填充临界过线，后续运行存在波动 | 5 |
| v5 | K2 短循环关闭多缓冲，K3 拆分有序和共享页路径，扩大单块上限。尾块过线 | 5 |
| v6 | K2 直接给出合法尾段，K3 复用源行、页号、首槽和行数。连续调用仍有尾块失守 | 5 |
| v7 | 一轮到两轮请求之间以条带均衡 K3。连续调用诊断全过，整理后交由正式提交复验 | 5 |

另有一次临时分块扫描因脚本缩进失败，未产生性能数据。修正后在独立目录重跑，未以该失败轮次计算均值。

### 默认模式的三项差距

另开 `PipeUtilization` 与 `L2Cache` 采集，各档 8 次调用，去掉前 3 次。下表的时间差来自正式测量，计数器来自独立采样。向量核搬入与向量计算可以重叠，比例不能相加。

| K2 | 超时 µs | AIV MTE2 占比 | AIV 向量计算占比 | 简化流式加法 µs | 同布局 softmax µs |
|---|---:|---:|---:|---:|---:|
| 8×1024 | 2.2093 | 90.76% | 18.10% | 50.4687 | 51.0460 |
| 32×512 | 0.4790 | 87.78% | 19.14% | 95.9114 | 96.3064 |
| 512×128 | 3.8330 | 73.04% | 17.08% | 99.7497 | 100.3651 |

独立的 `diagnostics/stream/bound.py` 在 56 核、每平面 2048 元素下保持相同输入输出流量，去掉请求解析和 ring，用四项相加或原配对公式处理连续数据，均取 5+10 次。这是诊断对照，不代表硬件理论下界。三档的 AIV 读 L2 victim 计数均值分别约 262148、511729、524379。结合刷新前后的时间差、搬入占比和简化计算结果，瓶颈更可能在数据搬入和替换。窄宽度请求数多，元数据与循环调度也有开销。现有计数无法独立归因每一微秒。

后续优先验证连续请求的批量元数据读取能否减轻窄宽度调度负担，保留无序页的原路径。中预填充距门槛仅差约 0.5 µs，宜用独立多轮采集观察波动。短预填充应先验证目标编译器对流式读取的支持和实际 L2 替换量，再决定是否改变数据路径。不得更改归一化顺序、压低标定值或舍弃失败样本。

## 复现与证据

在仓库根目录、独占的 Ascend 950 环境执行。下例使用镜像已有解释器。所有输出都写入新目录。两次 `report` 只要存在失守项就退出 1，以下循环打印该状态并保留 JSON。若报告没有生成则停止。

```bash
set -eo pipefail
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export PATH="/usr/local/python3.11.15/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/python3.11.15/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
run=$(mktemp -d "$PWD/c2-evidence-XXXXXXXX")
npu-smi info > "$run/npu-smi.txt"
git rev-parse HEAD > "$run/sha"
sha256sum mojo_opset/kernels/npu_a5_triton/compressor.py > "$run/tested.sha256"
target=(--mojo-target npu.a5 --mojo-implementation triton)
for which in original edges; do
  t=tests/functions/test_compressor_from_projected.py
  if [ "$which" = edges ]; then t=tests/functions/test_compressor_from_projected_edges.py; fi
  python3 -m pytest -q "$t" "${target[@]}" -s -vv -ra --durations=10 -p no:cacheprovider \
    --junitxml="$run/$which.xml" 2>&1 | tee "$run/$which.log"
done
p=tests/performance/functions/test_compressor_from_projected.py
for mode in default continuous; do
  flags=()
  if [ "$mode" = continuous ]; then flags=(--no-perf-flush-l2); fi
  python3 -m pytest -q "$p" --perf-device 0 "${target[@]}" "${flags[@]}" \
    --perf-output "$run/$mode-suite.json" -p no:cacheprovider -s -vv -ra --junitxml="$run/$mode-suite.xml"
  python3 -m scripts.compressor.collect "$run/$mode" --suite "$run/$mode-suite.json" --warmup 5 --repeats 10
  rc=0
  python3 -m scripts.compressor.report "$run/$mode" || rc=$?
  echo "$mode gate exit $rc"
  test -s "$run/$mode/report.json"
  python3 -m pytest -q "$p" --perf-device 0 --mojo-target npu.a5 --mojo-implementation torch \
    -k decode "${flags[@]}" --perf-output "$run/$mode-torch.json" -p no:cacheprovider -s -vv -ra \
    --junitxml="$run/$mode-torch.xml"
done
sha256sum -c "$run/tested.sha256"
```

附件只含文本。默认模式 `report` 返回 1，连续模式返回 0。CPU 可解压后核对校验清单并从 CSV 重算。例中先核对原始文件，重算时会在解压目录中重写汇总文件。

```bash
pack=$(mktemp -d)
python3 -m zipfile -e docs/compressor_from_projected_950pr.zip "$pack"
(cd "$pack" && sha256sum -c SHA256SUMS)
python3 -m scripts.compressor.report "$pack/final/default" --before "$pack/before/mojo" || echo "default gate exit $?"
python3 -m scripts.compressor.report "$pack/final/continuous"
python3 -m scripts.compressor.report "$pack/final/default" --before "$pack/before/vllm" || echo "default gate exit $?"
```

独立编译审计使用同一个新 Triton 缓存目录，两次启动不同 Python 进程。下列命令需要可用的 strace。上游对照另需可导入前述精确源文件和两处依赖，采集时指定 `--provider upstream`，使用相同套件 JSON。

```bash
export TRITON_CACHE_DIR="$run/audit-cache"
mkdir "$TRITON_CACHE_DIR"
for mode in cold replay; do
  strace -f -s 3072 -e trace=execve,execveat -o "$run/$mode.exec" \
    python3 "$pack/audit/audit.py" "$run" "$mode" > "$run/$mode.log" 2>&1
done
python3 "$pack/diagnostics/direct.py" "$run"
python3 -m scripts.compressor.collect "$run/upstream" --suite "$run/default-suite.json" \
  --provider upstream --warmup 5 --repeats 10
```

### 本地复核

- Windows 执行 `python -m unittest tests.cpu.test_compressor_msprof -v`，8 项通过，包括拒绝套件与采集器缓存策略不一致，以及拒绝跨策略比较。
- WSL 的 Python 3.12.16 执行 `python -m pytest -q tests/cpu/test_compressor.py tests/cpu/test_compressor_msprof.py`，39 项通过，含上述 8 项。执行 `python .github/scripts/check_api_coverage.py`，API 声明 138/138，收集 5416 项，未将收集数作为通过数。Ruff check 和 format --check 检查本轮 7 个 Python 文件通过。
- `git diff --exit-code dc51e4f -- tests/functions/test_compressor_from_projected.py tests/performance/functions/test_compressor_from_projected.py` 无差异。附件 `diagnostics/schedule_check.py` 枚举 2880 组 K3 调度，检查网格上限、分块和尾行唯一覆盖。

### 数据位置

- 附件 `compressor_from_projected_950pr.zip` 的 SHA-256 为 `bbd2b69caf8137182a6a9eacf234347e5cb9674c2791a4aff09268bb33016391`。解压后 `SHA256SUMS` 覆盖其余 222 个文件。`final/{default,continuous}` 与 `before/{mojo,vllm}` 各含 8 份原始 CSV、npu-smi、标定 JSON、逐档样本和采集命令。另有流式诊断与 v1 的两份计数器 CSV，共 35 份。`audit/` 保存逐事件记录、跟踪摘要和复现脚本。
- 远端私有原始材料位于 `/workspace/a5-codex/evidence/`。起点见 `base`、`recheck`、`baseline`、`reference`，候选见 `v1` 至 `v7`。正式结果见 `final`，另有 `k2-control` 和 `controls`。各阶段保存 stdout、退出码、起止时间、命令。含环境路径的完整跟踪保留在私有归档。
- 同卡追加采集的 `controls` 已出现 `perf.done`。断线前已核对直接对拍与计数器结果。中转断开后未取回这份追加包，表格用已保存且重算过的起点全量 CSV。附件中的直接对拍脚本可用于复跑，追加计数器原始数据仍在远端。另一个 36 组请求调度压力检查已启动，未取得退出状态，不计为通过。
- 完整本地证据位于仓库旁 `../a5-evidence/950pr-20261230-f333a31/`，包含下列已按远端 SHA-256 核验的归档。

| 私有归档 | SHA-256 |
|---|---|
| `first.tar.gz` | `4e06533c630ba89b27544d9e1e66cb0f7aab20e0e6f27acab809e97389d410c8` |
| `tuning-a.tar.gz` | `4209136d1d83da72becd2fe8c9752b29b8dea9dea908985dbaa50797a67da941` |
| `tuning-b.tar.gz` | `3c59a42faec0c93deb6194a7bcb5c40e2fba14b9c7f65b04d5045d8a453a5372` |
| `tuning-c.tar.gz` | `4063e5dd95d6c613807ce1c1fedf58b54f3782f7b949e2f95e949cb9dc0bfb1d` |
| `accepted.tar.gz` | `6934b36981defbdd40ca5c6da958e3d1071de9a044e021f8b5f1fb19735726e1` |
