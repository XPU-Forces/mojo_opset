# Ascend 910B3（补充验证，非 A5 验收）

2026-12-21 · [PR #623](https://github.com/XPU-Forces/mojo_opset/pull/623) · `compressor_from_projected`

**修复后 910B3 真机通过 53/53 例，失败、跳过、错误均为 0。** 首轮有 7 例输出错误。两轮在同一台机器上串行运行，使用不同的源码目录和编译缓存。`--mojo-target npu.a5` 用于选择本 PR 的 Triton 实现，实际硬件为 910B3。Ascend 950 的精度、稳定性、JIT 重编译次数和性能仍待[真机验收](compressor_from_projected_a5.md)。

## 两轮精度结果

首轮使用 [b27b5b5](https://github.com/xiaowei2025cqu23phy/mojo_opset/commit/b27b5b5438bdee2f5bd462118ffa39326ca5cea4)。回归使用 [924fe7f](https://github.com/xiaowei2025cqu23phy/mojo_opset/commit/924fe7f57632c6381c84ec2221c855ed0ff0cb26) 的 Git 文件树 `3f679ee5b1a5a6b150739639915318187ce293e2`，提交后已比对树 ID。两轮的测试文件哈希、JUnit 中全部 53 个节点和顺序一致，没有筛选、重试单例或调整断言、容差和跳过条件。

| 版本与套件 | 开始至结束（UTC，12 月 21 日） | 通过 | 失败 | 跳过 | 错误 | pytest 秒 | 进程墙钟秒 | 退出码 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 首轮 · 原 48 例 | 14:02:24–14:04:23 | 41 | 7 | 0 | 0 | 100.69 | 119.044 | 1 |
| 首轮 · 新增 5 例 | 14:04:23–14:04:57 | 5 | 0 | 0 | 0 | 18.10 | 33.561 | 0 |
| 修复 · 原 48 例 | 14:10:11–14:11:49 | 48 | 0 | 0 | 0 | 82.41 | 98.173 | 0 |
| 修复 · 新增 5 例 | 14:11:49–14:12:23 | 5 | 0 | 0 | 0 | 18.51 | 33.226 | 0 |

- 两轮 `test_int32_page_boundary` 均通过，实际执行 `B=65537, block=65536, D=512` 的全表高页用例。补充套件覆盖共享页与大位置、页顺序异常、空 gathered 与掩码尾部、FP32 位模式和 BF16 舍入。
- 每次 pytest 各有 1 条 `torch_npu` 的 `libop_plugin_atb.so` 文件属主不匹配警告。保留原环境和权限，四次运行均完成。表中耗时来自 pytest 摘要与 Bash `time`，包含框架与测试开销。本轮没有采集 `msprof`，不能从两轮耗时推断 kernel 加速比或 MBU。
- 重新连接前的人工冒烟 `test_ring_path[d128-r4-u1]` 为 1 passed，45.6 s。它已包含在原 48 例中，不额外计数。此前 SSH 超时的尝试未启动 pytest。

## 首轮失败与修复依据

7 例均触发 `out` 的双参考 Tier 1 断言。`test_gathered_path` 在 D 为 128 和 512 时各有 `mixed-u33`、`mixed-u1`、`ring-u64` 三例失败，另一例为 `test_odd_start_gathered_fallback`。这些用例都需要在奇数起点读取 ring 前驱。首轮日志中原套件两次、补充套件一次出现以下编译诊断，pytest 仍继续执行。

```text
compressor.py:75:23: error: Currently ptr type from different source not supported
```

原 K2 先把 `history` 设为 ring 地址，再根据索引切换到另一个分配区 `prev`，最后统一加载。这种跨来源的指针选择在本机 Triton-Ascend 3.2.1 上出现兼容性问题。修复将两次加载放进各自分支，有效索引只读 gathered，否则只读旧 ring。分支汇合时传递已读取的值。K3、成对 softmax、BF16 转换、调度和参考实现均未改动。同环境全量重跑后，上述诊断和 7 个精度失败均消失。未据此推断其他编译器版本也有相同问题。

## 实测环境与复现

| 项目 | 两轮记录 |
|---|---|
| 主机与设备 | CANNLab，aarch64 Linux，122 GiB RAM，Ascend 910B3，NPU 1 / Chip 0，65536 MiB HBM，健康状态 OK |
| 运行时 | npu-smi 25.5.0，CANN 9.0.0，Python 3.11.4，pytest 8.3.2 |
| 框架与编译器 | torch 2.7.1+cpu，torch_npu 2.7.1.post4，triton 3.5.0，triton-ascend 3.2.1 |

在独立目录中解包对应 Git 快照到 `tree/`，在包含 `tree/` 的运行目录执行下列 Bash 命令。每轮使用新目录。原始 `run.sh` 另记录环境、进程耗时及运行前后的源码校验。

```bash
umask 077
root="$PWD"
mkdir -p "$root/records" || exit 1
export HISTFILE=/dev/null
source "$HOME/.bashrc"
source "$HOME/Ascend/cann-9.0.0/set_env.sh" || { echo 'CANN source failed'; exit 82; }
cd "$root/tree" || exit 83
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export PYTHONUSERBASE="${PYTHONUSERBASE:-$HOME/.local}"
export HOME="$root/runtime/home" XDG_CACHE_HOME="$root/runtime/cache" TMPDIR="$root/runtime/tmp"
export TRITON_CACHE_DIR="$root/runtime/triton" ASCEND_PROCESS_LOG_PATH="$root/runtime/log" ASCEND_CACHE_PATH="$root/runtime/ascend_cache"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$TRITON_CACHE_DIR" "$ASCEND_PROCESS_LOG_PATH" "$ASCEND_CACHE_PATH" || exit 84
log="$root/records"
export PYTHONUNBUFFERED=1
export TIMEFORMAT='wall_s=%3R user_s=%3U sys_s=%3S'
for suite in tests/functions/test_compressor_from_projected.py tests/functions/test_compressor_from_projected_edges.py; do
 name="$(basename "$suite" .py)"
 cmd=(python3 -m pytest -q "$suite" --mojo-target npu.a5 --mojo-implementation triton -s -vv -ra --durations=10 -p no:cacheprovider --junitxml="$log/$name.xml")
 printf '%q ' "${cmd[@]}" > "$log/$name.command"
 printf '\n' >> "$log/$name.command"
 date -u -Iseconds > "$log/$name.start"
 echo "BEGIN $(cat "$log/$name.start") $name"
 { time "${cmd[@]}" > "$log/$name.log" 2>&1; } 2> "$log/$name.time"
 rc=$?
 echo "$rc" > "$log/$name.exit"
 date -u -Iseconds > "$log/$name.end"
 echo "END $(cat "$log/$name.end") $name rc=$rc"
 cat "$log/$name.time"
 tail -n 6 "$log/$name.log"
done
```

## 证据与校验

两轮分别保留在 `~/compressor_test/pr623-b27b5b5-zYBh57vv/` 和 `~/compressor_test/pr623-regression-3f679ee5b1/`。各目录包含 `run.sh` 和 `records/`，后者保存 `environment.txt`、`sources.sha256`、`archive.sha256`、`runner.log`、`npu-after.txt` 及按测试文件命名的 `.command/.start/.end/.time/.exit/.log/.xml`。已备份两轮运行脚本和原始记录。以下为完整 pytest 日志的 SHA-256，可在各轮目录执行 `sha256sum records/test*.log` 核对。

| 版本与套件 | SHA-256 |
|---|---|
| 首轮 · 原套件 | `5a9f585a324caaecf18c91a8d7bc8ba7f5fd1a43b9cbf3d24aa5ac52a258a1af` |
| 首轮 · 补充 | `dc21e7ae776664c7303914d3729b5119dc2b0fcd6a790db35fe3630dc0454793` |
| 修复 · 原套件 | `f0b588a3dbca95ad8d679ac5b1fc40fb68252d2c494e9527b9b5019acd565dac` |
| 修复 · 补充 | `6ab37b9830ff320ed9f2432440e9a747faf91db1697fa96a3c2f2499fe8d2f69` |

修复后实测的 `mojo_opset/kernels/npu_a5_triton/compressor.py` 的 SHA-256 为 `082421941df4f4577e0b15192eaaf91d9bab7b32d7c166a25688fc5204429369`。可用 `git show 924fe7f:mojo_opset/kernels/npu_a5_triton/compressor.py | sha256sum` 在 Bash 中核对。两轮测试前后均校验了 kernel 和两个测试文件。

## 修复版的本地复核

- WSL 下 `python -m pytest -q tests/cpu/test_compressor.py tests/cpu/test_compressor_msprof.py` 通过 38 项，含 3 条依赖弃用警告。Windows 单独运行 `python -m unittest tests.cpu.test_compressor_msprof -q` 通过其中 7 项。`python .github/scripts/check_api_coverage.py` 的 API 声明覆盖 129/129，收集 5073 个测试。Ruff 检查与格式检查通过。
- 同一份 kernel 源文件在 Triton-Ascend 3.6.0 / CANN 9.2.0 下，以 `Ascend950PR_9579` 为目标离线编译了 10 个 K2 和 6 个 K3 绑定。另用 `dav_3510` 软件模型（自报 `Ascend950PR_9589`）和原双参考检查定向复跑首轮失败的 7 例，全部通过。此前设计文档中的完整软件模型记录属于修复前版本。本次未重跑完整软件模型，也未在 950 真机执行。
