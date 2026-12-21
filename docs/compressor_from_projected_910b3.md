# Ascend 910B3（补充验证，非 A5 验收）

2026-12-21 · [PR #623](https://github.com/XPU-Forces/mojo_opset/pull/623) · `compressor_from_projected`

**目前只有一项此前人工冒烟通过的记录。本轮在 SSH 握手阶段超时，未在 910B3 启动 pytest。** 不能据此确认完整精度、稳定性或带宽表现，Ascend 950 验收仍见 [A5 设计与验收表](compressor_from_projected_a5.md)。

## 设备与已有记录

以下环境和冒烟结果来自此前人工运行记录。本轮没有取得远端版本输出、快照哈希或原始 pytest 日志。

| 项目 | 记录 |
|---|---|
| 设备与主机 | CANNLab Ascend 910B3，aarch64 Linux，122 GB RAM |
| 运行环境 | Python 3.11.4，CANN 9.0.0 |
| 框架 | torch 2.7.1+cpu，torch_npu 2.7.1.post4 |
| 编译器包 | triton 3.5.0，triton-ascend 3.2.1 |

此前的人工命令如下。显式指定 `npu.a5` 用于选择本 PR 的实现，物理设备仍为 910B3。

```bash
python3 -m pytest -q "tests/functions/test_compressor_from_projected.py::test_ring_path[d128-r4-u1]" --mojo-target npu.a5 --mojo-implementation triton -s
```

| 检查 | 通过 | 失败 | 跳过 | 错误 | 运行耗时 |
|---|---:|---:|---:|---:|---|
| 此前人工冒烟，原套件中的 1 例 | 1 | — | — | — | 45.6 s |
| 本轮原 48 例，含 block=65536 | 未运行 | — | — | — | — |
| 本轮新增 5 例 | 未运行 | — | — | — | — |

“—”表示未取得对应统计。45.6 s 是该次 pytest 的运行记录，不能用作 kernel 耗时。冒烟用例的 4 个请求均从位置 0 开始且各有 1 个 token，覆盖未配对行清零与单行 ring 更新，没有完成的池化对。它无法验证 K2 加权计算、gathered、跨页边界或回绕。未采集性能数据。

## 本轮连接与本地核对

北京时间 2026-12-21 21:33 至 21:36，首次通过配置的 SSH 别名连接，进程退出码 1，无远端输出。本机回环隧道端口显示 LISTENING。沿用别名指定的主机、端口、用户及身份文件，直连本地转发端口重试一次，连接超时上限 18 秒，退出码 1。关键诊断如下。

```text
Connection timed out during banner exchange
```

未收到 SSH 服务端标识，远端命令未执行。现有信息无法区分隧道转发问题和远端服务问题。没有设备编译或算子执行错误可供判断。未更改远端环境、配置或测试。

合并 master 后的本地提交 [7622df3](https://github.com/xiaowei2025cqu23phy/mojo_opset/commit/7622df3104bd8117268e6aa5c59ac6435af0d194) 保留了 [7dd8427](https://github.com/xiaowei2025cqu23phy/mojo_opset/commit/7dd8427eee249694f6cffd80673c5c09316bf391) 的 kernel 和测试文件。WSL CPU 回归 38 项通过，API 声明覆盖 129/129。本地仅收集两份设备套件，确认 48 + 5 个节点，未将收集结果计入设备通过数。

## 连接恢复后的复核命令（本轮未执行）

在已包含仓库快照的隔离目录下执行。先记录文件哈希和设备版本，再分别保存两次 pytest 的完整输出、耗时、退出码和 JUnit 计数。高页测试的单个 FP32 state 超过 8 GiB，完整参考还需额外的克隆和 FP64 内存。

```bash
source ~/.bashrc
source ~/Ascend/cann-9.0.0/set_env.sh
cd "$HOME/compressor_test" || exit 1
original=tests/functions/test_compressor_from_projected.py
edges=tests/functions/test_compressor_from_projected_edges.py
test -f "$original" && test -f "$edges" || exit 1
run=$(mktemp -d "$PWD/910b3-XXXXXXXX") || exit 1
export PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR="$run/triton" XDG_CACHE_HOME="$run/cache"
export ASCEND_PROCESS_LOG_PATH="$run/log" TMPDIR="$run/tmp"
mkdir -p "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$ASCEND_PROCESS_LOG_PATH" "$TMPDIR"
{
    date -u
    uname -m
    free -h
    npu-smi info
    python3 -V
    python3 -m pip show torch torch-npu triton triton-ascend | grep -E '^(Name|Version):'
    sha256sum mojo_opset/kernels/npu_a5_triton/compressor.py "$original" "$edges"
} > "$run/environment.txt" 2>&1
for suite in "$original" "$edges"; do
    name=$(basename "$suite" .py)
    cmd=(python3 -m pytest -q "$suite" --mojo-target npu.a5 --mojo-implementation triton
         -s -ra --durations=10 -p no:cacheprovider --junitxml="$run/$name.xml")
    printf '%q ' "${cmd[@]}" > "$run/$name.command"
    rc=0
    { time "${cmd[@]}"; } > "$run/$name.log" 2>&1 || rc=$?
    echo "$rc" > "$run/$name.exit"
    tail -n 12 "$run/$name.log"
done
echo "$run"
```
