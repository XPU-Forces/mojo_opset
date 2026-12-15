# DeepSeek V4.1 C2 投影后池化

`compressor_from_projected` 接收 FP32 的 KV 和 gate scores，按全局偶数位置将 token 两两配对。每列先以 FP32 计算两行的 softmax 权重，再按行序加权相加，最终一次舍入为 BF16。结果写入配对完成的输入行。调用方仍负责投影和池化后的 RMSNorm。

## 接口

```python
from mojo_opset.functions import compressor_from_projected

pooled = compressor_from_projected(
    kv, scores, state_cache, metadata, out,
    max_query_len=max_query_len,
    num_cores=vector_core_num,
    prev_rows=prev_rows,
    prev_row_indices=prev_row_indices,
)
```

| 参数 | 形状与类型 |
| --- | --- |
| `kv`、`scores` | FP32 `[T, D]`，目标宽度为 128 和 512 |
| `state_cache` | FP32 `[B, 32, 2D]`，每行按 KV、scores 顺序存放 |
| `metadata` | INT32 `[5, R]`，按起点、有效长度、保留字段、输入行基址、ring 页号排列 |
| `out` | BF16 `[T, D]`，预分配，原地清零并返回同一 Tensor |
| `prev_rows`、`prev_row_indices` | FP32 `[M, 2D]` 和 INT64 `[R]`，同时传入或省略 |
| `max_query_len`、`num_cores` | 有效长度的上界及向量核数，分别满足 `0 <= max_query_len <= T` 和 `num_cores > 0` |

张量必须连续且同设备。包装层先校验再写入，空输入、空请求表和最大长度为零时只清零输出。设备上的 metadata 由 kernel 直接读取。页号小于等于零或大于等于页数时整条请求无效。

## 内核与依赖

上游投影后入口和通用压缩入口共用池化及缓存 kernel，部分路径依赖上游 Triton 包装和设备配置。移植只保留 C2 投影后入口，并用本地 32 行常量和公开 Triton API 启动向量核。

- K2 把每条请求的本地规则配对切成连续分块。奇数起点的第一个完成行单独读前驱。有 gathered 索引时优先读取 gathered 行，索引为 `-1` 时读取旧 ring。前驱的 KV 和 scores 同一次连续读取。普通块使用 Triton block pointer 声明行步幅，由同一向量核处理连续分块并复用请求元数据。池化 tile 最多含 4096 个元素（按配对数乘列宽计），以控制 UB 中的 FP32 中间值。FP32 运算禁用乘加融合。
- K3 在同一 stream 的 K2 完成后复制有效请求的最后 `min(used, 32)` 行。ring 回绕时分两个连续区间写入。重复页按请求表顺序决出每个 slot 的最后写入者，其余 slot 可以并行。gathered 调用只执行 K2。
- 页号在乘以页宽之前转成 INT64。K2 的历史读取和 K3 的写入都使用这个地址计算。在 `D=512` 时，第 65536 页的起始元素偏移是 `2147483648`。
- Triton 版本由 `D`、分块大小及是否提供 gathered 前驱等编译期条件决定。请求数、页数和每请求的任务数为运行时参数，实际有效长度从 metadata 读取。

## 验证与采集

```bash
pytest tests/functions/test_compressor_from_projected.py --mojo-target npu.a2
pytest tests/performance/functions/test_compressor_from_projected.py --perf-device 0
pytest tests/performance/functions/test_compressor_from_projected.py --perf-device 0 --mojo-implementation torch -k decode
python -m scripts.profile_compressor_from_projected --phase all --device 0 \\
  --baseline-source /path/to/upstream/compressor_triton.py --output /path/to/profile
```

分 kernel 采集使用任务书指定的 vllm-ascend 基线，预热 3 次并对后续 7 次 `Task Duration(us)` 取均值。每档性能对比和 MBU 计算由脚本生成。小更新量档的 torch 对照另外采集预构造输入上的 `IndexCopy` 设备耗时。小 decode 档的端到端比较采用独立无 profiler 进程的同步墙钟计时。精度仍由 PR #559 原始的 FP32/FP64 双参考与逐位检查验收。
