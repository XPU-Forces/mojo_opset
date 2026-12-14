# Ascend 950PR 投影后 C2 池化

本适配沿用 [C2 公共接口和输入约束](compressor_from_projected.zh-CN.md)。验收沿用 [PR #559](https://github.com/XPU-Forces/mojo_opset/pull/559) 的 48 个精度用例和 8 档性能矩阵，同时用同口径的 Ascend 910B3 实测数据逐档比较 K2 和 K3。

## 调度与访存

- A5 分派复用 token 对齐的 K2 块指针实现。K2 使用 FP32 计算并一次写出 BF16，每条请求的连续配对 tile 由同一组向量核处理。奇数起点取 gathered 或旧 ring 的前驱。
- 950PR 的 ring 路径针对通常大小的请求表分配一个 INT32 页标记向量。K2 在设备上填写该向量，用正页号表示后续请求未使用同一页，用负页号表示仍需逐 slot 确定最后的写入者。K3 普通路径直接使用页标记，避免每个 tile 重读页表。无效与空请求的标记为零。
- K3 在同一 stream 的 K2 之后启动。按向量核数和尾行数决定每块的行数。单波次可省去 grid-stride 循环，多轮情况下每个程序继续处理后续独立块。尾部在 ring 的两段连续区间写入，页偏移以 INT64 计算。
- 具有较多请求的较窄行或容易回绕的尾块使用片上拼接后的连续 FP32 写回，按列宽限制拼接 tile 占用。重复页仍保留最后触及每个 slot 的请求；较大请求表采用通用 K3 路径。gathered 调用无需构建页标记，也无需启动 K3。

## 验证

```bash
pytest tests/functions/test_compressor_from_projected.py --mojo-target npu.a5.950pr
pytest tests/performance/functions/test_compressor_from_projected.py --perf-device 0
pytest tests/performance/functions/test_compressor_from_projected.py --perf-device 0 --mojo-implementation torch -k decode
python -m scripts.profile_compressor_from_projected --phase all --device 0 \
  --baseline-source /path/to/vllm-ascend/compressor_triton.py \
  --a2-report /path/to/910b3/kernel-report.json --output ./profile-a5
```

A2 对比以两块芯片各自的 `Task Duration(us)` 均值为准。MBU 使用每块芯片自身的 BF16 copy 标定带宽。小量更新另与同一块 950PR 上运行的 PyTorch `IndexCopy` 设备耗时比较。
