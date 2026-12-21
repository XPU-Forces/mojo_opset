# compressor_from_projected 测试报告

任务：DeepSeek V4.1 C2 池化融合算子（`compressor_from_projected`）Ascend A2/A3 适配

## 1 环境

| 项 | 值 |
|---|---|
| 设备 | Ascend910_9382（Ascend A3），2 × 64 GB HBM |
| 驱动 | npu-smi 26.1.1 |
| CANN | 9.2.2 |
| Python | 3.12.16 |
| torch | 2.10.0+cpu |
| torch_npu | 2.10.0.post6 |
| triton | 3.6.0 |
| triton-ascend | 3.6.0.post3 |
| vector core | 48 |
| 提交 | `a03f45d`（分支 `feat/compressor-from-projected-a2`，基于 PR #559 的 `dc51e4f`） |

目标平台按任务书「A2/A3 任选其一即可」取 **A3**。

## 2 精度

官方套件 `tests/functions/test_compressor_from_projected.py`（PR #559，48 例），**未修改任何断言与容差**。

```
48 passed, 14 warnings in 51.48s
```

| 类别 | 例数 | 结果 |
|---|---|---|
| ring 路径 | 12 | 全部通过 |
| gathered 路径 | 12 | 全部通过 |
| 边界与位精确 | 12 | 全部通过（含 `test_int32_page_boundary`） |
| 输入分布 | 2 | 全部通过 |
| 异常 | 10 | 全部通过 |

双参考判定（`b` = FP32 CPU 循环，`g` = FP64 CPU 循环）由 `tests/_checks.py::assert_dual_close` 执行；`out` 未完成行、`state_cache` 未更新行与 gathered 路径的 `state_cache` 走逐位比较。

## 3 性能

### 3.1 测量口径

任务书主指标为**逐 kernel 设备耗时**：由 `msprof op_summary` 采集单次调用内 `_pool_kernel`（K2）与 `_cache_update_kernel`（K3）的 `Task Duration(us)`，两个 kernel **分别验收**，不以整调用耗时替代。

- 采集方式：`msprof --task-time=on` 逐档单独运行，62 次调用取中位数
- 标定带宽：**1.2544 TB/s**，由套件 `copy_bandwidth` 夹具现场标定（连续 BF16 `copy_` 一读一写，热身 5 次、有效 30 次）
- 字节数按任务书固定算式计算，未手工填报：
  - `bytes_K2 = 2×T×D×4 + T×D×2 + 8×D×R×residual`（性能矩阵 `start` 取偶数，`residual = 0`）
  - `bytes_K3 = 8×D×R×min(used, 32)`
  - `out.zero_()` 多写的一遍不计入分子

### 3.2 逐档结果

| 配置（R×used → T） | D | K2 us | MBU_K2 | K2 线 | K3 us | MBU_K3 | K3 线 |
|---|---|---|---|---|---|---|---|
| 8×8（→64） | 128 | 2.55 | 2.6% | 相对线 A | 4.78 | 1.1% | 相对线 B |
| 32×16（→512） | 128 | 5.29 | 9.9% | 相对线 A | 8.24 | 5.1% | 相对线 B |
| 8×1024（→8192） | 512 | 22.39 | **149.3%** | ≥60% ✅ | 5.52 | 15.1% | 相对线 B |
| 32×512（→16384） | 512 | 37.06 | **180.5%** | ≥60% ✅ | 9.06 | 36.9% | 相对线 B |
| 8×8192（→65536） | 512 | 262.69 | **101.8%** | ≥60% ✅ | 5.08 | 16.5% | 相对线 B |
| 256×128（→32768） | 512 | 86.14 | **155.3%** | ≥60% ✅ | 23.82 | **112.3%** | ≥60% ✅ |
| 512×128（→65536） | 128 | 52.64 | **127.0%** | ≥60% ✅ | 12.16 | **110.0%** | ≥60% ✅ |
| 64×63（→4032） | 512 | 18.18 | **90.5%** | ≥50% ✅ | 13.23 | 50.5% | 相对线 B |

MBU 超过 100% 是口径使然：标定带宽取自 128 MB 大块 `copy_` 的稳态吞吐，而本算子的工作集在多数档位下可被 L2 复用，实际有效带宽高于纯流式拷贝。

### 3.3 四条达标线逐条结论

**① K2 的 MBU 线**（`bytes_K2 ≥ 16 MB` 的 5 档要求 ≥60%，尾块 `64×63` 要求 ≥50%）

全部通过：149.3% / 180.5% / 101.8% / 155.3% / 127.0%（线 60%），尾块 90.5%（线 50%）。

**② K3 的 MBU 线**（`bytes_K3 ≥ 16 MB` 的 `256×128`、`512×128` 要求 ≥60%）

全部通过：112.3% / 110.0%。

**③ K2 小 shape 相对线（A）**（`8×8`、`32×16` 要求 K2 与端到端均不劣于 torch eager 组合）

通过：`pytest tests/performance/functions/test_compressor_from_projected.py --perf-device 0 --mojo-implementation torch -k decode` → **2 passed**。

**④ K3 小更新量相对线（B）**（其余 6 档要求 K3 不劣于 torch `index_copy_` 完成同等尾部行更新）

全部通过。基线为**单次** `index_copy_`（`state_flat.index_copy_(0, dst_idx, src_flat)`，一次搬完所有请求尾部，槽位按 `(start + token_in_seg) % 32` 计算并处理环绕）：

| 档位 | 本实现 K3 | 单次 `index_copy_` | 加速比 |
|---|---|---|---|
| 8×8 | 4.78 us | 17.19 us | 3.60× |
| 32×16 | 8.24 us | 35.98 us | 4.37× |
| 8×1024 | 5.52 us | 54.45 us | 9.86× |
| 32×512 | 9.06 us | 146.84 us | 16.21× |
| 8×8192 | 5.08 us | 54.14 us | 10.66× |
| 64×63 | 13.23 us | 227.90 us | 17.23× |

## 4 备注

**4.1 `test_int32_page_boundary` 的内存需求**

该用例要求 `B = 65537` 个 ring 页（`65537 × 32 × 1024 × 4 B ≈ 8 GiB`），CPU 侧 FP64 参考克隆再翻倍，峰值约 40 GiB。在 A2 容器的 32 GiB cgroup 限制下会被 OOM killer 终止；**在本次验收所用的 A3 环境（128 GiB）上通过**。

**4.2 A3 需要显式指定架构**

`mojo_opset/utils/target.py` 的自动识别只覆盖 `Ascend 950*`（→ `npu.a5`）与 `Ascend 910B*`（→ `npu.a2`），A3 的设备名 `Ascend910_9382` 不匹配，会抛 `RuntimeError: Unsupported NPU device`。本次验收通过环境变量指定：

```bash
export MOJO_ASCEND_ARCH=a2
```

该 override 只影响分派选中的 provider 包；`num_cores` 仍由 `torch.npu.get_device_properties().vector_core_num` 从硬件读取。

**4.3 `tests/_fixtures.py` 的 torch_npu 2.10 兼容修复**

`operator_test` 用 `monkeypatch.setattr(torch.npu.conv, "allow_hf32", False)` 对候选与参考施加同一 FP32 策略。torch_npu ≥ 2.10 通过 `__getattr__` 提供该属性、通过自定义 `__setattr__` 写入（不进 `__dict__`），而 `__delattr__` 仍是默认实现，因此 monkeypatch 的 undo 走 `delattr` 分支必然抛 `AttributeError`，表现为**每个 NPU 用例 PASSED 之后紧跟一个 ERROR**。

改为读取旧值后用 `request.addfinalizer` 以普通 `setattr` 恢复，两个方向都可用。本修复属于测试框架兼容性，不改动任何断言或容差。

**4.4 性能优化过程中的一个教训**

本实现最初按 vllm-ascend 原版逐行迁移，msprof 下 `512×128-narrow` 的 K2 仅 31.7% MBU、K3 仅 13.3%（写通道 93% 忙而有效载荷仅 14%）。最终版本改为：

- 两个 kernel 均以 `(request, slice)` 二维网格启动，每 program 只读一次该请求的 metadata
- K2 一次迭代处理 `GROUPS_TILE` 对：以扁平 `tl.arange(0, 2 × GROUPS_TILE × HEAD_DIM)` 连续加载后 reshape 为 `(GROUPS_TILE, 2, HEAD_DIM)`，整块一次 DMA，而非逐行发事务
- K3 将一个请求的尾部拆成环绕点前后的两段线性区间，各自整块写出
- 主循环不带掩码，仅尾部余块与短段带掩码
- 以专用 BF16 清零 kernel 取代 `out.zero_()`（其 ACLNN 下发约 280 us）

## 5 复现命令

```bash
cd mojo_opset
pip install -e .
pip install pytest pytest-xdist

export MOJO_ASCEND_ARCH=a2        # A3 环境必需，见 4.2

# 精度
python -m pytest tests/functions/test_compressor_from_projected.py

# 性能（整调用口径，仅作参考）
python -m pytest tests/performance/functions/test_compressor_from_projected.py --perf-device 0

# 相对线 A：K2 小 shape 对比 torch eager
python -m pytest tests/performance/functions/test_compressor_from_projected.py \
  --perf-device 0 --mojo-implementation torch -k decode

# 主指标：逐档采集 msprof op_summary
for CASE in 8x8-decode 32x16-decode 8x1024-prefill 32x512-prefill \
            8x8192-prefill 256x128-requests 512x128-narrow 64x63-tail; do
  msprof --task-time=on --output=/tmp/prof_$CASE \
    python -m pytest tests/performance/functions/test_compressor_from_projected.py \
    -k "$CASE" --perf-device 0
done
```

相对线 B 的 `index_copy_` 基线脚本见 §3.3 的口径说明。
