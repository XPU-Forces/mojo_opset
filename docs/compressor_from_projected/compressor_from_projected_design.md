# compressor_from_projected 算子设计文档（A2 适配）

## 1 算子概述

`compressor_from_projected` 是 DeepSeek V4.1 在 PCP（prefill context parallel）路径上的 C2 池化
融合算子：输入是**已完成投影**的 FP32 KV / gate scores，按全局偶数位置两两成对，沿 2 行做逐列
softmax 加权得到 BF16 池化行，同时维护每请求 32 行 FP32 ring state。

它对应 `DeepseekV41Compressor.pool_projected` 的 C2 段；投影（`wkv` / `wgate`）与池化后的
RMSNorm 都在算子之外，不在本算子范围内。

- 上游实现：vllm-ascend `vllm_ascend/ops/triton/compressor/compressor_triton.py`（`fc871e304`）
- 本任务目标：基于 triton-ascend 把它适配为 `mojo_opset` 标准交付件，**保持接口与数值语义逐位
  不变**，解耦 vllm-ascend 依赖
- 目标平台：Ascend A2 / A3（A2/A3 任选其一即可）

## 2 功能定义

对每个请求 `r`（`metadata` 的第 `r` 列）：

```text
start   = metadata[0][r]      全局起始位置
used    = metadata[1][r]      实际 token 数
base    = metadata[3][r]      在 KV / SCORES 中的起始行
block   = metadata[4][r]      ring 页号（0 < block < B 才有效）

token_pos  = start + offset,      0 <= offset < used
token_row  = base  + offset
completed  = (token_pos % 2) == 1     # 每对全局位置的"完成 token"
```

**池化（K2）**：对每个完成的全局位置 `p`，取它与前一位置 `p-1` 组成一对，沿对维（2 行）逐列
softmax 加权：

```text
pair_scores = [scores[p-1], scores[p]]        # [2, D]
pair_kv     = [kv[p-1],     kv[p]]            # [2, D]
out[p]      = sum(softmax(pair_scores, dim=0) * pair_kv, dim=0)  # 单次舍入到 BF16
```

`p-1` 的来源分三种情况：

1. **同请求内部**：`p-1 >= start`，直接读 `kv[p-1]` / `scores[p-1]`；
2. **gathered 前驱**：`p-1 < start` 且 `prev_row_indices[r] >= 0`，读 `prev_rows[prev_row_indices[r]]`
   （前 `D` 列是 kv，后 `D` 列是 scores）；
3. **ring 历史**：`p-1 < start` 且 `prev_row_indices[r] == -1`（或无 `prev_rows`），读
   `state_cache[block, (p-1) % 32]`。

**ring 更新（K3）**：无 `prev_rows` 时，把每请求最后 `min(used, 32)` 个 token 写入
`state_cache[block, token_pos % 32] = concat(kv_row, scores_row)`，FP32 原值逐位拷贝。

**输出契约**：

- `out` 入口先整表清零，只写完成 token 行；未完成配对的行、未使用行、无效页覆盖行保持 0；
- 无效页（`block <= 0` 或 `block >= B`）不写 `out`、不更新 ring、不读历史；
- gathered 路径下 `state_cache` 只读，本入口不启动 K3。

## 3 接口

### 3.1 kernel 入参

| 参数 | 输入/输出 | dtype | shape |
|------|-----------|-------|-------|
| `KV` | 输入 | FP32 | `[T, D]` |
| `SCORES` | 输入 | FP32 | `[T, D]` |
| `STATE_CACHE` | 输入/输出 | FP32 | `[B, 32, 2D]` |
| `METADATA` | 输入 | INT32 | `[5, R]` |
| `OUT` | 输出 | BF16 | `[T, D]` |
| `PREV_ROWS` | 输入（可选） | FP32 | `[M, 2D]` |
| `PREV_ROW_INDICES` | 输入（可选） | INT64 | `[R]` |
| `MAX_QUERY_LEN` | 属性 | INT | `0 <= max_query_len <= T` |
| `NUM_CORES` | 属性 | INT | 本算子无 `tl.dot`，取 `vector_core_num` |
| `D` | 属性（constexpr） | INT | 128 或 512 |

### 3.2 Python 入口

```python
from mojo_opset.functions import compressor_from_projected

compressor_from_projected(
    kv, scores, state_cache, metadata, out,
    max_query_len=..., num_cores=...,
    prev_rows=None, prev_row_indices=None, implementation=None,
)
```

`functions/compressor.py` 负责 9 类参数校验与 `_require_inference`，再经
`load_impl("compressor_from_projected", implementation)` 分派到具体实现。本任务提供的是
`implementation="triton"` 这一路：

```text
config/npu_a2.yaml:  compressor_from_projected: triton
kernels/npu_a2_triton/__init__.py OPS:  "compressor_from_projected": "compressor"
kernels/npu_a2_triton/compressor.py:   def compressor_from_projected_fwd(kv, scores, state_cache,
                                          metadata, out, max_query_len, num_cores,
                                          prev_rows, prev_row_indices)
```

## 4 实现方案

### 4.1 迁移边界

从 vllm-ascend 搬入的只有 token-aligned 路径需要的三块：

| 搬入 | 作用 |
|------|------|
| `_pooled_blocked` | 三遍 softmax 的前驱辅助（max / 分母 / 加权和），处理奇数起点 |
| `_pool_kernel`（K2） | 池化主路径 |
| `_cache_update_kernel`（K3） | ring 尾部更新 |
| 入口 | 校验 + `out.zero_()` + 两次 launch |

**留在 vllm-ascend 的**：

- `_proj_kernel`（K1 投影 GEMM）、`compressor`（general entry，非 token-aligned）、
  `compressor_ref`、`write_pcp_ring_rows`（PCP ring 追加）——按任务书边界，投影与 PCP 的 ring
  追加都不属于本算子；设备无关参考已由 PR559 放在 `kernels/torch/compressor.py`；
- `_cube_core_num()`——任务书要求解耦，改为由调用方传 `num_cores`。

### 4.2 解耦的两处依赖

```python
# 迁移前
from vllm.triton_utils import tl, triton
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS

# 迁移后
import triton
import triton.language as tl
STATE_RING_ROWS = 32
```

`vllm.triton_utils` 只是对 `triton` 的再导出（附带日志与版本检查），直接改用 `triton` 不影响
生成的代码；`STATE_RING_ROWS` 是固定常量 32。

### 4.3 K2 的切分与流水

```text
groups = ceil(max_query_len / 2)                     每请求的池化对数
grid   = min(num_cores, batches * groups)            一个 program 处理多对
task_id -> (batch, local_group)
```

`_pool_kernel` 用 `do_not_specialize` 标注 4 个运行时标量（`total_group_slots`、
`group_slots_per_batch`、`num_batch`、`num_cache_blocks`），避免按值生成 kernel 变体导致
JIT 重编译；`HEAD_DIM` / `RATIO` / `CACHE_SIZE` / `CHUNK_ROWS` 等作为 `constexpr` 参与编译期
优化。

主路径（`SINGLE_BLOCK=True` + `NO_PAD=True`）不做三遍扫描，而是把整对一次性载入：

```text
score    = load(scores[pair_rows])          # [2, D]
score_max = max(score, axis=0)              # [D]
e        = exp(score - score_max)           # [2, D]
prob     = e / sum(e, axis=0)               # [2, D]
kv_vals  = load(kv[pair_rows])              # [2, D]
pooled   = sum(prob * kv_vals, axis=0)      # [D]
```

**奇数起点**（`start` 为奇数）时首对需要前驱，走 `_pooled_blocked` 的三遍扫描。`CHUNK_ROWS`
控制三遍扫描的每次行数，默认 2（整对一次装下），中间量占用 < 192 KB UB。

### 4.4 位精确相关的三个细节

**① ring 写入是逐位拷贝**：K3 直接 `tl.store` FP32 原值，不做任何数值变换。

**② `out` 只写完成 token 行**：

```text
out_row = seg_row_base + (group_idx + 1) * RATIO - 1 - start_pos
```

即每对的第二个全局位置对应的本地行，其余保持 `out.zero_()` 后的 0。

**③ 奇数起点的前驱读必须早于 ring 写**：同一 stream 上 K2 先于 K3 提交；若顺序颠倒，
K3 会先覆盖掉 K2 尚未读取的前驱槽。

### 4.5 INT64 偏移

ring 页 65536、`D=512` 时元素偏移会越过 `INT32_MAX`，因此：

```text
cache_row = load(block_table + batch).to(tl.int64)      载入即转 int64
cache_ptr + (cache_row * CACHE_SIZE + slot) * 2 * HEAD_DIM   int64 参与指针运算
```

`_pooled_blocked` 里同样把 `history_ptr` 的基址按 `cache_row` 展成 int64。

### 4.6 掩码前不越界的处理

`_pooled_blocked` 用 `tl.maximum(seg_off, 0)` 而不是直接用 `seg_off` 算地址：

```text
score_ptr + (seg_row_base + tl.maximum(seg_off, 0))[:, None] * HEAD_DIM + offs_h[None, :]
```

原因是 **Ascend 可能在应用 load mask 之前就先形成 DMA 地址**，负偏移在掩码生效前就可能触发
越界。这里的 `maximum` 把被掩码的通道钳在投影区内的合法地址上，真实的取值仍由 mask 与 ring
选择决定。

## 5 精度方案

**双参考**（精度规范要求）：

- `b`（同精度参考）：PR559 的 `kernels/torch/compressor.py`，FP32 计算、写出一处单次舍入到 BF16；
- `g`（高精度参考）：同一循环在 FP64 下计算。

**容差**（`out` 完成 token 行，计算链路最窄精度为 BF16）：基础 `rtol = atol = 1e-2`，
并按 Tier 1 同时满足三项相对倍率——`r_peak <= 2.5`（峰值下限 1.8）、`r_rmse <= 2.0`、
`r_bias <= 5.0`，由 `tests/_checks.py::assert_dual_close` 校验。

**位精确契约**（不走浮点容差，逐位比较）：

| 对象 | 期望 |
|------|------|
| `out` 未完成配对行 / 未使用行 / 无效页覆盖行 | 逐位为 0 |
| `state_cache` 更新行 | 逐位等于 `concat(kv_row, scores_row)` |
| `state_cache` 未更新行 / 无效页 | 逐位不变 |
| gathered 路径的 `state_cache` | 全量逐位不变 |

**特殊值**：输出不得出现非预期 NaN，`±inf` 须与参考同号。

## 6 性能方案

**主指标是逐 kernel 设备耗时**：`msprof op_summary` 采集单次调用内 `_pool_kernel`（K2）与
`_cache_update_kernel`（K3）的 `Task Duration(us)`，预热 >= 2 次、有效 >= 5 次取均值，
**两个 kernel 分别验收**，不以整调用耗时替代。

**MBU（性能验收标准）**：

```text
MBU_K2 = bytes_K2 / K2 耗时 / 标定带宽
bytes_K2 = 2*T*D*4 + T*D*2 + 8*D*R*residual        # KV/SCORES FP32 读 + OUT BF16 写
MBU_K3 = bytes_K3 / K3 耗时 / 标定带宽
bytes_K3 = 8*D*R*min(used, 32)                     # ring 尾部 FP32 写
```

`out.zero_()` 多写的一遍不计入分子（保守口径）。达标线：`bytes >= 16 MB` 的配置要求
MBU >= 60%，尾块 `64x63` 为 50%；小 shape 走"不劣于 torch eager 组合"的相对线。

**已做的优化手段**：

| 手段 | 位置 |
|------|------|
| 按 `num_cores` 与 `min(used,32)` 决定分核与 chunk | `grid = min(num_cores, batches*groups/writes)` |
| `do_not_specialize` 运行时标量 | `T` / `R` / `used` / `B` 不生成变体 |
| `D`、32、2、`CHUNK_ROWS` 作为 `constexpr` | 编译期展开 |
| 整对一次装下（`SINGLE_BLOCK` + `NO_PAD`） | 主路径免三遍扫描 |
| `out` 清零由 `zero_()` 一次完成 | 避免 kernel 内逐行清 |

**未做但记录**：K2 与 K3 在 gathered 路径下本就不会同时启动；ring 路径两者有数据依赖（先读
后写），不能并行，这是语义要求而非实现选择。

## 7 测试方案

| 套件 | 位置 | 内容 |
|------|------|------|
| 精度 48 例 | `tests/functions/test_compressor_from_projected.py` | ring 12 + gathered 12 + 边界位精确 12 + 输入分布 2 + 异常 10 |
| 性能 8 档 | `tests/performance/functions/test_compressor_from_projected.py` | `8x8` ~ `512x128`，覆盖 decode 小 / prefill 短中长 / 多请求 / 窄宽度 / 尾块 |

```bash
pytest tests/functions/test_compressor_from_projected.py -v
pytest tests/performance/functions/test_compressor_from_projected.py --perf-device 0
```

## 8 已知限制

- **只走 token-aligned 路径**：general entry（带 RMSNorm 融合、非 token-aligned 布局）留在
  vllm-ascend，不在本算子范围。
- **不支持 `prev_rows` 与 `prev_row_indices` 只给一个**：`functions` 层直接 `ValueError`。
- **ring 行数固定 32、ratio 固定 2**：与上游一致，不做参数化。
- **`D` 仅 128 / 512**：`HEAD_DIM` 作为 `constexpr`，其他值需要重新特化。
- **需真实 A2/A3 环境**：Triton-Ascend 的 kernel 无法在 CPU 上执行，本地只能做静态检查。
