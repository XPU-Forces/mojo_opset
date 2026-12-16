"""Row geometry for the batch-invariant ``log_softmax`` kernels.

The constants mirror the CATLASS example: they describe how many columns fit in
the 248 KiB usable UB and how columns are sliced on the streaming path. Keeping
them free of CATLASS imports lets the host plan (and ``preload``) load this
module without touching the toolchain.
"""

import torch

LANES = 64  # f32 vector register lanes (256 B / 4 B)

# Whole-row limits: usable UB (253952 B) divided by bytes per element, rounded
# down to the alignment granularity of each path.
WHOLE_MAX = 21120  # half-precision batch path and f32 backward (12 B/element)
F32_FWD_WHOLE = 31744  # f32 forward (8 B/element)

# Streaming slice sizes: roughly 233 KB with multi-buffering headroom.
FWD_HALF_CHUNK = 155 * 128  # 19840
BWD_HALF_CHUNK = 103 * 128  # 13184
FWD_F32_GROUPS = 465
FWD_F32_CHUNK = LANES * FWD_F32_GROUPS  # 29760
BWD_F32_GROUPS = 310
BWD_F32_CHUNK = LANES * BWD_F32_GROUPS  # 19840

# Streaming row-max seed. A finite floor keeps exp(m_old - m_new) away from
# exp(inf - inf) when a whole slice is -inf; it contributes zero to the sum.
NEG_INF_FLOOR = -3.4028234663852886e38


def pad_align(dtype: torch.dtype) -> int:
    """Column alignment required by the packed half-precision cast path."""
    return LANES if dtype is torch.float32 else 128


def whole_row_limit(dtype: torch.dtype) -> int:
    """Largest column count that still keeps one row resident in UB."""
    return F32_FWD_WHOLE if dtype is torch.float32 else WHOLE_MAX


def pick_g(n_rows: int, n_cols: int, per_row_bytes: int) -> int:
    """Choose the batched row count ``g``: min(rows that fit UB, cores).

    Batching is only worthwhile when at least 8 rows fit and the flattened
    column loop stays within the vector register stack.
    """
    fill = 238592 // (per_row_bytes * n_cols)  # 233 KB conservative target
    parallel = max(1, n_rows // 64)
    g = min(fill, parallel)
    return g if g >= 8 and n_cols <= 3072 else 1
