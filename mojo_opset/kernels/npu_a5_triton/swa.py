import functools
from typing import Optional
from typing import Tuple

import torch
import triton
import triton.language as tl

from packaging.version import Version

from mojo_opset.kernels._npu_triton_utils import get_ascend_compiler_version
from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_triton_utils import is_910
from mojo_opset.kernels._npu_triton_utils import libentry

from ._attention_dropout import generate_mask
from ._attention_dropout import mask_row_bytes


def _disable_dq_dynamic_cv_pipeline():
    kind, version = get_ascend_compiler_version()
    return kind == "internal" and version >= Version("3.2.2.post1")


def _dkdv_cache_options():
    _, version = get_ascend_compiler_version()
    # Pre-3.6 compilers overflow UB on BLOCK_N=128 without intra_cache_num=1;
    # >=3.6 fits BLOCK_N=128 at default buffering and regresses if forced to 1.
    return {} if version is not None and version >= Version("3.6.0") else {"intra_cache_num": 1}


_SWA_DKDV_CACHE_OPTIONS = _dkdv_cache_options()

# Preserve the single-config launch defaults without entering the autotuner.
SWA_FWD_OPTIONS = triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "multibuffer": False}).all_kwargs()
SWA_PREPROCESS_OPTIONS = triton.Config(kwargs={"BLOCK_SIZE": 64}).all_kwargs()
SWA_DQ_OPTIONS = triton.Config({
    "BLOCK_N": 128,
    "multibuffer": True,
    "enable_dynamic_cv_pipeline": not _disable_dq_dynamic_cv_pipeline(),
}).all_kwargs()

AUX_MASK_SIZE = 256
AUX_MASK = None

# Mask 模板压缩：LW > COMPRESS_CAP 时，模板 local 窗口宽度固定为 COMPRESS_CAP，
# 内存从 O((GW+LW)^2) 降为 O((GW+CAP)^2)。kernel 侧通过 6 类边界对齐映射读取。
# COMPRESS_CAP >= 2*max_tile 保证斜边界与主对角线不在同一 tile（正确性约束）。
# 详见 docs/swa_mask_template_compress_design.md
COMPRESS_CAP = 512
COMPRESS_TILE = 128
COMPRESS_ALIGN = 128


def get_aux_mask():
    global AUX_MASK
    global AUX_MASK_SIZE
    if AUX_MASK is None:
        AUX_MASK = torch.cat(
            [
                torch.cat(
                    [
                        torch.zeros(AUX_MASK_SIZE, AUX_MASK_SIZE, device="npu", dtype=torch.bool),
                        torch.ones(AUX_MASK_SIZE, AUX_MASK_SIZE, device="npu", dtype=torch.bool).triu(),
                        torch.ones(AUX_MASK_SIZE, AUX_MASK_SIZE, device="npu", dtype=torch.bool),
                        torch.ones(AUX_MASK_SIZE, AUX_MASK_SIZE, device="npu", dtype=torch.bool).tril(),
                        torch.zeros(AUX_MASK_SIZE, AUX_MASK_SIZE, device="npu", dtype=torch.bool),
                    ],
                    dim=1,
                ),
                torch.cat(
                    [
                        torch.ones(AUX_MASK_SIZE, AUX_MASK_SIZE, device="npu", dtype=torch.bool),
                        torch.zeros(AUX_MASK_SIZE, AUX_MASK_SIZE, device="npu", dtype=torch.bool),
                        torch.zeros(AUX_MASK_SIZE, AUX_MASK_SIZE, device="npu", dtype=torch.bool),
                        torch.ones(AUX_MASK_SIZE, AUX_MASK_SIZE, device="npu", dtype=torch.bool),
                        torch.zeros(AUX_MASK_SIZE, AUX_MASK_SIZE, device="npu", dtype=torch.bool),
                    ],
                    dim=1,
                ),
            ],
            dim=0,
        )
    return AUX_MASK_SIZE, AUX_MASK

@functools.lru_cache(maxsize=32)
def _get_mask_causal_with_window_cached(
        BLOCK_M: int,
        BLOCK_N: int,
        local_window_size: Optional[int] = None,
        global_window_size: Optional[int] = None,
        device: str = "npu:0",
):
    has_local_window = local_window_size is not None
    if local_window_size is None:
        local_window_size = 0
    if global_window_size is None:
        global_window_size = 0

    if local_window_size > COMPRESS_CAP:
        # 压缩模板：local 窗口宽度固定为 512，模板尺寸仅依赖 GW，与 LW 无关。
        # 模板布局（S = GW + 1024）：
        #   n=0      GW     GW+512        GW+1024=S
        #   +--------+--------+-------------+
        # m=0| sink  |  dead  |   padding   |
        #    +--------+        |   (全False) |
        # GW |  causal下三角  |  local(宽512)|             |
        # S  +--------+--------+-------------+
        #    |         AUX padding (256行)   |
        #    +------------------------------+
        assert BLOCK_M <= COMPRESS_TILE and BLOCK_N <= COMPRESS_TILE, (
            f"compressed mask requires BLOCK_M/BLOCK_N <= {COMPRESS_TILE}, got {BLOCK_M}/{BLOCK_N}"
        )
        mask_gw = global_window_size
        mask_lw = COMPRESS_CAP
        M = mask_gw + mask_lw + 4 * COMPRESS_TILE   # GW + 1024
        N = mask_gw + mask_lw + 4 * COMPRESS_TILE
    else:
        # 未压缩模板：精确反映真实 (GW, LW) mask
        mask_gw = global_window_size
        mask_lw = local_window_size
        M = (global_window_size + local_window_size + 4 * max(BLOCK_M, BLOCK_N) + BLOCK_M - 1) // BLOCK_M * BLOCK_M
        N = (global_window_size + local_window_size + 5 * max(BLOCK_M, BLOCK_N) + BLOCK_N - 1) // BLOCK_N * BLOCK_N

    # mask[m,n] = (n <= m) & (n < GW | n >= m - LW')，压缩时 LW'=512
    causal = torch.ones(M, N, dtype=torch.bool).tril()
    sink_band = torch.zeros(M, N, dtype=torch.bool)
    sink_band[:, :mask_gw] = True
    local_band = ( 
        torch.ones(M, N, dtype=torch.bool).triu(diagonal=-mask_lw) 
        if has_local_window else torch.zeros(M, N, dtype=torch.bool) 
    )
    mask = causal & (sink_band | local_band)

    M_boundary = M + AUX_MASK_SIZE
    N_boundary = N + AUX_MASK_SIZE
    if local_window_size > COMPRESS_CAP:
        N_boundary = (N_boundary + 127) // 128 * 128
    mask_boundary = torch.zeros(M_boundary, N_boundary, dtype=torch.bool)
    mask_boundary[:M, :N] = mask
    mask_boundary = mask_boundary.to(device=device)
    return mask_boundary


def get_mask_causal_with_window(
        BLOCK_M: int,
        BLOCK_N: int,
        local_window_size: Optional[int] = None,
        global_window_size: Optional[int] = None,
        device: str = "npu",
):
    target = torch.device(device)
    if target.type == "npu" and target.index is None:
        target = torch.device("npu", torch.npu.current_device())
    return _get_mask_causal_with_window_cached(
        BLOCK_M,
        BLOCK_N,
        local_window_size,
        global_window_size,
        str(target),
    )


@triton.jit
def gen_mask_causal_with_window(mask_ptr_causal, mask_size_m, mask_size_n, M_BLOCK, N_BLOCK, m_start, n_start,
                                global_window_size, local_windows_size, q_seq_len, kv_seq_len,
                                AUX_MASK_SIZE: tl.constexpr = AUX_MASK_SIZE,
                                COMPRESS_CAP: tl.constexpr = 512,
                                COMPRESS_TILE: tl.constexpr = 128):
    if local_windows_size is None:
        local_windows_size = 0
    if global_window_size is None:
        global_window_size = 0

    actual_mask_m = mask_size_m - AUX_MASK_SIZE
    is_q_oob = (m_start >= kv_seq_len).to(tl.int32)

    if local_windows_size <= COMPRESS_CAP:
        # 原路径：模板未压缩
        m_pos_normal = min(m_start, actual_mask_m - M_BLOCK)
        m_pos = (1 - is_q_oob) * m_pos_normal + is_q_oob * actual_mask_m

        shift = m_start - m_pos
        need_adjust = (shift != 0).to(tl.int32)
        is_global_block = (n_start < global_window_size).to(tl.int32)
        can_compensate = ((m_start - n_start) <= local_windows_size).to(tl.int32)
        need_adjust = need_adjust * ((1 - is_global_block) + is_global_block * can_compensate)
        n_pos = ((1 - need_adjust) * n_start + need_adjust * max(global_window_size + 1, n_start - shift)) * (1 - is_q_oob)
    else:
        # LW 压缩分支（LW > 512）：模板按 (GW, 512) 生成，kernel 侧按 tile 相对
        # 三条边界（竖直 n=GW、斜 n=m-LW、主对角 n=m）的位置分 6 类（A~F）映射读取。
        # 不变式：mask 图案沿对角线平移不变；tile≤128 且 LW'=512≥2×128，
        # 斜边界与主对角线不在同一 tile。详见 docs/swa_mask_template_compress_design.md

        lwp = COMPRESS_CAP                              # 模板 local 窗口宽 512
        RT = (global_window_size + lwp + 2 * COMPRESS_TILE + 127) // 128 * 128  # 全 True 块锚点行
        lw_shift = local_windows_size - lwp              # LW 压缩差值，行方向补偿

        d  = m_start - n_start                           # 对角偏移 m-n
        dv = global_window_size - n_start                # 到 GW 竖直边界距离
        db = d - local_windows_size                      # 到斜边界距离

        # 6 个边界标志（互斥划分 6 类 tile）
        in_sink    = (dv > N_BLOCK - 1).to(tl.int32)
        lt_gw      = (dv > 0).to(tl.int32)
        below      = (d >= N_BLOCK - 1).to(tl.int32)
        band_right = (db > N_BLOCK - 1).to(tl.int32)
        band_left  = (db <= -(M_BLOCK - 1)).to(tl.int32)
        l2b_cond   = (db <= dv - (M_BLOCK - 1)).to(tl.int32)

        # 6 类 one-hot：A=纯sink/直读, B=跨GW, C=local对角块, D=斜边界穿过,
        #               E=全True, F=全dead
        cross = lt_gw - in_sink
        zone = 1 - lt_gw
        m_clamp = min(m_start, actual_mask_m - M_BLOCK)

        t1 = cross * band_right
        t2 = cross * l2b_cond
        cE1 = t2 * below
        cB = cross - t1 - t2
        cA = in_sink + t1 + t2 - cE1
        c_dead = zone * band_right
        c_z = zone - c_dead
        cCD = c_z * band_left
        cE2 = cCD * below
        cC = cCD - cE2
        cD = c_z - cCD
        cE = cE1 + cE2

        # n_pos: A/B 直读, C→GW+512, D→GW+128, E→右下全True, F→padding(全False)
        g_ab = cA + cB
        n_pos = (n_start * g_ab + ((global_window_size + lwp + 127) // 128 * 128) * cC
                 + ((global_window_size + COMPRESS_TILE + 127) // 128 * 128) * cD
                 + (RT - ((N_BLOCK + 127) // 128 * 128)) * cE)

        # m_pos: A→钳位, B→上移lw_shift, C/D→对角平移(d+n_pos), D额外减lw_shift,
        #        E→RT, F→padding行
        g_dnl = cB + cC + cD
        g_lws = cB + cD
        m_pos = (m_clamp * cA + (d + n_pos) * g_dnl - lw_shift * g_lws
                 + RT * cE + actual_mask_m * c_dead)

    mask = tl.load(
        mask_ptr_causal
        + (m_pos + tl.arange(0, M_BLOCK)[:, None]) * mask_size_n
        + (n_pos + tl.arange(0, N_BLOCK))[None, :]
    )
    return mask


@triton.jit
def _swa_split_blocks(
    q_block_start_id, 
    q_block_len, 
    kv_seq_len, 
    BLOCK_SIZE_N, 
    IS_CAUSAL, 
    GLOBAL_WINDOW_SIZE, 
    LOCAL_WINDOW_SIZE
):
    if not IS_CAUSAL:
        return 0, 0, tl.cdiv(kv_seq_len, BLOCK_SIZE_N)

    num_total_blocks = tl.cdiv(q_block_start_id + q_block_len, BLOCK_SIZE_N)
    if GLOBAL_WINDOW_SIZE is None and LOCAL_WINDOW_SIZE is None:
        return 0, 0, num_total_blocks
    
    if GLOBAL_WINDOW_SIZE is not None:
        num_global_window_blocks = min(tl.cdiv(GLOBAL_WINDOW_SIZE, BLOCK_SIZE_N), num_total_blocks)
    else:
        num_global_window_blocks = 0
    
    if LOCAL_WINDOW_SIZE is not None:
        local_window_start_id = max(q_block_start_id - LOCAL_WINDOW_SIZE, 0)
        local_window_start_block = local_window_start_id // BLOCK_SIZE_N
    else:
        local_window_start_block = num_total_blocks
    
    non_global_window_start_block = max(num_global_window_blocks, local_window_start_block)
    
    return num_global_window_blocks, non_global_window_start_block, num_total_blocks


@triton.jit
def _swa_transposed_range_blocks(
    kv_block_start_id, 
    kv_block_len, 
    kv_computed_len, 
    q_seq_len, 
    BLOCK_SIZE_M, 
    IS_CAUSAL, 
    GLOBAL_WINDOW_SIZE, 
    LOCAL_WINDOW_SIZE
):
    if IS_CAUSAL:
        cur_q_start = max(kv_block_start_id - kv_computed_len, 0)
        if GLOBAL_WINDOW_SIZE is None and LOCAL_WINDOW_SIZE is None:
            # vanilla attention, iterate over all queries
            cur_q_end = q_seq_len
        else:
            if LOCAL_WINDOW_SIZE is not None:
                # otherwise, it can only be attented as sliding window tokens
                cur_q_end = max(kv_block_start_id + kv_block_len + LOCAL_WINDOW_SIZE - kv_computed_len, 0)
            if GLOBAL_WINDOW_SIZE is not None:
                if kv_block_start_id < GLOBAL_WINDOW_SIZE:
                    # sink token is attended by all succeeding tokens
                    cur_q_end = q_seq_len
                elif LOCAL_WINDOW_SIZE is None:
                    # Not attended
                    cur_q_start = 0
                    cur_q_end = 0
    else:
        # full attention, iterate over all queries
        cur_q_start = 0
        cur_q_end = q_seq_len

    start_block = cur_q_start // BLOCK_SIZE_M
    end_block = min(tl.cdiv(cur_q_end, BLOCK_SIZE_M), tl.cdiv(q_seq_len, BLOCK_SIZE_M))
    return start_block, end_block


@triton.jit
def gen_mask_n_right_bound(mask_10_ptr, mask_size, mask_stride_m, mask_stride_n, M_BLOCK, N_BLOCK, n_start, right):
    # tl.arange(n_start, n_start + N_BLOCK)[None, :] < right
    offset = min(max(n_start - right, -mask_size), 0)
    mask = tl.load(
        mask_10_ptr
        + tl.arange(0, M_BLOCK)[:, None] * mask_stride_m
        + (offset + tl.arange(0, N_BLOCK))[None, :] * mask_stride_n
    )
    return mask


@triton.jit
def gen_mask_n_left_bound(mask_01_ptr, mask_size, mask_stride_m, mask_stride_n, M_BLOCK, N_BLOCK, n_start, left):
    # tl.arange(n_start, n_start + N_BLOCK)[None, :] >= left
    offset = min(max(n_start - left, -mask_size), 0)
    mask = tl.load(
        mask_01_ptr
        + tl.arange(0, M_BLOCK)[:, None] * mask_stride_m
        + (offset + tl.arange(0, N_BLOCK))[None, :] * mask_stride_n
    )
    return mask


@triton.jit
def gen_mask_m_right_bound(mask_10t_ptr, mask_size, mask_stride_m, mask_stride_n, M_BLOCK, N_BLOCK, m_start, right):
    # tl.arange(m_start, m_start + M_BLOCK)[:, None] < right
    offset = min(max(m_start - right, -mask_size), 0)
    mask = tl.load(
        mask_10t_ptr
        + (offset + tl.arange(0, M_BLOCK)[:, None]) * mask_stride_m
        + tl.arange(0, N_BLOCK)[None, :] * mask_stride_n
    )
    return mask


@triton.jit
def gen_mask_m_left_bound(mask_01t_ptr, mask_size, mask_stride_m, mask_stride_n, M_BLOCK, N_BLOCK, m_start, left):
    # tl.arange(m_start, m_start + M_BLOCK)[:, None] >= left
    offset = min(max(m_start - left, -mask_size), 0)
    mask = tl.load(
        mask_01t_ptr
        + (offset + tl.arange(0, M_BLOCK)[:, None]) * mask_stride_m
        + tl.arange(0, N_BLOCK)[None, :] * mask_stride_n
    )
    return mask


@triton.jit
def gen_mask_tril(mask_ptr_tril, mask_size, mask_stride_m, mask_stride_n, M_BLOCK, N_BLOCK, m_start, n_start):
    # tl.arange(n_start, n_start + N_BLOCK)[None, :] <= tl.arange(m_start, m_start + M_BLOCK)[:, None]
    offset = min(max(n_start - m_start, -mask_size), mask_size)
    mask = tl.load(
        mask_ptr_tril
        + tl.arange(0, M_BLOCK)[:, None] * mask_stride_m
        + (offset + tl.arange(0, N_BLOCK))[None, :] * mask_stride_n
    )
    return mask


@triton.jit
def gen_mask_triu(mask_ptr_triu, mask_size, mask_stride_m, mask_stride_n, M_BLOCK, N_BLOCK, m_start, n_start):
    # tl.arange(n_start, n_start + N_BLOCK)[None, :] >= tl.arange(m_start, m_start + M_BLOCK)[:, None]
    len_offset = min(max(n_start - m_start, -mask_size), mask_size)
    mask = tl.load(
        mask_ptr_triu
        + tl.arange(0, M_BLOCK)[:, None] * mask_stride_m
        + (len_offset + tl.arange(0, N_BLOCK))[None, :] * mask_stride_n
    )
    return mask


@triton.jit
def _load_dropout_mask(
    mask_ptr,
    q_start,
    k_start,
    q_pos,
    q_block_start,
    head,
    row_words,
    total_q,
    NUM_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    GLOBAL: tl.constexpr,
    LOCAL: tl.constexpr,
):
    # A common interval for 128 queries makes every mask tile a strided DMA,
    # instead of an elementwise gather with a different key origin per row.
    if CAUSAL and LOCAL is not None:
        prefix: tl.constexpr = 0 if GLOBAL is None else triton.cdiv(GLOBAL, 128) * 128
        local_start = tl.maximum(q_pos - q_block_start % 128 - LOCAL, 0) // 128 * 128
        slot_start = tl.where(k_start < prefix, k_start, prefix + k_start - local_start) // 32
    else:
        slot_start = k_start // 32
    block = tl.make_block_ptr(
        base=mask_ptr + head * row_words,
        shape=(total_q, row_words),
        strides=(NUM_HEADS * row_words, 1),
        offsets=(q_start.to(tl.int32), slot_start.to(tl.int32)),
        block_shape=(BLOCK_M, BLOCK_N // 32),
        order=(1, 0),
    )
    packed = tl.load(block, boundary_check=(0, 1), padding_option="zero").to(tl.uint32)
    keep = (packed[:, :, None] & (1 << tl.arange(0, 32)[None, None, :]).to(tl.uint32)) != 0
    return tl.reshape(keep, (BLOCK_M, BLOCK_N))


@triton.jit
def _tanh_f32(x):
    ax = tl.abs(x)
    e = tl.math.exp(-2.0 * ax)
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0.0, t, -t)


@triton.jit
def _sdpa_acc_fwd_MxN(
    acc_ptr,
    l_i,
    m_i,
    q,  # Accumulator, local l, local m, query vector
    K_block_ptr,
    V_block_ptr,  # Key and value block pointers for current stage
    mask,
    qk_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    fp8_v: tl.constexpr,
    dropout_keep=None,
    inverse_keep_prob: tl.constexpr = 1.0,
    softcap=0.0,
    HAS_SOFTCAP: tl.constexpr = False,
):
    if mask is False:
        return acc_ptr, l_i, m_i
    # -- Compute qk ----

    # Load (transposed) K block
    k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    k_T = tl.trans(k)
    qk = tl.dot(q, k_T)
    # tl.extra.cann.extension.compile_hint(qk, "tile_cube_loop")

    qk = qk * qk_scale
    if HAS_SOFTCAP:
        qk = softcap * _tanh_f32(qk * (1.0 / softcap))
    if mask is not None and mask is not True:
        qk = tl.where(mask, qk, -1e6)  # 32B # bool

    m_ij = tl.maximum(m_i, tl.max(qk, 1, propagate_nan=True), propagate_nan=tl.PropagateNan.ALL)  # Scaled max
    qk = qk - m_ij[:, None]  # Stabilize

    # Softmax weights p = exp(qk)
    p = tl.math.exp(qk)

    p_pv = p if dropout_keep is None else tl.where(dropout_keep, p * inverse_keep_prob, 0.0)
    p_cast = p_pv.to(k_T.dtype)

    # Load corresponding V block
    v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

    # Softmax denominator (sum of each row)
    l_ij = tl.sum(p, 1)
    # -- Update m_i and l_i
    alpha = tl.math.exp(m_i - m_ij)  # Update factor: exp difference between old and new max
    l_i = l_i * alpha + l_ij  # Update softmax denominator
    # -- Update output accumulator --
    acc_ptr = acc_ptr * alpha[:, None]
    acc_ptr = tl.dot(p_cast, v, acc_ptr)
    # tl.extra.cann.extension.compile_hint(acc_ptr, "tile_cube_loop")

    # Update current block max
    m_i = m_ij

    # NOTE(zhangjihang): for training
    # Return accumulated output acc_ptr, softmax denominator l_i, and max value m_i
    return acc_ptr, l_i, m_i


@libentry()
@triton.jit(do_not_specialize=["bsz", "softcap"])
def _sdpa_infer_kernel(
    o_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    bsz,
    cu_q_lens_ptr,
    cu_total_seq_lens_ptr,
    scale,
    softcap,
    stride_ot,
    stride_oh,
    stride_od,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    causal_mask_ptr,
    causal_mask_m_size: tl.constexpr,
    causal_mask_n_size: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    GLOBAL_WINDOW: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr = False,
):
    tl.static_assert(HEAD_DIM <= BLOCK_D, "BLOCK_SIZE_D should not be less than HEAD_DIM")
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)

    cu_q_chunks = 0
    for b_id in range(bsz):
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)
        kv_start = tl.load(cu_total_seq_lens_ptr + b_id).to(tl.int32)
        kv_end = tl.load(cu_total_seq_lens_ptr + b_id + 1).to(tl.int32)
        q_seq_len = q_end - q_start
        kv_seq_len = kv_end - kv_start
        kv_computed_len = kv_seq_len - q_seq_len

        num_q_chunks = tl.cdiv(q_seq_len, BLOCK_M)

        prev_q_tasks = cu_q_chunks * NUM_Q_HEADS
        cu_q_chunks += num_q_chunks
        new_q_tasks = num_q_chunks * NUM_Q_HEADS
        for q_task_id in range((prev_q_tasks + pid) % n_programs, new_q_tasks, n_programs):
            q_block_id = q_task_id // NUM_Q_HEADS
            q_head_id = q_task_id % NUM_Q_HEADS
            if GQA_INTERLEAVE:
                kv_head_id = q_head_id % NUM_KV_HEADS
            else:
                kv_head_id = q_head_id // (NUM_Q_HEADS // NUM_KV_HEADS)

            q_block_start = q_block_id * BLOCK_M
            q_block_end = min(q_block_start + BLOCK_M, q_seq_len)
            q_block_len = q_block_end - q_block_start
            q_mask = (q_block_start + tl.arange(0, BLOCK_M)[:, None]) < q_seq_len

            cur_q_block_ptr = tl.make_block_ptr(
                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_qt, stride_qd),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_q_block = tl.load(cur_q_block_ptr, boundary_check=(0, 1), padding_option="zero")

            m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float("inf")
            l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
            acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

            num_global_window_blocks, non_global_window_start_block, num_total_blocks = _swa_split_blocks(
                q_block_start + kv_computed_len,
                q_block_len,
                kv_seq_len,
                BLOCK_N,
                IS_CAUSAL,
                GLOBAL_WINDOW,
                LOCAL_WINDOW,
            )

            num_blocks_to_process = num_global_window_blocks + (num_total_blocks - non_global_window_start_block)

            for idx in range(0, num_blocks_to_process):
                is_non_global = (idx >= num_global_window_blocks).to(tl.int32)
                kv_block_id = idx + is_non_global * (non_global_window_start_block - num_global_window_blocks)
                kv_block_start = kv_block_id * BLOCK_N
                kv_mask = (kv_block_start + tl.arange(0, BLOCK_N)[None, :]) < kv_seq_len

                if IS_CAUSAL:
                    q_pos = q_block_start + kv_computed_len
                    mask = gen_mask_causal_with_window(
                        causal_mask_ptr,
                        causal_mask_m_size,
                        causal_mask_n_size,
                        BLOCK_M,
                        BLOCK_N,
                        q_pos,
                        kv_block_start,
                        GLOBAL_WINDOW,
                        LOCAL_WINDOW,
                        q_seq_len,
                        kv_seq_len,
                    )
                else:
                    mask = q_mask & kv_mask

                cur_k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + kv_start * stride_kt + kv_head_id * stride_kh,
                    shape=(kv_seq_len, HEAD_DIM),
                    strides=(stride_kt, stride_kd),
                    offsets=(kv_block_start.to(tl.int32), 0),
                    block_shape=(BLOCK_N, BLOCK_D),
                    order=(1, 0),
                )
                cur_v_block_ptr = tl.make_block_ptr(
                    base=v_ptr + kv_start * stride_vt + kv_head_id * stride_vh,
                    shape=(kv_seq_len, HEAD_DIM),
                    strides=(stride_vt, stride_vd),
                    offsets=(kv_block_start.to(tl.int32), 0),
                    block_shape=(BLOCK_N, BLOCK_D),
                    order=(1, 0),
                )

                acc, l_i, m_i = _sdpa_acc_fwd_MxN(
                    acc,
                    l_i,
                    m_i,
                    cur_q_block,
                    cur_k_block_ptr,
                    cur_v_block_ptr,
                    mask,
                    scale,
                    HEAD_DIM,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_D,
                    v_ptr.dtype.element_ty == tl.float8e5,
                    None,
                    1.0,
                    softcap,
                    HAS_SOFTCAP,
                )

            cur_o_block_ptr = tl.make_block_ptr(
                base=o_ptr + q_start * stride_ot + q_head_id * stride_oh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_ot, stride_od),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            safe_l = tl.where(l_i == 0, 1.0, l_i)
            accumulator = acc / safe_l[:, None]
            tl.store(cur_o_block_ptr, accumulator.to(o_ptr.type.element_ty), boundary_check=(0, 1))


@torch.library.custom_op("mojo_npu_triton_a5::swa_infer", mutates_args=())
def swa_infer_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_q_lens: torch.Tensor, cu_k_lens: torch.Tensor,
    is_causal: bool, local_window_size: Optional[int], global_window_size: Optional[int],
    softmax_scale: float, gqa_interleave: bool, softcap: float = 0.0,
) -> torch.Tensor:
    if is_causal and local_window_size is None and global_window_size is None:
        local_window_size = k.shape[0]
    return swa_infer_impl(q, k, v, cu_q_lens, cu_k_lens, is_causal, local_window_size,
                          global_window_size, softmax_scale, gqa_interleave, softcap=softcap)


@swa_infer_fwd.register_fake
def _swa_infer_fake(q, k, v, cu_q_lens, cu_k_lens, is_causal, local_window_size,
                    global_window_size, softmax_scale, gqa_interleave, softcap=0.0):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def swa_infer_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q_lens: torch.Tensor,  # [bsz + 1]
    cu_total_seq_lens: torch.Tensor,  # [bsz + 1]
    is_causal: bool = True,
    local_window_size: Optional[int] = None,
    global_window_size: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    gqa_interleave: bool = False,
    softcap: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if global_window_size is None:
        global_window_size = 0

    if q.dtype == torch.float32 or q.shape[-1] > 128:
        BLOCK_M = 64
        BLOCK_N = 64
    else:
        BLOCK_M = 128
        BLOCK_N = 128

    causal_mask = get_mask_causal_with_window(
        BLOCK_M,
        BLOCK_N,
        local_window_size,
        global_window_size,
    )
    causal_mask_m_size, causal_mask_n_size = causal_mask.shape

    bsz = cu_q_lens.shape[0] - 1
    tot_q_toks, num_q_heads, head_dim = q.shape
    tot_kv_toks, num_kv_heads, _ = k.shape

    if softmax_scale is None:
        softmax_scale = 1.0 / (head_dim**0.5)

    o = torch.zeros_like(q, memory_format=torch.contiguous_format)

    BLOCK_D = head_dim

    cube_num = get_num_cores("cube")
    grid = (cube_num,)

    _sdpa_infer_kernel[grid](
        o,
        q,
        k,
        v,
        bsz,
        cu_q_lens,
        cu_total_seq_lens,
        softmax_scale,
        float(softcap),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        causal_mask,
        causal_mask_m_size,
        causal_mask_n_size,
        is_causal,
        global_window_size,
        local_window_size,
        num_q_heads,
        num_kv_heads,
        gqa_interleave,
        head_dim,
        BLOCK_M,
        BLOCK_N,
        BLOCK_D,
        softcap > 0.0,
        enable_ubuf_saving=True,
        limit_auto_multi_buffer_of_local_buffer="no-l0c",
        limit_auto_multi_buffer_buffer="no-limit",
        hfusion_enable_multiple_consumer_fusion=True,
        intra_cache_num=3,
        inter_cache_num=2,
    )
    return o


@libentry()
@triton.jit
def _swa_paged_prefill_kernel(
    o_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    bsz,
    cu_q_lens_ptr,
    kv_lens_ptr,
    block_table_ptr,
    scale,
    stride_ot,
    stride_oh,
    stride_od,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_kh,
    stride_kt,
    stride_kd,
    stride_vp,
    stride_vh,
    stride_vt,
    stride_vd,
    stride_block_table_b,
    stride_block_table_p,
    causal_mask_ptr,
    causal_mask_m_size: tl.constexpr,
    causal_mask_n_size: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    GLOBAL_WINDOW: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    tl.static_assert(HEAD_DIM <= BLOCK_D, "BLOCK_SIZE_D should not be less than HEAD_DIM")
    tl.static_assert(PAGE_SIZE % BLOCK_N == 0, "BLOCK_N must be a divisor of PAGE_SIZE")

    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)

    cu_q_chunks = 0
    for b_id in range(bsz):
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)
        kv_seq_len = tl.load(kv_lens_ptr + b_id).to(tl.int32)
        q_seq_len = q_end - q_start
        kv_computed_len = kv_seq_len - q_seq_len

        num_q_chunks = tl.cdiv(q_seq_len, BLOCK_M)

        prev_q_tasks = cu_q_chunks * NUM_Q_HEADS
        cu_q_chunks += num_q_chunks
        new_q_tasks = num_q_chunks * NUM_Q_HEADS
        for q_task_id in range((n_programs - prev_q_tasks % n_programs + pid) % n_programs, new_q_tasks, n_programs):
            q_block_id = q_task_id // NUM_Q_HEADS
            q_head_id = q_task_id % NUM_Q_HEADS
            if GQA_INTERLEAVE:
                kv_head_id = q_head_id % NUM_KV_HEADS
            else:
                kv_head_id = q_head_id // (NUM_Q_HEADS // NUM_KV_HEADS)

            q_block_start = q_block_id * BLOCK_M
            q_block_end = min(q_block_start + BLOCK_M, q_seq_len)
            q_block_len = q_block_end - q_block_start
            cur_q_block_ptr = tl.make_block_ptr(
                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_qt, stride_qd),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_q_block = tl.load(cur_q_block_ptr, boundary_check=(0, 1), padding_option="zero")

            m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float("inf")
            l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
            acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

            num_global_window_blocks, non_global_window_start_block, num_total_blocks = _swa_split_blocks(
                q_block_start + kv_computed_len,
                q_block_len,
                kv_seq_len,
                BLOCK_N,
                IS_CAUSAL,
                GLOBAL_WINDOW,
                LOCAL_WINDOW,
            )
            num_calced_blocks = num_global_window_blocks + (num_total_blocks - non_global_window_start_block)
            for kv_block_iter in range(num_calced_blocks):
                cond = kv_block_iter < num_global_window_blocks
                kv_block_id = cond * kv_block_iter + (1 - cond) * (
                            non_global_window_start_block + kv_block_iter - num_global_window_blocks)
                kv_block_start = kv_block_id * BLOCK_N
                kv_block_end = min(kv_block_start + BLOCK_N, kv_seq_len)
                kv_block_len = kv_block_end - kv_block_start
                logical_page_id = kv_block_start // PAGE_SIZE
                kv_block_start_in_page = kv_block_start % PAGE_SIZE
                physical_page_id = tl.load(
                    block_table_ptr + b_id * stride_block_table_b + logical_page_id * stride_block_table_p
                )

                if IS_CAUSAL:
                    mask = gen_mask_causal_with_window(
                        causal_mask_ptr,
                        causal_mask_m_size,
                        causal_mask_n_size,
                        BLOCK_M,
                        BLOCK_N,
                        q_block_start + kv_computed_len,
                        kv_block_start,
                        GLOBAL_WINDOW,
                        LOCAL_WINDOW,
                        q_seq_len,
                        kv_seq_len,
                    )
                else:
                    mask = tl.full((BLOCK_M, BLOCK_N), 1,  dtype=tl.int1)

                cur_k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + physical_page_id * stride_kp + kv_head_id * stride_kh + kv_block_start_in_page * stride_kt,
                    shape=(kv_block_len, HEAD_DIM),
                    strides=(stride_kt, stride_kd),
                    offsets=(0, 0),
                    block_shape=(BLOCK_N, BLOCK_D),
                    order=(1, 0),
                )
                cur_v_block_ptr = tl.make_block_ptr(
                    base=v_ptr + physical_page_id * stride_vp + kv_head_id * stride_vh + kv_block_start_in_page * stride_vt,
                    shape=(kv_block_len, HEAD_DIM),
                    strides=(stride_vt, stride_vd),
                    offsets=(0, 0),
                    block_shape=(BLOCK_N, BLOCK_D),
                    order=(1, 0),
                )
                acc, l_i, m_i = _sdpa_acc_fwd_MxN(
                    acc,
                    l_i,
                    m_i,
                    cur_q_block,
                    cur_k_block_ptr,
                    cur_v_block_ptr,
                    mask,
                    scale,
                    HEAD_DIM,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_D,
                    v_ptr.dtype.element_ty == tl.float8e5,
                    None,
                    1.0,
                    0.0,
                    False,
                )

            cur_o_block_ptr = tl.make_block_ptr(
                base=o_ptr + q_start * stride_ot + q_head_id * stride_oh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_ot, stride_od),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            safe_l = tl.where(l_i == 0, 1.0, l_i)
            accumulator = acc / safe_l[:, None]
            tl.store(cur_o_block_ptr, accumulator.to(o_ptr.type.element_ty), boundary_check=(0, 1))


@libentry()
@triton.jit
def _swa_paged_prefill_aggregation_kernel(
    o_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    bsz,
    cu_q_lens_ptr,
    kv_lens_ptr,
    block_table_ptr,
    scale,
    stride_ot,
    stride_oh,
    stride_od,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_kh,
    stride_kt,
    stride_kd,
    stride_vp,
    stride_vh,
    stride_vt,
    stride_vd,
    stride_block_table_b,
    stride_block_table_p,
    causal_mask_ptr,
    causal_mask_m_size: tl.constexpr,
    causal_mask_n_size: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    GLOBAL_WINDOW: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_AGGREGATION_NUM: tl.constexpr
):
    tl.static_assert(HEAD_DIM <= BLOCK_D, "BLOCK_SIZE_D should not be less than HEAD_DIM")
    tl.static_assert(PAGE_SIZE % BLOCK_N == 0, "BLOCK_N must be a divisor of PAGE_SIZE")

    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)

    cu_q_chunks = 0
    for b_id in range(bsz):
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)
        kv_seq_len = tl.load(kv_lens_ptr + b_id).to(tl.int32)
        q_seq_len = q_end - q_start
        kv_computed_len = kv_seq_len - q_seq_len

        num_q_chunks = tl.cdiv(q_seq_len, BLOCK_M)

        prev_q_tasks = cu_q_chunks * NUM_Q_HEADS
        cu_q_chunks += num_q_chunks
        new_q_tasks = num_q_chunks * NUM_Q_HEADS
        for q_task_id in range((n_programs - prev_q_tasks % n_programs + pid) % n_programs, new_q_tasks, n_programs):
            q_block_id = q_task_id // NUM_Q_HEADS
            q_head_id = q_task_id % NUM_Q_HEADS
            if GQA_INTERLEAVE:
                kv_head_id = q_head_id % NUM_KV_HEADS
            else:
                kv_head_id = q_head_id // (NUM_Q_HEADS // NUM_KV_HEADS)

            q_block_start = q_block_id * BLOCK_M
            q_block_end = min(q_block_start + BLOCK_M, q_seq_len)
            q_block_len = q_block_end - q_block_start

            cur_q_block_ptr = tl.make_block_ptr(
                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_qt, stride_qd),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_q_block = tl.load(cur_q_block_ptr, boundary_check=(0, 1), padding_option="zero")

            m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float("inf")
            l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
            acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

            num_global_window_blocks, non_global_window_start_block, num_total_blocks = _swa_split_blocks(
                q_block_start + kv_computed_len,
                q_block_len,
                kv_seq_len,
                BLOCK_N,
                IS_CAUSAL,
                GLOBAL_WINDOW,
                LOCAL_WINDOW,
            )
            num_global_window_blocks = tl.cdiv(num_global_window_blocks, PAGE_AGGREGATION_NUM) * PAGE_AGGREGATION_NUM
            non_global_window_start_block = max(num_global_window_blocks, non_global_window_start_block)
            num_calced_blocks = num_global_window_blocks + max(num_total_blocks - non_global_window_start_block, 0)
            num_calced_blocks = min(num_calced_blocks, num_total_blocks)
            for kv_block_iter in range(0, num_calced_blocks, PAGE_AGGREGATION_NUM):
                cond = kv_block_iter < num_global_window_blocks
                kv_block_id = cond * kv_block_iter + (1 - cond) * (
                        non_global_window_start_block + kv_block_iter - num_global_window_blocks)
                kv_block_start = kv_block_id * BLOCK_N

                if IS_CAUSAL:
                    mask = gen_mask_causal_with_window(
                        causal_mask_ptr,
                        causal_mask_m_size,
                        causal_mask_n_size,
                        BLOCK_M,
                        BLOCK_N * PAGE_AGGREGATION_NUM,
                        q_block_start + kv_computed_len,
                        kv_block_start,
                        GLOBAL_WINDOW,
                        LOCAL_WINDOW,
                        q_seq_len,
                        kv_seq_len,
                    )
                else:
                    mask = tl.full((BLOCK_M, BLOCK_N), 1,  dtype=tl.int1)

                k = tl.zeros((PAGE_AGGREGATION_NUM * BLOCK_N, BLOCK_D), dtype=k_ptr.dtype.element_ty)
                for page_iter in tl.extra.cann.extension.parallel(0, PAGE_AGGREGATION_NUM):
                    kv_block_start = (kv_block_id + page_iter) * BLOCK_N
                    kv_block_end = min(kv_block_start + BLOCK_N, kv_seq_len)
                    kv_block_len = max(kv_block_end - kv_block_start, 0)
                    logical_page_id = min(kv_block_start // PAGE_SIZE, stride_block_table_b - 1)
                    physical_page_id = tl.load(
                        block_table_ptr + b_id * stride_block_table_b + logical_page_id * stride_block_table_p
                    )
                    cur_k_block_ptr = tl.make_block_ptr(
                        base=k_ptr + physical_page_id * stride_kp + kv_head_id * stride_kh,
                        shape=(kv_block_len, HEAD_DIM),
                        strides=(stride_kt, stride_kd),
                        offsets=(0, 0),
                        block_shape=(BLOCK_N, BLOCK_D),
                        order=(1, 0),
                    )
                    k_slice = tl.load(cur_k_block_ptr, boundary_check=(
                        0, 1), padding_option="zero")
                    k = tl.extra.cann.extension.insert_slice(k, k_slice, offsets=(page_iter * BLOCK_N, 0),
                                                             sizes=(BLOCK_N, BLOCK_D),
                                                             strides=(1, 1))
                k_T = tl.trans(k)
                qk = tl.dot(cur_q_block, k_T)
                qk = qk * scale
                if IS_CAUSAL:
                    qk = tl.where(mask, qk, -1e6)
                m_ij = tl.maximum(m_i, tl.max(qk, 1, propagate_nan=True), propagate_nan=tl.PropagateNan.ALL)

                qk = qk - m_ij[:, None]
                p = tl.math.exp(qk)
                p_cast = p.to(k_T.dtype)
                l_ij = tl.sum(p, 1)
                alpha = tl.math.exp(m_i - m_ij)
                m_i = m_ij
                l_i = l_i * alpha + l_ij
                acc = acc * alpha[:, None]
                v = tl.zeros((PAGE_AGGREGATION_NUM * BLOCK_N, BLOCK_D), dtype=v_ptr.dtype.element_ty)
                for page_iter in tl.extra.cann.extension.parallel(0, PAGE_AGGREGATION_NUM):
                    kv_block_start = (kv_block_id + page_iter) * BLOCK_N
                    kv_block_end = min(kv_block_start + BLOCK_N, kv_seq_len)
                    kv_block_len = max(kv_block_end - kv_block_start, 0)
                    logical_page_id = min(kv_block_start // PAGE_SIZE, stride_block_table_b - 1)
                    physical_page_id = tl.load(
                        block_table_ptr + b_id * stride_block_table_b + logical_page_id * stride_block_table_p
                    )
                    cur_v_block_ptr = tl.make_block_ptr(
                        base=v_ptr + physical_page_id * stride_vp + kv_head_id * stride_vh,
                        shape=(kv_block_len, HEAD_DIM),
                        strides=(stride_vt, stride_vd),
                        offsets=(0, 0),
                        block_shape=(BLOCK_N, BLOCK_D),
                        order=(1, 0),
                    )
                    v_slice = tl.load(cur_v_block_ptr, boundary_check=(0, 1), padding_option="zero")
                    v = tl.extra.cann.extension.insert_slice(v, v_slice, offsets=(page_iter * BLOCK_N, 0),
                                                             sizes=(BLOCK_N, BLOCK_D),
                                                             strides=(1, 1))
                acc = tl.dot(p_cast, v, acc)

            # cur_o_block_ptr = tl.advance(o_block_ptr, (q_block_start.to(tl.int32), 0))
            cur_o_block_ptr = tl.make_block_ptr(
                base=o_ptr + q_start * stride_ot + q_head_id * stride_oh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_ot, stride_od),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            safe_l = tl.where(l_i == 0, 1.0, l_i)
            accumulator = acc / safe_l[:, None]
            tl.store(cur_o_block_ptr, accumulator.to(o_ptr.type.element_ty), boundary_check=(0, 1))



def swa_paged_prefill_impl(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_q_lens: torch.Tensor,  # [bsz + 1]
    kvlens: torch.Tensor,  # [bsz + 1]
    block_table: torch.Tensor,  # [bsz, num_kv_blocks]
    is_causal: bool = True,
    local_window_size: Optional[int] = None,
    global_window_size: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    gqa_interleave: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:

    bsz = cu_q_lens.shape[0] - 1
    tot_q_toks, num_q_heads, head_dim = q.shape
    _, num_kv_heads, page_size, _ = k_cache.shape

    if softmax_scale is None:
        softmax_scale = 1.0 / (head_dim**0.5)

    o = torch.zeros_like(q, memory_format=torch.contiguous_format)
    if q.dtype == torch.float32:
        BLOCK_M = min(64, triton.next_power_of_2(tot_q_toks))
        BLOCK_N = min(64, triton.next_power_of_2(page_size))
    elif head_dim > 128:
        BLOCK_M = min(64, triton.next_power_of_2(tot_q_toks))
        BLOCK_N = min(128, triton.next_power_of_2(page_size))
    else:
        BLOCK_M = min(128, triton.next_power_of_2(tot_q_toks))
        BLOCK_N = min(128, triton.next_power_of_2(page_size))

    BLOCK_D = head_dim
    cube_num = get_num_cores("cube")

    num_q_chunks = triton.cdiv(tot_q_toks, BLOCK_M)
    num_tasks = num_q_chunks * num_q_heads
    n_programs = min(cube_num, num_tasks)
    grid = (n_programs,)

    if global_window_size is None:
        global_window_size = 0

    causal_mask = get_mask_causal_with_window(
        BLOCK_M,
        BLOCK_N,
        local_window_size,
        global_window_size
    )
    causal_mask_m_size, causal_mask_n_size = causal_mask.shape

    if page_size < 128 and 128 % page_size == 0:
        PAGE_AGGREGATION_NUM = 128 // page_size
        _swa_paged_prefill_aggregation_kernel[grid](
            o,
            q,
            k_cache,
            v_cache,
            bsz,
            cu_q_lens,
            kvlens,
            block_table,
            softmax_scale,
            o.stride(0),
            o.stride(1),
            o.stride(2),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            block_table.stride(0),
            block_table.stride(1),
            causal_mask,
            causal_mask_m_size,
            causal_mask_n_size,
            is_causal,
            global_window_size,
            local_window_size,
            num_q_heads,
            num_kv_heads,
            gqa_interleave,
            head_dim,
            BLOCK_M,
            BLOCK_N,
            BLOCK_D,
            page_size,
            PAGE_AGGREGATION_NUM,
            enable_dynamic_cv_pipeline=True,
            enable_cube_block_merge=True,
        )
    else:
        _swa_paged_prefill_kernel[grid](
            o,
            q,
            k_cache,
            v_cache,
            bsz,
            cu_q_lens,
            kvlens,
            block_table,
            softmax_scale,
            o.stride(0),
            o.stride(1),
            o.stride(2),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            block_table.stride(0),
            block_table.stride(1),
            causal_mask,
            causal_mask_m_size,
            causal_mask_n_size,
            is_causal,
            global_window_size,
            local_window_size,
            num_q_heads,
            num_kv_heads,
            gqa_interleave,
            head_dim,
            BLOCK_M,
            BLOCK_N,
            BLOCK_D,
            page_size,
            limit_auto_multi_buffer_of_local_buffer="no-l0c",
            limit_auto_multi_buffer_buffer="no-limit",
            hfusion_enable_multiple_consumer_fusion=True,
            intra_cache_num=3,
            inter_cache_num=2,
        )
    return o


@triton.jit
def _sdpa_acc_fwd_1xN(
    acc_ptr,
    l_i,
    m_i,
    q,  # Accumulator, local l, local m, query vector
    K_block_ptr,
    V_block_ptr,  # Key and value block pointers for current stage
    mask,
    qk_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    fp8_v: tl.constexpr,
):
    if mask is False:
        return acc_ptr, l_i, m_i
    # -- Compute qk ----
                    
    # Load K block
    k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    qk = tl.sum((q[None, :] * k).to(tl.float32), axis=1)

    qk = qk * qk_scale
    if mask is not None and mask is not True:
        qk = tl.where(mask, qk, float("-inf"))  # 32B # bool

    m_ij = tl.maximum(m_i, tl.max(qk, 0,propagate_nan=tl.PropagateNan.ALL),propagate_nan=tl.PropagateNan.ALL)  # Scaled max
    qk = qk - m_ij  # Stabilize

    # Softmax weights p = exp(qk)
    p = tl.math.exp(qk)

    p_cast = p.to(k.dtype)

    # Load corresponding V block
    v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

    # Softmax denominator (sum of each row)
    l_ij = tl.sum(p, axis=0)
    # -- Update m_i and l_i
    alpha = tl.math.exp(m_i - m_ij)  # Update factor: exp difference between old and new max
    l_i = l_i * alpha + l_ij  # Update softmax denominator
    # -- Update output accumulator --
    acc_ptr = acc_ptr * alpha
    acc_ptr += tl.sum((p_cast[:, None] * v).to(tl.float32), axis=0)

    # Update current block max
    m_i = m_ij

    # NOTE(zhangjihang): for training
    return acc_ptr, l_i, m_i


@libentry()
@triton.jit
def _swa_paged_decode_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    o_ptr,
    seqlens_ptr,
    block_tables_ptr,
    BATCH_SIZE,
    NUM_TOTAL_BLOCKS,
    MAX_NUM_BLOCKS_PER_SEQ,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_k_block,
    stride_k_head,
    stride_k_blksz,
    stride_k_dim,
    stride_v_block,
    stride_v_head,
    stride_v_blksz,
    stride_v_dim,
    stride_ob,
    stride_oh,
    stride_od,
    stride_bt_batch,
    stride_bt_block,
    softmax_scale,
    GLOBAL_WINDOW: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    GROUP_SIZE: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
    tl.static_assert(HEAD_DIM <= BLOCK_SIZE_D, "HEAD_DIM should be <= BLOCK_SIZE_D")
    tl.static_assert(PAGE_SIZE % BLOCK_SIZE_N == 0, "BLOCK_SIZE_N must be a divisor of PAGE_SIZE")

    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)

    num_tasks = BATCH_SIZE * NUM_KV_HEADS

    for kv_task_id in range(pid, num_tasks, n_progs):
        kv_head_id = kv_task_id % NUM_KV_HEADS
        b_id = kv_task_id // NUM_KV_HEADS

        kv_seq_len = tl.load(seqlens_ptr + b_id)

        g_offsets = tl.arange(0, GROUP_SIZE)
        if GQA_INTERLEAVE:
            q_head_ids = kv_head_id + g_offsets * NUM_KV_HEADS
        else:
            q_head_ids = kv_head_id * GROUP_SIZE + g_offsets

        offs_d = tl.arange(0, BLOCK_SIZE_D)
        q_ptrs = q_ptr + b_id * stride_qb + q_head_ids[:, None] * stride_qh + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=offs_d[None, :] < HEAD_DIM, other=0.0)

        m_i = tl.zeros((GROUP_SIZE,), dtype=tl.float32) - float("inf")
        l_i = tl.zeros((GROUP_SIZE,), dtype=tl.float32)
        acc = tl.zeros((GROUP_SIZE, BLOCK_SIZE_D), dtype=tl.float32)

        num_global_window_blocks, non_global_window_start_block, num_total_blocks = _swa_split_blocks(
            kv_seq_len - 1,
            1,
            kv_seq_len,
            BLOCK_SIZE_N,
            True,
            GLOBAL_WINDOW,
            LOCAL_WINDOW,
        )


        for kv_block_id in range(num_global_window_blocks):
            kv_block_start = kv_block_id * BLOCK_SIZE_N
            kv_block_end = min(kv_block_start + BLOCK_SIZE_N, kv_seq_len)
            kv_block_len = kv_block_end - kv_block_start
            logical_page_id = kv_block_start // PAGE_SIZE
            kv_block_start_in_page = kv_block_start % PAGE_SIZE
            physical_page_id = tl.load(
                block_tables_ptr + b_id * stride_bt_batch + logical_page_id * stride_bt_block
            )
            K_T_block_ptr = tl.make_block_ptr(
                base=k_cache_ptr + physical_page_id * stride_k_block + kv_head_id * stride_k_head + kv_block_start_in_page * stride_k_blksz,
                shape=(HEAD_DIM, kv_block_len),
                strides=(stride_k_dim, stride_k_blksz),
                offsets=(0, 0),
                block_shape=(BLOCK_SIZE_D, BLOCK_SIZE_N),
                order=(0, 1),
            )
            V_block_ptr = tl.make_block_ptr(
                base=v_cache_ptr + physical_page_id * stride_v_block + kv_head_id * stride_v_head + kv_block_start_in_page * stride_v_blksz,
                shape=(kv_block_len, HEAD_DIM),
                strides=(stride_v_blksz, stride_v_dim),
                offsets=(0, 0),
                block_shape=(BLOCK_SIZE_N, BLOCK_SIZE_D),
                order=(1, 0),
            )
            gw_mask = (kv_block_start + tl.arange(0, BLOCK_SIZE_N)) < GLOBAL_WINDOW
            if LOCAL_WINDOW is not None:
                sw_mask = (kv_block_start + tl.arange(0, BLOCK_SIZE_N) + LOCAL_WINDOW) >= (kv_seq_len - 1)
                gw_mask = gw_mask | sw_mask
            kv_mask = tl.arange(0, BLOCK_SIZE_N) < kv_block_len
            mask = gw_mask & kv_mask

            k_T = tl.load(K_T_block_ptr, boundary_check=(0, 1), padding_option="zero")
            v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

            qk = tl.dot(q, k_T)
            qk = qk * softmax_scale + tl.where(mask[None, :], 0.0, -2.0**30)

            m_ij = tl.maximum(m_i, tl.max(qk, 1, propagate_nan=True), propagate_nan=tl.PropagateNan.ALL)
            p = tl.math.exp(qk - m_ij[:, None])

            pv = tl.dot(p.to(k_T.dtype), v)

            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp(m_i - m_ij)

            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None] + pv

            m_i = m_ij

        for kv_block_id in range(non_global_window_start_block, num_total_blocks):
            kv_block_start = kv_block_id * BLOCK_SIZE_N
            kv_block_end = min(kv_block_start + BLOCK_SIZE_N, kv_seq_len)
            kv_block_len = kv_block_end - kv_block_start
            logical_page_id = kv_block_start // PAGE_SIZE
            kv_block_start_in_page = kv_block_start % PAGE_SIZE
            physical_page_id = tl.load(
                block_tables_ptr + b_id * stride_bt_batch + logical_page_id * stride_bt_block
            )
            K_T_block_ptr = tl.make_block_ptr(
                base=k_cache_ptr + physical_page_id * stride_k_block + kv_head_id * stride_k_head + kv_block_start_in_page * stride_k_blksz,
                shape=(HEAD_DIM, kv_block_len),
                strides=(stride_k_dim, stride_k_blksz),
                offsets=(0, 0),
                block_shape=(BLOCK_SIZE_D, BLOCK_SIZE_N),
                order=(0, 1),
            )
            V_block_ptr = tl.make_block_ptr(
                base=v_cache_ptr + physical_page_id * stride_v_block + kv_head_id * stride_v_head + kv_block_start_in_page * stride_v_blksz,
                shape=(kv_block_len, HEAD_DIM),
                strides=(stride_v_blksz, stride_v_dim),
                offsets=(0, 0),
                block_shape=(BLOCK_SIZE_N, BLOCK_SIZE_D),
                order=(1, 0),
            )
            
            kv_mask = tl.arange(0, BLOCK_SIZE_N) < kv_block_len
            if LOCAL_WINDOW is not None:
                sw_mask = (kv_block_start + tl.arange(0, BLOCK_SIZE_N) + LOCAL_WINDOW) >= (kv_seq_len - 1)
                mask = kv_mask & sw_mask
            else:
                mask = kv_mask

            k_T = tl.load(K_T_block_ptr, boundary_check=(0, 1), padding_option="zero")
            v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

            qk = tl.dot(q, k_T)
            qk = qk * softmax_scale + tl.where(mask[None, :], 0.0, -2.0**30)

            m_ij = tl.maximum(m_i, tl.max(qk, 1, propagate_nan=True), propagate_nan=tl.PropagateNan.ALL)
            p = tl.math.exp(qk - m_ij[:, None])

            pv = tl.dot(p.to(k_T.dtype), v)

            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp(m_i - m_ij)

            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None] + pv

            m_i = m_ij

        if kv_seq_len > 0:
            acc = acc / l_i[:, None]

        o_ptrs = o_ptr + b_id * stride_ob + q_head_ids[:, None] * stride_oh + offs_d[None, :] * stride_od
        tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty), mask=offs_d[None, :] < HEAD_DIM)


def swa_paged_decode_impl(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    seqlens: torch.Tensor,
    block_tables: torch.Tensor,
    local_window_size: Optional[int] = None,
    global_window_size: Optional[int] = None,
    gqa_interleave: bool = False,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    batch_size, num_q_heads, head_dim = q.shape
    num_total_blocks, num_kv_heads, page_size, head_dim_cache = key_cache.shape

    max_num_blocks_per_seq = block_tables.shape[1]

    assert head_dim == head_dim_cache
    if softmax_scale is None:
        softmax_scale = 1.0 / (head_dim**0.5)

    o = torch.empty_like(q, memory_format=torch.contiguous_format)

    cube_num = get_num_cores("cube")
    grid = (cube_num, )
    BLOCK_SIZE_D = triton.next_power_of_2(head_dim)
    max_block_n = 64 if head_dim > 128 else 128
    BLOCK_SIZE_N = min(max_block_n, triton.next_power_of_2(page_size))

    # Note(chenyifan): 
    #   under swa, the kv workload is rather evenly across diffrent queries,
    #   so we have low necessity to apply split-kv strategy             

    _swa_paged_decode_kernel[grid](
        q,
        key_cache,
        value_cache,
        o,
        seqlens,
        block_tables,
        batch_size,
        num_total_blocks,
        max_num_blocks_per_seq,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.stride(3),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        value_cache.stride(3),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        block_tables.stride(0),
        block_tables.stride(1),
        softmax_scale,
        global_window_size,
        local_window_size,
        num_q_heads,
        num_kv_heads,
        gqa_interleave,
        head_dim,
        page_size,
        BLOCK_SIZE_D=BLOCK_SIZE_D,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
    )
    return o


# Packed batches change bsz and the token-derived LSE leading stride at runtime.
# Keep the fixed contiguous Q/K/V/O strides specialized for alignment lowering.
@libentry()
@triton.jit(do_not_specialize=["bsz", "stride_lse_h", "dropout_row_words", "softcap"])
def _swa_fwd_kernel(
    o_ptr,
    o_f32_ptr,
    lse_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    bsz,
    cu_q_lens_ptr,
    cu_total_seq_lens_ptr,
    scale,
    softcap,
    dropout_mask_ptr,
    dropout_row_words,
    DROPOUT_P: tl.constexpr,
    stride_ot,
    stride_oh,
    stride_od,
    stride_ot_f32,
    stride_oh_f32,
    stride_od_f32,
    stride_lse_h,
    stride_lse_t,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    causal_mask_ptr,
    causal_mask_m_size: tl.constexpr,
    causal_mask_n_size: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    GLOBAL_WINDOW: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    OUTPUT_F32: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tl.static_assert(HEAD_DIM <= BLOCK_D, "BLOCK_SIZE_D should not be less than HEAD_DIM")
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)

    cu_q_chunks = 0
    for b_id in range(bsz):
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)
        kv_start = tl.load(cu_total_seq_lens_ptr + b_id).to(tl.int32)
        kv_end = tl.load(cu_total_seq_lens_ptr + b_id + 1).to(tl.int32)
        q_seq_len = q_end - q_start
        kv_seq_len = kv_end - kv_start
        kv_computed_len = kv_seq_len - q_seq_len

        num_q_chunks = tl.cdiv(q_seq_len, BLOCK_M)

        prev_q_tasks = cu_q_chunks * NUM_Q_HEADS
        cu_q_chunks += num_q_chunks
        new_q_tasks = num_q_chunks * NUM_Q_HEADS
        for q_task_id in range((prev_q_tasks + pid) % n_programs, new_q_tasks, n_programs):
            q_block_id = q_task_id // NUM_Q_HEADS
            q_head_id = q_task_id % NUM_Q_HEADS
            if GQA_INTERLEAVE:
                kv_head_id = q_head_id % NUM_KV_HEADS
            else:
                kv_head_id = q_head_id // (NUM_Q_HEADS // NUM_KV_HEADS)

            lse_i_ptr = lse_ptr + q_head_id * stride_lse_h + q_start * stride_lse_t
            q_block_start = q_block_id * BLOCK_M
            q_block_end = min(q_block_start + BLOCK_M, q_seq_len)
            q_block_len = q_block_end - q_block_start
            q_mask = (q_block_start + tl.arange(0, BLOCK_M)[:, None]) < q_seq_len
            # cur_q_block_ptr = tl.advance(q_block_ptr, (q_block_start.to(tl.int32), 0))
            cur_q_block_ptr = tl.make_block_ptr(
                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_qt, stride_qd),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_q_block = tl.load(cur_q_block_ptr, boundary_check=(0, 1), padding_option="zero")

            num_global_window_blocks, non_global_window_start_block, num_total_blocks = _swa_split_blocks(
                q_block_start + kv_computed_len,
                q_block_len,
                kv_seq_len,
                BLOCK_N,
                IS_CAUSAL,
                GLOBAL_WINDOW,
                LOCAL_WINDOW,
            )

            m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float("inf")
            l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
            acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

            # 计算需要处理的 block 总数
            num_blocks_to_process = num_global_window_blocks + (num_total_blocks - non_global_window_start_block)

            for idx in range(0, num_blocks_to_process):
                # 映射 idx 到实际的 kv_block_id（无分支，避免 scf.if 在 NPU 后端的 codegen 问题）
                is_non_global = (idx >= num_global_window_blocks).to(tl.int32)
                kv_block_id = idx + is_non_global * (non_global_window_start_block - num_global_window_blocks)
                kv_block_start = kv_block_id * BLOCK_N
                kv_mask = (kv_block_start + tl.arange(0, BLOCK_N)[None, :]) < kv_seq_len

                if IS_CAUSAL:
                    q_pos = q_block_start + kv_computed_len
                    # kv_block_end = kv_block_start + BLOCK_N
                    # if q_pos < GLOBAL_WINDOW and kv_block_end <= q_pos + 1:
                    #     is_full_mask = True
                    # else:
                    mask = gen_mask_causal_with_window(
                        causal_mask_ptr,
                        causal_mask_m_size,
                        causal_mask_n_size,
                        BLOCK_M,
                        BLOCK_N,
                        q_pos,
                        kv_block_start,
                        GLOBAL_WINDOW,
                        LOCAL_WINDOW,
                        q_seq_len,
                        kv_seq_len,
                    )
                    # mask = q_mask & kv_mask
                else:
                    mask = q_mask & kv_mask
                cur_k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + kv_start * stride_kt + kv_head_id * stride_kh,
                    shape=(kv_seq_len, HEAD_DIM),
                    strides=(stride_kt, stride_kd),
                    offsets=(kv_block_start.to(tl.int32), 0),
                    block_shape=(BLOCK_N, BLOCK_D),
                    order=(1, 0),
                )
                cur_v_block_ptr = tl.make_block_ptr(
                    base=v_ptr + kv_start * stride_vt + kv_head_id * stride_vh,
                    shape=(kv_seq_len, HEAD_DIM),
                    strides=(stride_vt, stride_vd),
                    offsets=(kv_block_start.to(tl.int32), 0),
                    block_shape=(BLOCK_N, BLOCK_D),
                    order=(1, 0),
                )

                dropout_keep = None
                if DROPOUT_P > 0:
                    dropout_keep = _load_dropout_mask(
                        dropout_mask_ptr,
                        q_start + q_block_start,
                        kv_block_start,
                        q_block_start + kv_computed_len,
                        q_block_start,
                        q_head_id,
                        dropout_row_words,
                        stride_lse_h,
                        NUM_Q_HEADS,
                        BLOCK_M,
                        BLOCK_N,
                        IS_CAUSAL,
                        GLOBAL_WINDOW,
                        LOCAL_WINDOW,
                    )
                acc, l_i, m_i = _sdpa_acc_fwd_MxN(
                    acc,
                    l_i,
                    m_i,
                    cur_q_block,
                    cur_k_block_ptr,
                    cur_v_block_ptr,
                    mask,
                    scale,
                    HEAD_DIM,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_D,
                    v_ptr.dtype.element_ty == tl.float8e5,
                    dropout_keep,
                    1.0 / (1.0 - DROPOUT_P),
                    softcap,
                    HAS_SOFTCAP,
                )

            lse_i = m_i + tl.math.log(l_i)
            lse_i_offs = (q_block_start + tl.arange(0, BLOCK_M)).to(tl.int32)
            lse_i_mask = lse_i_offs < q_seq_len
            tl.store(lse_i_ptr + lse_i_offs * stride_lse_t, lse_i, mask=lse_i_mask)
            # cur_o_block_ptr = tl.advance(o_block_ptr, (q_block_start.to(tl.int32), 0))
            cur_o_block_ptr = tl.make_block_ptr(
                base=o_ptr + q_start * stride_ot + q_head_id * stride_oh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_ot, stride_od),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            safe_l = tl.where(l_i == 0, 1.0, l_i)
            accumulator = acc / safe_l[:, None]
            tl.store(cur_o_block_ptr, accumulator.to(o_ptr.type.element_ty), boundary_check=(0, 1))
            if OUTPUT_F32:
                # cur_o_f32_block_ptr = tl.advance(o_f32_block_ptr, (q_block_start.to(tl.int32), 0))
                cur_o_f32_block_ptr = tl.make_block_ptr(
                    base=o_f32_ptr + q_start * stride_ot_f32 + q_head_id * stride_oh_f32,
                    shape=(q_seq_len, HEAD_DIM),
                    strides=(stride_ot_f32, stride_od_f32),
                    offsets=(q_block_start.to(tl.int32), 0),
                    block_shape=(BLOCK_M, BLOCK_D),
                    order=(1, 0),
                )
                tl.store(cur_o_f32_block_ptr, accumulator, boundary_check=(0, 1))


def swa_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q_lens: torch.Tensor,  # [bsz + 1]
    cu_total_seq_lens: torch.Tensor,  # [bsz + 1]
    is_causal: bool = True,
    local_window_size: Optional[int] = None,
    global_window_size: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    gqa_interleave: bool = False,
    output_f32: bool = False,
    dropout_p: float = 0.0,
    dropout_mask: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # mask_size, mask = get_aux_mask()

    if global_window_size is None:
        global_window_size = 0

    tot_q_toks, num_q_heads, head_dim = q.shape
    tot_kv_toks, num_kv_heads, _ = k.shape
    large_row = q.dtype == torch.float32 or head_dim > 128
    fwd_block_m = 64 if (dropout_p or large_row) else 128
    fwd_block_n = 64 if large_row else 128

    causal_mask = get_mask_causal_with_window(
        fwd_block_m if large_row else 128,
        fwd_block_n,
        local_window_size,
        global_window_size
    )
    causal_mask_m_size, causal_mask_n_size = causal_mask.shape

    bsz = cu_q_lens.shape[0] - 1
    o = torch.zeros_like(q, memory_format=torch.contiguous_format)
    softmax_lse = torch.zeros((num_q_heads, tot_q_toks), dtype=torch.float32, device=q.device) + float("-inf")

    if softmax_scale is None:
        softmax_scale = 1.0 / (head_dim**0.5)

    if output_f32:
        o_f32 = torch.zeros_like(q, dtype=torch.float32, memory_format=torch.contiguous_format)
        of32_stride_t, of32_stride_h, of32_stride_d = o_f32.stride(0), o_f32.stride(1), o_f32.stride(2)
    else:
        o_f32 = None
        of32_stride_t, of32_stride_h, of32_stride_d = 0, 0, 0

    BLOCK_D = head_dim

    cube_num = get_num_cores("cube")
    grid = (cube_num,)

    _swa_fwd_kernel[grid](
        o,
        o_f32,
        softmax_lse,
        q,
        k,
        v,
        bsz,
        cu_q_lens,
        cu_total_seq_lens,
        softmax_scale,
        float(softcap),
        dropout_mask,
        dropout_mask.shape[-1] if dropout_mask is not None else 0,
        dropout_p,
        o.stride(0),
        o.stride(1),
        o.stride(2),
        of32_stride_t,
        of32_stride_h,
        of32_stride_d,
        softmax_lse.stride(0),
        softmax_lse.stride(1),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        causal_mask,
        causal_mask_m_size,
        causal_mask_n_size,
        is_causal,
        global_window_size,
        local_window_size,
        num_q_heads,
        num_kv_heads,
        gqa_interleave,
        head_dim,
        BLOCK_D,
        output_f32,
        softcap > 0.0,
        limit_auto_multi_buffer_buffer="no-limit",
        hfusion_enable_multiple_consumer_fusion=True,
        intra_cache_num=3,
        inter_cache_num=2,
        enable_buffer_insert_optimization=True,
        enable_ub_refine_opt = True,
        **{**SWA_FWD_OPTIONS, "BLOCK_M": fwd_block_m, "BLOCK_N": fwd_block_n},
    )
    if output_f32:
        return o, softmax_lse, o_f32
    else:
        return o, softmax_lse


# Both values are the packed token count for the [head, token] delta buffer.
@libentry()
@triton.jit(do_not_specialize=["num_tokens", "d_stride_h", "dlse_stride_h"])
def _swa_bwd_preprocess(
    d_ptr: torch.Tensor,
    o_ptr: torch.Tensor,
    do_ptr: torch.Tensor,
    dlse_ptr: torch.Tensor,
    num_tokens: int,
    d_stride_h: int,
    d_stride_t: int,
    o_stride_t: int,
    o_stride_h: int,
    o_stride_d: int,
    do_stride_t: int,
    do_stride_h: int,
    do_stride_d: int,
    dlse_stride_h: int,
    dlse_stride_t: int,
    HAS_DLSE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(num_tokens, BLOCK_SIZE)
    num_tasks = num_blocks * NUM_HEADS
    tl.static_assert(d_ptr.type.element_ty == tl.float32)
    for task_id in range(pid, num_tasks, n_progs):
        block_id = task_id // NUM_HEADS
        head_id = task_id % NUM_HEADS
        t_offs = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        t_mask = t_offs < num_tokens
        o = tl.load(
            o_ptr + t_offs[:, None] * o_stride_t + head_id * o_stride_h + tl.arange(0, HEAD_DIM)[None, :] * o_stride_d,
            mask=t_mask[:, None],
            other=0.0,
        )
        do = tl.load(
            do_ptr
            + t_offs[:, None] * do_stride_t
            + head_id * do_stride_h
            + tl.arange(0, HEAD_DIM)[None, :] * do_stride_d,
            mask=t_mask[:, None],
            other=0.0,
        )
        delta = tl.sum(o.cast(tl.float32) * do.cast(tl.float32), axis=-1)
        if HAS_DLSE:
            dlse = tl.load(
                dlse_ptr + head_id * dlse_stride_h + t_offs * dlse_stride_t,
                mask=t_mask,
                other=0.0,
            ).to(tl.float32)
            delta = delta - dlse
        tl.store(d_ptr + head_id * d_stride_h + t_offs * d_stride_t, delta, mask=t_mask)


@triton.jit
def _sdpa_single_block_bwd_dkdv(
    dk_ptr,
    dv_ptr,
    d,
    lse,
    Q_block_ptr,
    DO_block_ptr,
    k,
    v,
    mask,
    qk_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    fp8_v: tl.constexpr,
    dropout_keep=None,
    inverse_keep_prob: tl.constexpr = 1.0,
    softcap=0.0,
    HAS_SOFTCAP: tl.constexpr = False,
):
    if mask is False:
        return dk_ptr, dv_ptr
    # -- Compute qk ----

    # Load (transposed) K block
    q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    # q_T = tl.trans(q)
    # qkT = tl.dot(k, q_T)  # [BLOCK_N, BLOCK_M]
    k_T = tl.trans(k)
    qk = tl.dot(q, k_T)
    # tl.extra.cann.extension.compile_hint(qk, "tile_cube_loop")
    qk = qk * qk_scale
    if HAS_SOFTCAP:
        t_cap = _tanh_f32(qk * (1.0 / softcap))
        qk = softcap * t_cap
        cap_deriv = 1.0 - t_cap * t_cap

    # -- Compute p ----
    # Softmax weights p = exp(qk - lse.unsqueeze(1))
    # a.k.a. pT = exp(qkT - lse.unsqueeze(0))
    # scale according to recorded logsumexp
    p = tl.math.exp(qk - lse[:, None])
    if mask is not None and mask is not True:
        p = tl.where(mask, p, 0.0)  # 32B # bool
    p_pv = p if dropout_keep is None else tl.where(dropout_keep, p * inverse_keep_prob, 0.0)
    p_cast = p_pv.to(q.dtype)

    # -- Compute dV ----
    # dv = pT @ do
    do = tl.load(DO_block_ptr, boundary_check=(0, 1), padding_option="zero")
    dv = tl.dot(tl.trans(p_cast), do, dv_ptr)

    # -- Compute dS ----
    # dpT = v @ doT
    # doT = tl.trans(do)
    dp = tl.dot(do, tl.trans(v))
    if dropout_keep is not None:
        dp = tl.where(dropout_keep, dp * inverse_keep_prob, 0.0)

    # dsT = pT * (dpT - dT)
    ds = p * (dp - d[:, None])
    if HAS_SOFTCAP:
        ds = ds * cap_deriv
    ds = ds * qk_scale
    ds_cast = ds.to(q.dtype)

    # -- Compute dK ----
    # dk = dsT @ q
    dk = tl.dot(tl.trans(ds_cast), q, dk_ptr)

    return dk, dv


@triton.jit
def _sdpa_single_block_bwd_dq(
    dq_ptr,
    d,
    lse,
    q,
    do,
    K_block_ptr,
    V_block_ptr,
    mask,
    qk_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    fp8_v: tl.constexpr,
    dropout_mask_ptr=None,
    dropout_q_start=0,
    dropout_k_start=0,
    dropout_q_pos=0,
    dropout_q_block_start=0,
    dropout_head=0,
    dropout_row_words=0,
    dropout_total_q=0,
    DROPOUT_NUM_HEADS: tl.constexpr = 1,
    DROPOUT_CAUSAL: tl.constexpr = False,
    DROPOUT_GLOBAL: tl.constexpr = None,
    DROPOUT_LOCAL: tl.constexpr = None,
    DROPOUT_P: tl.constexpr = 0.0,
    inverse_keep_prob: tl.constexpr = 1.0,
    softcap=0.0,
    HAS_SOFTCAP: tl.constexpr = False,
):
    if mask is False:
        return dq_ptr
    # -- Compute qk ----

    # Load (transposed) K block
    k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    k_T = tl.trans(k)
    qk = tl.dot(q, k_T)  # [BLOCK_M, BLOCK_N]
    # tl.extra.cann.extension.compile_hint(qk, "tile_cube_loop")
    qk = qk * qk_scale
    if HAS_SOFTCAP:
        t_cap = _tanh_f32(qk * (1.0 / softcap))
        qk = softcap * t_cap
        cap_deriv = 1.0 - t_cap * t_cap

    # -- Compute p ----
    # Softmax weights p = exp(qk - lse)
    # scale according to recorded logsumexp
    p = tl.math.exp(qk - lse[:, None])
    if mask is not None and mask is not True:
        p = tl.where(mask, p, 0.0)  # 32B # bool

    # -- Compute dS ----
    # dp = do @ v.T
    v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
    v_T = tl.trans(v)
    dp = tl.dot(do, v_T)
    # Load dropout mask right before use so it does not cross both Cube dots in the KV loop.
    if DROPOUT_P > 0:
        dropout_keep = _load_dropout_mask(
            dropout_mask_ptr,
            dropout_q_start,
            dropout_k_start,
            dropout_q_pos,
            dropout_q_block_start,
            dropout_head,
            dropout_row_words,
            dropout_total_q,
            DROPOUT_NUM_HEADS,
            BLOCK_M,
            BLOCK_N,
            DROPOUT_CAUSAL,
            DROPOUT_GLOBAL,
            DROPOUT_LOCAL,
        )
        dp = tl.where(dropout_keep, dp * inverse_keep_prob, 0.0)

    # ds = p * (dp - d)
    ds = p * (dp - d[:, None])
    if HAS_SOFTCAP:
        ds = ds * cap_deriv
    ds = ds * qk_scale
    if mask is not None and mask is not True:
        # Padded dot products can contain NaNs; zero probabilities alone
        # do not suppress them before the dQ reduction.
        ds = tl.where(mask, ds, 0.0)
    ds_cast = ds.to(q.dtype)

    # -- Compute dK ----
    # dq = ds @ k
    dq = tl.dot(ds_cast, k, dq_ptr)

    return dq


def _swa_dropout_prune(configs, named_args, **kwargs):
    if named_args["HEAD_DIM"] > 128 or named_args["q_ptr"].dtype == torch.float32:
        return [c for c in configs if c.kwargs["BLOCK_M"] == 64 and c.kwargs["BLOCK_N"] == 64]
    configs = [c for c in configs if c.kwargs["BLOCK_M"] == 128]
    if named_args["DROPOUT_P"]:
        return [config for config in configs if config.kwargs["BLOCK_N"] == 64]
    return configs


@libentry()
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": BN, "multibuffer": True})
        for BN in [64, 128]
    ] + [
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "multibuffer": False}),
    ],
    key=["HEAD_DIM", "NUM_KV_HEADS", "IS_CAUSAL", "GLOBAL_WINDOW", "LOCAL_WINDOW", "DROPOUT_P"],
    prune_configs_by={"early_config_prune": _swa_dropout_prune},
)
# The packed batch size and [head, token] leading strides vary with the batch.
@triton.jit(do_not_specialize=["bsz", "stride_delta_h", "stride_lse_h", "dropout_row_words", "softcap"])
def _swa_bwd_dkdv_kernel(
    dk_ptr,
    dv_ptr,
    do_ptr,
    delta_ptr,
    lse_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    bsz,
    cu_q_lens_ptr,
    cu_total_seq_lens_ptr,
    scale,
    softcap,
    dropout_mask_ptr,
    dropout_row_words,
    DROPOUT_P: tl.constexpr,
    stride_dkt,
    stride_dkh,
    stride_dkd,
    stride_dvt,
    stride_dvh,
    stride_dvd,
    stride_dot,
    stride_doh,
    stride_dod,
    stride_delta_h,
    stride_delta_t,
    stride_lse_h,
    stride_lse_t,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    causal_mask_ptr,
    causal_mask_m_size: tl.constexpr,
    causal_mask_n_size: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    GLOBAL_WINDOW: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tl.static_assert(HEAD_DIM <= BLOCK_D, "BLOCK_SIZE_D should not be less than HEAD_DIM")
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)

    cu_kv_chunks = 0
    for b_id in range(bsz):
        kv_start = tl.load(cu_total_seq_lens_ptr + b_id).to(tl.int32)
        kv_end = tl.load(cu_total_seq_lens_ptr + b_id + 1).to(tl.int32)
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)

        q_seq_len = q_end - q_start
        kv_seq_len = kv_end - kv_start
        kv_computed_len = kv_seq_len - q_seq_len

        num_kv_chunks = tl.cdiv(kv_seq_len, BLOCK_N)
        if IS_CAUSAL:
            if LOCAL_WINDOW is None and GLOBAL_WINDOW is not None:
                # Non-global keys have no attending queries. Leave their initialized
                # gradients at zero instead of entering a zero-matmul task.
                num_kv_chunks = min(num_kv_chunks, tl.cdiv(GLOBAL_WINDOW, BLOCK_N))
        balance_ratio = 1
        gw_kv_chunks = num_kv_chunks
        tail_kv_chunk_begin = num_kv_chunks
        if GLOBAL_WINDOW is not None and LOCAL_WINDOW is not None:
            gw_task = tl.cdiv(q_seq_len, BLOCK_M)
            lw_task = tl.cdiv(LOCAL_WINDOW, BLOCK_M) + 1
            balance_ratio_ = gw_task // lw_task
            if balance_ratio_ >= 2:
                gw_kv_chunks = tl.cdiv(GLOBAL_WINDOW, BLOCK_N)
                gw_kv_chunks = min(gw_kv_chunks, num_kv_chunks)
                lw_kv_chunks = tl.cdiv(num_kv_chunks - gw_kv_chunks, balance_ratio_)
                _num_kv_chunks = gw_kv_chunks + lw_kv_chunks
                tail_heads = NUM_KV_HEADS % n_programs
                if _num_kv_chunks * NUM_KV_HEADS > n_programs and tail_heads != 0:
                    # 重新分配尾块
                    wave_size = n_programs // tail_heads
                    lw_kv_chunks_with_gw = (wave_size - gw_kv_chunks % wave_size) % wave_size
                    lw_kv_chunks_with_gw = tl.where(
                        lw_kv_chunks_with_gw < lw_kv_chunks,
                        lw_kv_chunks_with_gw,
                        lw_kv_chunks
                    )
                    lw_kv_chunks_only = (lw_kv_chunks - lw_kv_chunks_with_gw) * balance_ratio_
                    num_kv_chunks = gw_kv_chunks + lw_kv_chunks_with_gw + lw_kv_chunks_only
                    tail_kv_chunk_begin = gw_kv_chunks + lw_kv_chunks_with_gw
                else:
                    num_kv_chunks = _num_kv_chunks
                balance_ratio = balance_ratio_
        last_tail_kv_chunk_begin = tl.cdiv(kv_seq_len, BLOCK_N)
        tail_balance_ratio = 1
        if IS_CAUSAL and balance_ratio == 1:
            last_tasks = num_kv_chunks * NUM_KV_HEADS
            last_tail_tasks = last_tasks % n_programs
            # if causal and tail block tasks use fewer than half the cores,
            # sharing cores between tail block tasks and prior iteration’s trailing tasks improves performance.
            if last_tail_tasks != 0 and last_tasks > n_programs:
                last_tail_kv_chunks = tl.cdiv(last_tail_tasks, NUM_KV_HEADS)
                if LOCAL_WINDOW is not None:
                    causal_kv_chunks = tl.cdiv(LOCAL_WINDOW, BLOCK_N)
                else:
                    causal_kv_chunks = tl.cdiv(kv_seq_len, BLOCK_N)
                if last_tail_kv_chunks <= causal_kv_chunks and last_tail_tasks < (n_programs // 2 - 1):
                    num_kv_chunks -= last_tail_kv_chunks
                    last_tail_kv_chunk_begin = num_kv_chunks - last_tail_kv_chunks
                    tail_balance_ratio = 2

        prev_kv_tasks = cu_kv_chunks * NUM_KV_HEADS
        cu_kv_chunks += num_kv_chunks
        new_kv_tasks = num_kv_chunks * NUM_KV_HEADS
        for kv_task_id in range((prev_kv_tasks + pid) % n_programs, new_kv_tasks, n_programs):
            _kv_block_id = kv_task_id // NUM_KV_HEADS
            kv_head_id = kv_task_id % NUM_KV_HEADS
            is_global_task = _kv_block_id < gw_kv_chunks
            is_tail_task = _kv_block_id >= tail_kv_chunk_begin
            is_last_tail_task = _kv_block_id >= last_tail_kv_chunk_begin
            inner_loops = tl.where(is_global_task, 1, balance_ratio)
            inner_loops = tl.where(is_tail_task, 1, inner_loops)
            inner_loops = tl.where(is_last_tail_task, tail_balance_ratio, inner_loops)

            for inner_id in range(inner_loops):
                kv_block_id = tl.where(is_global_task, _kv_block_id,
                                       gw_kv_chunks + (_kv_block_id - gw_kv_chunks) * inner_loops + inner_id)
                kv_block_id = tl.where(is_tail_task,
                                       gw_kv_chunks
                                       + (tail_kv_chunk_begin - gw_kv_chunks) * balance_ratio
                                       + (_kv_block_id - tail_kv_chunk_begin),
                                       kv_block_id)
                kv_block_id = tl.where(is_last_tail_task,
                                       (
                                        last_tail_kv_chunk_begin
                                        + (_kv_block_id - last_tail_kv_chunk_begin) * inner_loops
                                        + inner_id
                                       ),
                                       kv_block_id)
                kv_block_start = kv_block_id * BLOCK_N
                kv_block_end = min(kv_block_start + BLOCK_N, kv_seq_len)
                kv_block_len = kv_block_end - kv_block_start
                start_block, end_block = _swa_transposed_range_blocks(
                    kv_block_start,
                    kv_block_len,
                    kv_computed_len,
                    q_seq_len,
                    BLOCK_M,
                    IS_CAUSAL,
                    GLOBAL_WINDOW,
                    LOCAL_WINDOW,
                )
                # No contributing Q tiles: preserve the zero-initialized KV
                # gradients instead of storing an empty matmul accumulator.
                if kv_block_len > 0 and start_block < end_block:
                    # cur_k_block_ptr = tl.advance(k_block_ptr, (kv_block_start.to(tl.int32), 0))
                    cur_k_block_ptr = tl.make_block_ptr(
                        base=k_ptr + kv_start * stride_kt + kv_head_id * stride_kh,
                        shape=(kv_seq_len, HEAD_DIM),
                        strides=(stride_kt, stride_kd),
                        offsets=(kv_block_start.to(tl.int32), 0),
                        block_shape=(BLOCK_N, BLOCK_D),
                        order=(1, 0),
                    )
                    cur_k_block = tl.load(cur_k_block_ptr, boundary_check=(0, 1), padding_option="zero")
                    # cur_v_block_ptr = tl.advance(v_block_ptr, (kv_block_start.to(tl.int32), 0))
                    cur_v_block_ptr = tl.make_block_ptr(
                        base=v_ptr + kv_start * stride_vt + kv_head_id * stride_vh,
                        shape=(kv_seq_len, HEAD_DIM),
                        strides=(stride_vt, stride_vd),
                        offsets=(kv_block_start.to(tl.int32), 0),
                        block_shape=(BLOCK_N, BLOCK_D),
                        order=(1, 0),
                    )
                    cur_v_block = tl.load(cur_v_block_ptr, boundary_check=(0, 1), padding_option="zero")

                    dk = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
                    dv = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)

                    # For GQA, iterate over all q_heads
                    for q_head_rpt in range(NUM_Q_HEADS // NUM_KV_HEADS):
                        if GQA_INTERLEAVE:
                            q_head_id = NUM_KV_HEADS * q_head_rpt + kv_head_id
                        else:
                            q_head_id = q_head_rpt + kv_head_id * (NUM_Q_HEADS // NUM_KV_HEADS)

                        lse_i_ptr = lse_ptr + q_head_id * stride_lse_h + q_start * stride_lse_t
                        delta_i_ptr = delta_ptr + q_head_id * stride_delta_h + q_start * stride_delta_t

                        for q_block_id in range(start_block, end_block):
                            q_block_start = q_block_id * BLOCK_M
                            q_mask = (q_block_start + tl.arange(0, BLOCK_M)[:, None]) < q_seq_len
                            kv_mask = (kv_block_start + tl.arange(0, BLOCK_N)[None, :]) < kv_seq_len

                            if IS_CAUSAL:
                                q_pos = q_block_start + kv_computed_len
                                mask = gen_mask_causal_with_window(
                                    causal_mask_ptr,
                                    causal_mask_m_size,
                                    causal_mask_n_size,
                                    BLOCK_M,
                                    BLOCK_N,
                                    q_pos,
                                    kv_block_start,
                                    GLOBAL_WINDOW,
                                    LOCAL_WINDOW,
                                    q_seq_len,
                                    kv_seq_len,
                                )
                            else:
                                mask = q_mask & kv_mask

                            cur_q_block_ptr = tl.make_block_ptr(
                                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                                shape=(q_seq_len, HEAD_DIM),
                                strides=(stride_qt, stride_qd),
                                offsets=(q_block_start.to(tl.int32), 0),
                                block_shape=(BLOCK_M, BLOCK_D),
                                order=(1, 0),
                            )
                            cur_do_block_ptr = tl.make_block_ptr(
                                base=do_ptr + q_start * stride_dot + q_head_id * stride_doh,
                                shape=(q_seq_len, HEAD_DIM),
                                strides=(stride_dot, stride_dod),
                                offsets=(q_block_start.to(tl.int32), 0),
                                block_shape=(BLOCK_M, BLOCK_D),
                                order=(1, 0),
                            )
                            q_offs = q_block_start + tl.arange(0, BLOCK_M)

                            cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len,
                                                other=0.0)
                            tl.static_assert(cur_delta.dtype == tl.float32)
                            cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len,
                                              other=0.0)
                            tl.static_assert(cur_lse.dtype == tl.float32)
                            dropout_keep = None
                            if DROPOUT_P > 0:
                                dropout_keep = _load_dropout_mask(
                                    dropout_mask_ptr,
                                    q_start + q_block_start,
                                    kv_block_start,
                                    q_block_start + kv_computed_len,
                                    q_block_start,
                                    q_head_id,
                                    dropout_row_words,
                                    stride_lse_h,
                                    NUM_Q_HEADS,
                                    BLOCK_M,
                                    BLOCK_N,
                                    IS_CAUSAL,
                                    GLOBAL_WINDOW,
                                    LOCAL_WINDOW,
                                )
                            dk, dv = _sdpa_single_block_bwd_dkdv(
                                dk,
                                dv,
                                cur_delta,
                                cur_lse,
                                cur_q_block_ptr,
                                cur_do_block_ptr,
                                cur_k_block,
                                cur_v_block,
                                mask,
                                scale,
                                HEAD_DIM,
                                BLOCK_M,
                                BLOCK_N,
                                BLOCK_D,
                                v_ptr.dtype.element_ty == tl.float8e5,
                                dropout_keep,
                                1.0 / (1.0 - DROPOUT_P),
                                softcap,
                                HAS_SOFTCAP,
                            )
                    tl.extra.cann.extension.compile_hint(dv, "matmul_at_least_once")
                    tl.extra.cann.extension.compile_hint(dk, "matmul_at_least_once")
                    cur_dv_block_ptr = tl.make_block_ptr(
                        base=dv_ptr + kv_start * stride_dvt + kv_head_id * stride_dvh,
                        shape=(kv_seq_len, HEAD_DIM),
                        strides=(stride_dvt, stride_dvd),
                        offsets=(kv_block_start.to(tl.int32), 0),
                        block_shape=(BLOCK_N, BLOCK_D),
                        order=(1, 0),
                    )
                    tl.store(cur_dv_block_ptr, dv.to(dv_ptr.type.element_ty), boundary_check=(0, 1))

                    cur_dk_block_ptr = tl.make_block_ptr(
                        base=dk_ptr + kv_start * stride_dkt + kv_head_id * stride_dkh,
                        shape=(kv_seq_len, HEAD_DIM),
                        strides=(stride_dkt, stride_dkd),
                        offsets=(kv_block_start.to(tl.int32), 0),
                        block_shape=(BLOCK_N, BLOCK_D),
                        order=(1, 0),
                    )
                    tl.store(cur_dk_block_ptr, dk.to(dk_ptr.type.element_ty), boundary_check=(0, 1))


# Noncausal or dropout dQ needs smaller tiles to fit the UB budget.
@libentry()
@triton.heuristics({
    "BLOCK_M": lambda args: 64
    if (not args["IS_CAUSAL"] or args["DROPOUT_P"] or args["HEAD_DIM"] > 128 or args["q_ptr"].dtype == torch.float32)
    else 128
})
# The packed batch size and [head, token] leading strides vary with the batch.
@triton.jit(do_not_specialize=["bsz", "stride_delta_h", "stride_lse_h", "dropout_row_words", "softcap"])
def _swa_bwd_dq_kernel(
    dq_ptr,
    do_ptr,
    delta_ptr,
    lse_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    bsz,
    cu_q_lens_ptr,
    cu_total_seq_lens_ptr,
    scale,
    softcap,
    dropout_mask_ptr,
    dropout_row_words,
    DROPOUT_P: tl.constexpr,
    stride_dqt,
    stride_dqh,
    stride_dqd,
    stride_dot,
    stride_doh,
    stride_dod,
    stride_delta_h,
    stride_delta_t,
    stride_lse_h,
    stride_lse_t,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    causal_mask_ptr,
    causal_mask_m_size: tl.constexpr,
    causal_mask_n_size: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    GLOBAL_WINDOW: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tl.static_assert(HEAD_DIM <= BLOCK_D, "BLOCK_SIZE_D should not be less than HEAD_DIM")
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)

    cu_q_chunks = 0
    for b_id in range(bsz):
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)
        kv_start = tl.load(cu_total_seq_lens_ptr + b_id).to(tl.int32)
        kv_end = tl.load(cu_total_seq_lens_ptr + b_id + 1).to(tl.int32)
        q_seq_len = q_end - q_start
        kv_seq_len = kv_end - kv_start
        kv_computed_len = kv_seq_len - q_seq_len

        num_q_chunks = tl.cdiv(q_seq_len, BLOCK_M)

        prev_q_tasks = cu_q_chunks * NUM_Q_HEADS
        cu_q_chunks += num_q_chunks
        new_q_tasks = num_q_chunks * NUM_Q_HEADS
        for q_task_id in range((prev_q_tasks + pid) % n_programs, new_q_tasks, n_programs):
            q_block_id = q_task_id // NUM_Q_HEADS
            q_head_id = q_task_id % NUM_Q_HEADS
            if GQA_INTERLEAVE:
                kv_head_id = q_head_id % NUM_KV_HEADS
            else:
                kv_head_id = q_head_id // (NUM_Q_HEADS // NUM_KV_HEADS)

            delta_i_ptr = delta_ptr + q_start * stride_delta_t + q_head_id * stride_delta_h
            lse_i_ptr = lse_ptr + q_head_id * stride_lse_h + q_start * stride_lse_t

            q_block_start = q_block_id * BLOCK_M
            q_block_end = min(q_block_start + BLOCK_M, q_seq_len)
            q_block_len = q_block_end - q_block_start
            q_mask = (q_block_start + tl.arange(0, BLOCK_M)[:, None]) < q_seq_len
            # cur_q_block_ptr = tl.advance(q_block_ptr, (q_block_start.to(tl.int32), 0))
            cur_q_block_ptr = tl.make_block_ptr(
                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_qt, stride_qd),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_q_block = tl.load(cur_q_block_ptr, boundary_check=(0, 1), padding_option="zero")

            # cur_do_block_ptr = tl.advance(do_block_ptr, (q_block_start.to(tl.int32), 0))
            cur_do_block_ptr = tl.make_block_ptr(
                base=do_ptr + q_start * stride_dot + q_head_id * stride_doh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_dot, stride_dod),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_do_block = tl.load(cur_do_block_ptr, boundary_check=(0, 1), padding_option="zero")

            q_offs = q_block_start + tl.arange(0, BLOCK_M)
            cur_delta = tl.load(delta_i_ptr + q_offs, q_offs < q_seq_len, other=0.0)
            cur_lse = tl.load(lse_i_ptr + q_offs, q_offs < q_seq_len, other=0.0)

            num_global_window_blocks, non_global_window_start_block, num_total_blocks = _swa_split_blocks(
                q_block_start + kv_computed_len,
                q_block_len,
                kv_seq_len,
                BLOCK_N,
                IS_CAUSAL,
                GLOBAL_WINDOW,
                LOCAL_WINDOW,
            )
            dq = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

            # 计算需要处理的 block 总数
            num_blocks_to_process = num_global_window_blocks + (num_total_blocks - non_global_window_start_block)

            for idx in range(0, num_blocks_to_process):
                # 映射 idx 到实际的 kv_block_id（无分支，避免 scf.if 在 NPU 后端的 codegen 问题）
                is_non_global = (idx >= num_global_window_blocks).to(tl.int32)
                kv_block_id = idx + is_non_global * (non_global_window_start_block - num_global_window_blocks)

                # for kv_block_id in range(num_global_window_blocks):
                kv_block_start = kv_block_id * BLOCK_N
                kv_mask = (kv_block_start + tl.arange(0, BLOCK_N)[None, :]) < kv_seq_len
                if IS_CAUSAL:
                    q_pos = q_block_start + kv_computed_len
                    mask = gen_mask_causal_with_window(
                        causal_mask_ptr,
                        causal_mask_m_size,
                        causal_mask_n_size,
                        BLOCK_M,
                        BLOCK_N,
                        q_pos,
                        kv_block_start,
                        GLOBAL_WINDOW,
                        LOCAL_WINDOW,
                        q_seq_len,
                        kv_seq_len,
                    )
                else:
                    mask = q_mask & kv_mask
                cur_k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + kv_start * stride_kt + kv_head_id * stride_kh,
                    shape=(kv_seq_len, HEAD_DIM),
                    strides=(stride_kt, stride_kd),
                    offsets=((kv_block_id * BLOCK_N).to(tl.int32), 0),
                    block_shape=(BLOCK_N, BLOCK_D),
                    order=(1, 0),
                )
                # cur_v_block_ptr = tl.advance(v_block_ptr, ((kv_block_id * BLOCK_N).to(tl.int32), 0))
                cur_v_block_ptr = tl.make_block_ptr(
                    base=v_ptr + kv_start * stride_vt + kv_head_id * stride_vh,
                    shape=(kv_seq_len, HEAD_DIM),
                    strides=(stride_vt, stride_vd),
                    offsets=((kv_block_id * BLOCK_N).to(tl.int32), 0),
                    block_shape=(BLOCK_N, BLOCK_D),
                    order=(1, 0),
                )
                dq = _sdpa_single_block_bwd_dq(
                    dq,
                    cur_delta,
                    cur_lse,
                    cur_q_block,
                    cur_do_block,
                    cur_k_block_ptr,
                    cur_v_block_ptr,
                    mask,
                    scale,
                    HEAD_DIM,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_D,
                    v_ptr.dtype.element_ty == tl.float8e5,
                    dropout_mask_ptr,
                    q_start + q_block_start,
                    kv_block_start,
                    q_block_start + kv_computed_len,
                    q_block_start,
                    q_head_id,
                    dropout_row_words,
                    stride_lse_h,
                    NUM_Q_HEADS,
                    IS_CAUSAL,
                    GLOBAL_WINDOW,
                    LOCAL_WINDOW,
                    DROPOUT_P,
                    1.0 / (1.0 - DROPOUT_P),
                    softcap,
                    HAS_SOFTCAP,
                )

            # cur_dq_block_ptr = tl.advance(dq_block_ptr, (q_block_start.to(tl.int32), 0))
            cur_dq_block_ptr = tl.make_block_ptr(
                base=dq_ptr + q_start * stride_dqt + q_head_id * stride_dqh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_dqt, stride_dqd),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            tl.store(cur_dq_block_ptr, dq.to(dq_ptr.type.element_ty), boundary_check=(0, 1))


@torch.library.custom_op("mojo_npu_triton_a5::swa_preprocess", mutates_args=())
def swa_preprocess(
    do: torch.Tensor,
    o: torch.Tensor,
    dlse: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    tot_q_toks, num_q_heads, head_dim = o.shape
    delta = torch.zeros((num_q_heads, tot_q_toks), dtype=torch.float32, device=o.device)
    o = o.contiguous()
    do = do.contiguous()
    has_dlse = dlse is not None
    if has_dlse:
        dlse = dlse.contiguous()
        dlse_stride_h, dlse_stride_t = dlse.stride(0), dlse.stride(1)
    else:
        dlse_stride_h, dlse_stride_t = 0, 0

    num_vecs = get_num_cores("vector")
    _swa_bwd_preprocess[(num_vecs,)](
        delta,
        o,
        do,
        dlse,
        tot_q_toks,
        delta.stride(0),
        delta.stride(1),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        do.stride(0),
        do.stride(1),
        do.stride(2),
        dlse_stride_h,
        dlse_stride_t,
        has_dlse,
        num_q_heads,
        head_dim,
        **SWA_PREPROCESS_OPTIONS,
    )
    return delta


@swa_preprocess.register_fake
def _swa_preprocess_fake(do, o, dlse=None):
    return o.new_empty((o.shape[1], o.shape[0]), dtype=torch.float32)


@torch.library.custom_op("mojo_npu_triton_a5::swa_dkdv", mutates_args=())
def swa_dkdv(
    do: torch.Tensor,
    delta: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_total_seq_lens: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: Optional[float],
    gqa_interleave: bool,
    dropout_p: float = 0.0,
    dropout_mask: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # mask_size, mask = get_aux_mask()

    bsz = cu_q_lens.shape[0] - 1
    tot_q_toks, num_q_heads, head_dim = q.shape
    tot_kv_toks, num_kv_heads, _ = k.shape
    large_row = q.dtype == torch.float32 or head_dim > 128
    mask_tile = 64 if large_row else 128

    causal_mask = get_mask_causal_with_window(
        mask_tile,
        mask_tile,
        local_window_size,
        global_window_size
    )
    causal_mask_m_size, causal_mask_n_size = causal_mask.shape

    o = o.contiguous()
    do = do.contiguous()
    if softmax_scale is None:
        softmax_scale = 1.0 / (head_dim**0.5)

    dk = torch.zeros_like(k, memory_format=torch.contiguous_format)
    dv = torch.zeros_like(v, memory_format=torch.contiguous_format)

    BLOCK_D = head_dim
    cube_num = get_num_cores("cube")

    grid = (cube_num,)
    unit_flag = not is_910()

    _swa_bwd_dkdv_kernel[grid](
        dk,
        dv,
        do,
        delta,
        softmax_lse,
        q,
        k,
        v,
        bsz,
        cu_q_lens,
        cu_total_seq_lens,
        softmax_scale,
        float(softcap),
        dropout_mask,
        dropout_mask.shape[-1] if dropout_mask is not None else 0,
        dropout_p,
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dv.stride(0),
        dv.stride(1),
        dv.stride(2),
        do.stride(0),
        do.stride(1),
        do.stride(2),
        delta.stride(0),
        delta.stride(1),
        softmax_lse.stride(0),
        softmax_lse.stride(1),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        causal_mask,
        causal_mask_m_size,
        causal_mask_n_size,
        is_causal,
        global_window_size,
        local_window_size,
        num_q_heads,
        num_kv_heads,
        gqa_interleave,
        head_dim,
        BLOCK_D,
        softcap > 0.0,
        limit_auto_multi_buffer_buffer="no-limit",
        hfusion_enable_multiple_consumer_fusion=True,
        unit_flag=unit_flag,
        limit_auto_multi_buffer_of_local_buffer="no-l0c",
        **_SWA_DKDV_CACHE_OPTIONS,
    )
    return dk, dv


@swa_dkdv.register_fake
def _swa_dkdv_fake(
    do,
    delta,
    q,
    k,
    v,
    o,
    softmax_lse,
    cu_q_lens,
    cu_total_seq_lens,
    is_causal,
    local_window_size,
    global_window_size,
    softmax_scale,
    gqa_interleave,
    dropout_p=0.0,
    dropout_mask=None,
    softcap=0.0,
):
    return (
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("mojo_npu_triton_a5::swa_dq", mutates_args=())
def swa_dq(
    do: torch.Tensor,
    delta: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_total_seq_lens: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: Optional[float],
    gqa_interleave: bool,
    dropout_p: float = 0.0,
    dropout_mask: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
) -> torch.Tensor:
    # mask_size, mask = get_aux_mask()

    bsz = cu_q_lens.shape[0] - 1
    tot_q_toks, num_q_heads, head_dim = q.shape
    tot_kv_toks, num_kv_heads, _ = k.shape
    large_row = q.dtype == torch.float32 or head_dim > 128
    mask_tile = 64 if large_row else 128
    dq_options = {**SWA_DQ_OPTIONS, "BLOCK_N": 64, "multibuffer": False} if large_row else SWA_DQ_OPTIONS

    causal_mask = get_mask_causal_with_window(mask_tile, mask_tile, local_window_size, global_window_size)
    causal_mask_m_size, causal_mask_n_size = causal_mask.shape

    o = o.contiguous()
    do = do.contiguous()
    if softmax_scale is None:
        softmax_scale = 1.0 / (head_dim**0.5)

    dq = torch.zeros_like(q, memory_format=torch.contiguous_format)

    BLOCK_D = head_dim
    cube_num = get_num_cores("cube")

    grid = (cube_num,)
    unit_flag = not is_910()

    _swa_bwd_dq_kernel[grid](
        dq,
        do,
        delta,
        softmax_lse,
        q,
        k,
        v,
        bsz,
        cu_q_lens,
        cu_total_seq_lens,
        softmax_scale,
        float(softcap),
        dropout_mask,
        dropout_mask.shape[-1] if dropout_mask is not None else 0,
        dropout_p,
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        do.stride(0),
        do.stride(1),
        do.stride(2),
        delta.stride(0),
        delta.stride(1),
        softmax_lse.stride(0),
        softmax_lse.stride(1),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        causal_mask,
        causal_mask_m_size,
        causal_mask_n_size,
        is_causal,
        global_window_size,
        local_window_size,
        num_q_heads,
        num_kv_heads,
        gqa_interleave,
        head_dim,
        BLOCK_D,
        softcap > 0.0,
        limit_auto_multi_buffer_buffer="no-limit",
        hfusion_enable_multiple_consumer_fusion=True,
        unit_flag=unit_flag,
        limit_auto_multi_buffer_of_local_buffer="no-l0c",
        intra_cache_num=3,
        inter_cache_num=2,
        **dq_options,
    )

    return dq


@swa_dq.register_fake
def _swa_dq_fake(
    do,
    delta,
    q,
    k,
    v,
    o,
    softmax_lse,
    cu_q_lens,
    cu_total_seq_lens,
    is_causal,
    local_window_size,
    global_window_size,
    softmax_scale,
    gqa_interleave,
    dropout_p=0.0,
    dropout_mask=None,
    softcap=0.0,
):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def swa_bwd_impl(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_total_seq_lens: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: Optional[float],
    gqa_interleave: bool,
    dropout_p: float = 0.0,
    dropout_mask: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    dlse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    delta = swa_preprocess(do, o, dlse)
    args = (
        do,
        delta,
        q,
        k,
        v,
        o,
        softmax_lse,
        cu_q_lens,
        cu_total_seq_lens,
        is_causal,
        local_window_size,
        global_window_size,
        softmax_scale,
        gqa_interleave,
        dropout_p,
        dropout_mask,
        softcap,
    )
    dk, dv = swa_dkdv(*args)
    dq = swa_dq(*args)
    return dq, dk, dv


@torch.library.custom_op(
    "mojo_npu_triton_a5::swa_fwd",
    mutates_args=(),
    # PyTorch 2.7 cannot infer optional tensors in a tuple return annotation.
    schema="(Tensor q, Tensor k, Tensor v, Tensor cu_q_lens, Tensor cu_k_lens, "
           "bool is_causal, SymInt? local_window_size, SymInt? global_window_size, "
           "float softmax_scale, bool gqa_interleave, bool output_f32=False, "
           "float dropout_p=0.0, Tensor? dropout_mask=None, float softcap=0.0) -> (Tensor, Tensor, Tensor?)",
)
def _swa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: float,
    gqa_interleave: bool,
    output_f32: bool = False,
    dropout_p: float = 0.0,
    dropout_mask: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if is_causal and local_window_size is None and global_window_size is None:
        local_window_size = k.shape[0]
    result = swa_fwd_impl(
        q,
        k,
        v,
        cu_q_lens,
        cu_k_lens,
        is_causal,
        local_window_size,
        global_window_size,
        softmax_scale,
        gqa_interleave,
        output_f32,
        dropout_p,
        dropout_mask,
        softcap,
    )
    # Do not return O twice: custom-op outputs cannot alias each other.
    return result if output_f32 else (result[0], result[1], None)


@_swa_fwd.register_fake
def _swa_fwd_fake(
    q,
    k,
    v,
    cu_q_lens,
    cu_k_lens,
    is_causal,
    local_window_size,
    global_window_size,
    softmax_scale,
    gqa_interleave,
    output_f32=False,
    dropout_p=0.0,
    dropout_mask=None,
    softcap=0.0,
):
    del k, v, cu_q_lens, cu_k_lens, is_causal, softcap
    del local_window_size, global_window_size, softmax_scale, gqa_interleave
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32),
        q.new_empty(q.shape, dtype=torch.float32) if output_f32 else None,
    )


def swa_fwd(
    q,
    k,
    v,
    cu_q_lens,
    cu_k_lens,
    is_causal,
    local_window_size,
    global_window_size,
    softmax_scale,
    gqa_interleave,
    output_f32=False,
    dropout_p=0.0,
    dropout_mask=None,
    softcap=0.0,
    return_lse=False,
):
    del return_lse
    if dropout_p:
        expected = (
            q.shape[0],
            q.shape[1],
            mask_row_bytes(k.shape[0], is_causal, local_window_size, global_window_size) // 4,
        )
        if dropout_mask is None:
            dropout_mask = generate_mask(q, k, dropout_p, is_causal, local_window_size, global_window_size)
        elif (
            dropout_mask.dtype != torch.int32
            or dropout_mask.device != q.device
            or dropout_mask.shape != expected
            or not dropout_mask.is_contiguous()
        ):
            raise ValueError("dropout_mask must be a contiguous same-device int32 bit mask with the provider layout")
    result = _swa_fwd(
        q,
        k,
        v,
        cu_q_lens,
        cu_k_lens,
        is_causal,
        local_window_size,
        global_window_size,
        softmax_scale,
        gqa_interleave,
        output_f32,
        dropout_p,
        dropout_mask,
        softcap,
    )
    return (*result, dropout_mask) if dropout_p else result


def swa_bwd(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    output_f32: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    is_causal: bool,
    local_window_size: Optional[int],
    global_window_size: Optional[int],
    softmax_scale: float,
    gqa_interleave: bool,
    dropout_p: float = 0.0,
    dropout_mask: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    dlse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if is_causal and local_window_size is None and global_window_size is None:
        local_window_size = k.shape[0]
    return swa_bwd_impl(
        grad_output,
        q,
        k,
        v,
        output_f32,
        softmax_lse,
        cu_q_lens,
        cu_k_lens,
        is_causal,
        local_window_size,
        global_window_size,
        softmax_scale,
        gqa_interleave,
        dropout_p,
        dropout_mask,
        softcap,
        dlse,
    )


def flash_attention_infer_fwd(q, k, v, attention_mask, cu_q_lens, cu_k_lens,
                              max_q_len, max_k_len, dropout_p, softmax_scale, causal, deterministic):
    if attention_mask is not None or dropout_p != 0.0:
        raise NotImplementedError("NPU Triton inference requires dropout_p=0 and attention_mask=None")
    return swa_infer_fwd(q, k, v, cu_q_lens, cu_k_lens, causal,
                         max_k_len if causal else None, None, softmax_scale, False)


def flash_attention_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    max_q_len: int,
    max_k_len: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    deterministic: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del max_q_len, deterministic
    if attention_mask is not None:
        raise NotImplementedError("NPU Triton flash_attention does not support attention_mask")
    if dropout_p != 0.0:
        raise NotImplementedError("NPU Triton flash_attention currently supports dropout_p=0 only")
    local_window_size = max_k_len if causal else None
    return swa_fwd(
        q,
        k,
        v,
        cu_q_lens,
        cu_k_lens,
        causal,
        local_window_size,
        None,
        softmax_scale,
        False,
        True,
    )

@torch.library.custom_op("mojo_npu_triton_a5::paged_prefill_swa_infer_fwd", mutates_args=())
def paged_prefill_swa_infer_fwd(query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
    cu_q_lens: torch.Tensor, block_table: torch.Tensor, softmax_scale: Optional[float],
    cu_total_seq_lens: Optional[torch.Tensor], max_q_len: Optional[int], max_total_seq_len: Optional[int],
    is_causal: bool, gqa_layout: str, global_window_size: Optional[int],
    local_window_size: Optional[int]) -> torch.Tensor:
    cu_k = cu_q_lens if cu_total_seq_lens is None else cu_total_seq_lens
    lengths = cu_k[1:] - cu_k[:-1]
    return swa_paged_prefill_impl(query, key_cache, value_cache, cu_q_lens, lengths, block_table,
        is_causal, local_window_size, global_window_size, softmax_scale, gqa_layout == "ABAB")


@paged_prefill_swa_infer_fwd.register_fake
def _paged_swa_prefill_fake(query, key_cache, value_cache, cu_q_lens, block_table, softmax_scale,
    cu_total_seq_lens, max_q_len, max_total_seq_len, is_causal, gqa_layout, global_window_size, local_window_size):
    return torch.empty_like(query, memory_format=torch.contiguous_format)


@torch.library.custom_op("mojo_npu_triton_a5::paged_decode_swa_infer_fwd", mutates_args=())
def paged_decode_swa_infer_fwd(query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
    total_seq_lens: torch.Tensor, block_table: torch.Tensor, softmax_scale: Optional[float],
    max_total_seq_len: Optional[int], is_causal: bool, gqa_layout: str,
    global_window_size: Optional[int], local_window_size: Optional[int]) -> torch.Tensor:
    return swa_paged_decode_impl(query, key_cache, value_cache, total_seq_lens, block_table,
        local_window_size, global_window_size, gqa_layout == "ABAB", softmax_scale)


@paged_decode_swa_infer_fwd.register_fake
def _paged_swa_decode_fake(query, key_cache, value_cache, total_seq_lens, block_table, softmax_scale,
    max_total_seq_len, is_causal, gqa_layout, global_window_size, local_window_size):
    return torch.empty_like(query, memory_format=torch.contiguous_format)



def flash_attention_bwd(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    softmax_lse: torch.Tensor,
    output_f32: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_k_lens: torch.Tensor,
    max_q_len: int,
    max_k_len: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    deterministic: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del max_q_len, deterministic
    if attention_mask is not None:
        raise NotImplementedError("NPU Triton flash_attention does not support attention_mask")
    if dropout_p != 0.0:
        raise NotImplementedError("NPU Triton flash_attention currently supports dropout_p=0 only")
    local_window_size = max_k_len if causal else None
    return swa_bwd(
        grad_output,
        q,
        k,
        v,
        output_f32,
        softmax_lse,
        cu_q_lens,
        cu_k_lens,
        causal,
        local_window_size,
        None,
        softmax_scale,
        False,
    )
