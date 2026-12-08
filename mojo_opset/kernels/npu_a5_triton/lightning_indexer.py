import os

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from mojo_opset.kernels._npu_triton_utils import libentry

from mojo_opset.kernels._npu_triton_utils import get_num_cores


def _lightning_indexer_fast_path_enabled() -> bool:
    return os.getenv("MOJO_TTX_LIGHTNING_INDEXER_TLE", "1").lower() not in ("0", "false", "off", "no")


def lightning_indexer_impl(
    query: torch.Tensor,
    query_scale: torch.Tensor,
    key: torch.Tensor,
    key_scale: torch.Tensor,
):
    if _lightning_indexer_fast_path_enabled():
        return _lightning_indexer_fast_impl(query, query_scale, key, key_scale)
    return _lightning_indexer_fallback_impl(query, query_scale, key, key_scale)


def _lightning_indexer_fallback_impl(
    query: torch.Tensor,
    query_scale: torch.Tensor,
    key: torch.Tensor,
    key_scale: torch.Tensor,
):
    B, M, H, K = query.shape
    N = key.shape[1]

    output = torch.zeros((B, M, N), dtype=torch.float32, device=query.device)
    num_cores = get_num_cores("cube")

    grid = (num_cores,)
    lightning_indexer_kernel[grid](
        query,
        key,
        query_scale,
        key_scale,
        output,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(3),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        query_scale.stride(0),
        query_scale.stride(1),
        query_scale.stride(2),
        key_scale.stride(0),
        key_scale.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        B,
        M,
        N,
        H,
        K,
    )
    return output


@libentry()
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_N": 64}),
        triton.Config({"BLOCK_SIZE_N": 128}),
        triton.Config({"BLOCK_SIZE_N": 256}),
        triton.Config({"BLOCK_SIZE_N": 512}),
    ],
    key=["N", "H", "K"],
)
@triton.jit
def lightning_indexer_kernel(
    query_ptr,
    key_ptr,
    query_scale_ptr,
    key_scale_ptr,
    output_ptr,
    query_stride_b,
    query_stride_m,
    query_stride_h,
    query_stride_k,
    key_stride_b,
    key_stride_n,
    key_stride_k,
    query_scale_stride_b,
    query_scale_stride_m,
    query_scale_stride_h,
    key_scale_stride_b,
    key_scale_stride_n,
    output_stride_b,
    output_stride_m,
    output_stride_n,
    B: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """
    Caculate lightning index score.

    Args:
        query_ptr (tl.tensor): Pointer to the Q.
        key_ptr (tl.tensor): Pointer to the K.
        output_ptr (tl.tensor): Pointer to the index score.
        query_scale_ptr (tl.tensor): Pointer to scaling factors for Q (float), or weights.
        B (tl.constexpr): Batch size.
        M (tl.constexpr): Q sequence length.
        N (tl.constexpr): K sequence length.
        H (tl.constexpr): Number of Q heads.
        K (tl.constexpr): dim length.
        BLOCK_SIZE_N (tl.constexpr): Block size for the N dimension.

    Returns:
        None
    """

    # Total number of blocks in sequence dimension (M)
    NUM_BLOCKS_N = tl.cdiv(N, BLOCK_SIZE_N)
    # Total tasks = number of sequence blocks × batch size (Z) × number of attention heads (H)
    NUM_BLOCKS = B * M * NUM_BLOCKS_N

    # Current M-dimension block index
    pid = tl.program_id(0)
    NUM_CORE = tl.num_programs(0)

    for block_idx in range(pid, NUM_BLOCKS, NUM_CORE):
        batch_idx = (block_idx // (M * NUM_BLOCKS_N)).to(tl.int64)
        m_idx = ((block_idx // NUM_BLOCKS_N) % M).to(tl.int64)
        n_idx = (block_idx % NUM_BLOCKS_N).to(tl.int64)

        offs_h = tl.arange(0, H)
        offs_k = tl.arange(0, K)
        offs_n = tl.arange(0, BLOCK_SIZE_N)

        key_ptrs = (
            key_ptr
            + batch_idx * key_stride_b
            + n_idx * BLOCK_SIZE_N * key_stride_n
            + offs_n[:, None] * key_stride_n
            + offs_k[None, :] * key_stride_k
        )
        mask = n_idx * BLOCK_SIZE_N + offs_n < N
        k = tl.load(key_ptrs, mask=mask[:, None], other=0.0)

        key_scale_ptrs = (
            key_scale_ptr
            + batch_idx * key_scale_stride_b
            + n_idx * BLOCK_SIZE_N * key_scale_stride_n
            + offs_n * key_scale_stride_n
        )
        k_scale = tl.load(key_scale_ptrs, mask=mask, other=0.0).to(tl.float32)

        query_ptrs = (
            query_ptr
            + batch_idx * query_stride_b
            + m_idx * query_stride_m
            + offs_h[:, None] * query_stride_h
            + offs_k[None, :] * query_stride_k
        )
        q = tl.load(query_ptrs)

        mul_qk = tl.dot(q.to(k.dtype), tl.trans(k))
        relu_qk = tl.maximum(mul_qk, 0.0)

        query_scale_ptrs = (
            query_scale_ptr
            + batch_idx * query_scale_stride_b
            + m_idx * query_scale_stride_m
            + offs_h * query_scale_stride_h
        )
        q_scale = tl.load(query_scale_ptrs).to(tl.float32)

        o = tl.sum(relu_qk * q_scale[:, None], axis=0)  * k_scale

        output_ptrs = (
            output_ptr
            + batch_idx * output_stride_b
            + m_idx * output_stride_m
            + n_idx * BLOCK_SIZE_N
            + offs_n * output_stride_n
        )
        tl.store(output_ptrs, o, mask=mask)


def _lightning_indexer_fast_impl(
    query: torch.Tensor,
    query_scale: torch.Tensor,
    key: torch.Tensor,
    key_scale: torch.Tensor,
):
    B, M, H, K = query.shape
    N = key.shape[1]

    output = torch.zeros((B, M, N), dtype=torch.float32, device=query.device)
    num_cores = get_num_cores("cube")
    max_block_size_n = 512
    wsp = torch.empty((2, num_cores, H, max_block_size_n), dtype=torch.float32, device=query.device)

    lightning_indexer_fast_kernel[(num_cores,)](
        query,
        key,
        query_scale,
        key_scale,
        output,
        wsp,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(3),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        query_scale.stride(0),
        query_scale.stride(1),
        query_scale.stride(2),
        key_scale.stride(0),
        key_scale.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        wsp.stride(0),
        wsp.stride(1),
        wsp.stride(2),
        B,
        M,
        N,
        H,
        K,
    )
    return output


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_N": 64, "disable_auto_inject_block_sync": True, "unit_flag": True}),
        triton.Config({"BLOCK_SIZE_N": 128, "disable_auto_inject_block_sync": True, "unit_flag": True}),
        triton.Config({"BLOCK_SIZE_N": 256, "disable_auto_inject_block_sync": True, "unit_flag": True}),
        triton.Config({"BLOCK_SIZE_N": 512, "disable_auto_inject_block_sync": True, "unit_flag": True}),
    ],
    key=["N", "H", "K"],
)
@libentry()
@triton.jit
def lightning_indexer_fast_kernel(
    query_ptr,
    key_ptr,
    query_scale_ptr,
    key_scale_ptr,
    output_ptr,
    wsp_ptr,
    query_stride_b,
    query_stride_m,
    query_stride_h,
    query_stride_k,
    key_stride_b,
    key_stride_n,
    key_stride_k,
    query_scale_stride_b,
    query_scale_stride_m,
    query_scale_stride_h,
    key_scale_stride_b,
    key_scale_stride_n,
    output_stride_b,
    output_stride_m,
    output_stride_n,
    wsp_stride_db,
    wsp_stride_core,
    wsp_stride_h,
    B: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    num_blocks_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_blocks = B * M * num_blocks_n
    half_n: tl.constexpr = BLOCK_SIZE_N // 2
    pid = tl.program_id(0)
    num_core = tl.num_programs(0)

    with al.scope(core_mode="cube"):
        for pair_base in range(pid, num_blocks, num_core * 2):
            block_idx = pair_base
            block_idx_c = tl.minimum(block_idx, num_blocks - 1)
            in_range = block_idx < num_blocks
            batch_idx = (block_idx_c // (M * num_blocks_n)).to(tl.int32)
            m_idx = ((block_idx_c // num_blocks_n) % M).to(tl.int32)
            n_idx = (block_idx_c % num_blocks_n).to(tl.int32)
            offs_h = tl.arange(0, H)
            offs_k = tl.arange(0, K)
            offs_n = tl.arange(0, BLOCK_SIZE_N)
            n_mask = n_idx * BLOCK_SIZE_N + offs_n < N
            key_ptrs = (
                key_ptr
                + batch_idx * key_stride_b
                + n_idx * BLOCK_SIZE_N * key_stride_n
                + offs_n[:, None] * key_stride_n
                + offs_k[None, :] * key_stride_k
            )
            k = tl.load(key_ptrs, mask=in_range & n_mask[:, None], other=0.0)
            query_ptrs = (
                query_ptr
                + batch_idx * query_stride_b
                + m_idx * query_stride_m
                + offs_h[:, None] * query_stride_h
                + offs_k[None, :] * query_stride_k
            )
            q = tl.load(query_ptrs, mask=in_range, other=0.0)
            qk = tl.dot(q.to(k.dtype), tl.trans(k))
            al.sync_block_wait("vector", "cube", 0, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
            wsp_ptrs = (
                wsp_ptr
                + pid * wsp_stride_core
                + offs_h[:, None] * wsp_stride_h
                + offs_n[None, :]
            )
            tl.store(wsp_ptrs, qk.to(tl.float32), mask=in_range & n_mask[None, :])
            al.sync_block_set("cube", "vector", 0, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)

            block_idx = pair_base + num_core
            block_idx_c = tl.minimum(block_idx, num_blocks - 1)
            in_range = block_idx < num_blocks
            batch_idx = (block_idx_c // (M * num_blocks_n)).to(tl.int32)
            m_idx = ((block_idx_c // num_blocks_n) % M).to(tl.int32)
            n_idx = (block_idx_c % num_blocks_n).to(tl.int32)
            offs_h = tl.arange(0, H)
            offs_k = tl.arange(0, K)
            offs_n = tl.arange(0, BLOCK_SIZE_N)
            n_mask = n_idx * BLOCK_SIZE_N + offs_n < N
            key_ptrs = (
                key_ptr
                + batch_idx * key_stride_b
                + n_idx * BLOCK_SIZE_N * key_stride_n
                + offs_n[:, None] * key_stride_n
                + offs_k[None, :] * key_stride_k
            )
            k = tl.load(key_ptrs, mask=in_range & n_mask[:, None], other=0.0)
            query_ptrs = (
                query_ptr
                + batch_idx * query_stride_b
                + m_idx * query_stride_m
                + offs_h[:, None] * query_stride_h
                + offs_k[None, :] * query_stride_k
            )
            q = tl.load(query_ptrs, mask=in_range, other=0.0)
            qk = tl.dot(q.to(k.dtype), tl.trans(k))
            al.sync_block_wait("vector", "cube", 1, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
            wsp_ptrs = (
                wsp_ptr
                + wsp_stride_db
                + pid * wsp_stride_core
                + offs_h[:, None] * wsp_stride_h
                + offs_n[None, :]
            )
            tl.store(wsp_ptrs, qk.to(tl.float32), mask=in_range & n_mask[None, :])
            al.sync_block_set("cube", "vector", 1, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)

        al.sync_block_wait("vector", "cube", 0, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
        al.sync_block_wait("vector", "cube", 1, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)

    with al.scope(core_mode="vector"):
        vec_id = al.sub_vec_id()
        al.sync_block_set("vector", "cube", 0, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
        al.sync_block_set("vector", "cube", 1, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
        for pair_base in range(pid, num_blocks, num_core * 2):
            block_idx = pair_base
            block_idx_c = tl.minimum(block_idx, num_blocks - 1)
            in_range = block_idx < num_blocks
            batch_idx = (block_idx_c // (M * num_blocks_n)).to(tl.int32)
            m_idx = ((block_idx_c // num_blocks_n) % M).to(tl.int32)
            n_idx = (block_idx_c % num_blocks_n).to(tl.int32)
            offs_h = tl.arange(0, H)
            half_offs = tl.arange(0, half_n)
            n_mask = n_idx * BLOCK_SIZE_N + vec_id * half_n + half_offs < N
            key_scale_ptrs = (
                key_scale_ptr
                + batch_idx * key_scale_stride_b
                + n_idx * BLOCK_SIZE_N * key_scale_stride_n
                + vec_id * half_n
                + half_offs * key_scale_stride_n
            )
            k_scale = tl.load(key_scale_ptrs, mask=in_range & n_mask, other=0.0).to(tl.float32)
            query_scale_ptrs = (
                query_scale_ptr
                + batch_idx * query_scale_stride_b
                + m_idx * query_scale_stride_m
                + offs_h * query_scale_stride_h
            )
            q_scale = tl.load(query_scale_ptrs, mask=in_range, other=0.0).to(tl.float32)
            al.sync_block_wait("cube", "vector", 0, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
            wsp_vec_ptrs = (
                wsp_ptr
                + pid * wsp_stride_core
                + offs_h[:, None] * wsp_stride_h
                + (half_offs + vec_id * half_n)[None, :]
            )
            qk_vec = tl.load(wsp_vec_ptrs, mask=(in_range & n_mask)[None, :], other=0.0)
            relu_qk = tl.maximum(qk_vec, 0.0)
            o = tl.sum(relu_qk * q_scale[:, None], axis=0) * k_scale
            output_ptrs = (
                output_ptr
                + batch_idx * output_stride_b
                + m_idx * output_stride_m
                + n_idx * BLOCK_SIZE_N
                + vec_id * half_n
                + half_offs * output_stride_n
            )
            tl.store(output_ptrs, o, mask=in_range & n_mask)
            al.sync_block_set("vector", "cube", 0, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)

            block_idx = pair_base + num_core
            block_idx_c = tl.minimum(block_idx, num_blocks - 1)
            in_range = block_idx < num_blocks
            batch_idx = (block_idx_c // (M * num_blocks_n)).to(tl.int32)
            m_idx = ((block_idx_c // num_blocks_n) % M).to(tl.int32)
            n_idx = (block_idx_c % num_blocks_n).to(tl.int32)
            offs_h = tl.arange(0, H)
            half_offs = tl.arange(0, half_n)
            n_mask = n_idx * BLOCK_SIZE_N + vec_id * half_n + half_offs < N
            key_scale_ptrs = (
                key_scale_ptr
                + batch_idx * key_scale_stride_b
                + n_idx * BLOCK_SIZE_N * key_scale_stride_n
                + vec_id * half_n
                + half_offs * key_scale_stride_n
            )
            k_scale = tl.load(key_scale_ptrs, mask=in_range & n_mask, other=0.0).to(tl.float32)
            query_scale_ptrs = (
                query_scale_ptr
                + batch_idx * query_scale_stride_b
                + m_idx * query_scale_stride_m
                + offs_h * query_scale_stride_h
            )
            q_scale = tl.load(query_scale_ptrs, mask=in_range, other=0.0).to(tl.float32)
            al.sync_block_wait("cube", "vector", 1, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
            wsp_vec_ptrs = (
                wsp_ptr
                + wsp_stride_db
                + pid * wsp_stride_core
                + offs_h[:, None] * wsp_stride_h
                + (half_offs + vec_id * half_n)[None, :]
            )
            qk_vec = tl.load(wsp_vec_ptrs, mask=(in_range & n_mask)[None, :], other=0.0)
            relu_qk = tl.maximum(qk_vec, 0.0)
            o = tl.sum(relu_qk * q_scale[:, None], axis=0) * k_scale
            output_ptrs = (
                output_ptr
                + batch_idx * output_stride_b
                + m_idx * output_stride_m
                + n_idx * BLOCK_SIZE_N
                + vec_id * half_n
                + half_offs * output_stride_n
            )
            tl.store(output_ptrs, o, mask=in_range & n_mask)
            al.sync_block_set("vector", "cube", 1, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)


@torch.library.custom_op("mojo_npu_triton_a5::lightning_indexer_fwd", mutates_args=())
def lightning_indexer_fwd(query: torch.Tensor, query_scale: torch.Tensor, key: torch.Tensor,
                          key_scale: torch.Tensor) -> torch.Tensor:
    return lightning_indexer_impl(query, query_scale, key, key_scale)


@lightning_indexer_fwd.register_fake
def _lightning_indexer_fake(query, query_scale, key, key_scale):
    return query.new_empty((query.shape[0], query.shape[1], key.shape[1]), dtype=torch.float32)
