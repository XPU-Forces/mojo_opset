"""Fused MoE router top-k for A2 (910B): fp32 softmax over the ``next_pow2(num_experts)``
tile, ``top_k`` selection and fp32 renormalization in one launch; ``tl.exp`` is bit-equal
to the CPU ``aten.exp`` reference on this backend, so probabilities match the eager
reference. Row blocks of ``R`` tokens walk the batch on a persistent grid; ``R`` comes
from ``_rows_per_block`` (UB budget, one wave). Selection runs ``top_k`` runtime
iterations of a runtime loop (recompiles happen per ``BLOCK_K = next_pow2(top_k)`` and
per ``R`` -- both are constexpr, ``R`` drawn from the 1/2/4/8/16 ladder -- not per ``K``
or row count): each takes the row max and the smallest lane equal to it (tie contract:
descending value, ascending index) into ``[R, BLOCK_K]`` registers, stored once after
the loop.
"""

import torch
import triton
import triton.language as tl
from mojo_opset.kernels._npu_triton_utils import libentry


@libentry()
@triton.jit
def _moe_router_topk_kernel(logits_ptr, stride_row, weights_ptr, stride_w, indices_ptr, stride_i,
                            num_rows, num_experts, top_k, R: tl.constexpr, BLOCK_E: tl.constexpr,
                            BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_E)
    lmask = cols < num_experts
    kcols = tl.arange(0, BLOCK_K)
    for blk in range(pid, tl.cdiv(num_rows, R), nprog):
        rows = blk * R + tl.arange(0, R)
        rmask = rows < num_rows
                # (e.g. 65536 rows x 4096 experts), which wraps int32 addressing.
        x = tl.load(logits_ptr + rows[:, None] * stride_row + cols[None, :],
                    mask=rmask[:, None] & lmask[None, :], other=float("-inf")).to(tl.float32)
        m = tl.max(x, axis=1)
        e = tl.where(lmask[None, :], tl.exp(x - m[:, None]), 0.0)
        p = e / tl.sum(e, axis=1)[:, None]
        sel_v = tl.zeros([R, BLOCK_K], dtype=tl.float32)
        sel_i = tl.zeros([R, BLOCK_K], dtype=tl.int32)
        for k in range(top_k):
            v = tl.max(p, axis=1)
            i = tl.min(tl.where(p == v[:, None], cols[None, :], BLOCK_E), axis=1)
            sel_v = tl.where(kcols[None, :] == k, v[:, None], sel_v)
            sel_i = tl.where(kcols[None, :] == k, i[:, None], sel_i)
            p = tl.where(cols[None, :] == i[:, None], float("-inf"), p)
        s = tl.sum(sel_v, axis=1)
        kmask = kcols < top_k
        tl.store(weights_ptr + rows[:, None] * stride_w + kcols[None, :],
                 (sel_v / s[:, None]).to(weights_ptr.dtype.element_ty),
                 mask=rmask[:, None] & kmask[None, :])
        tl.store(indices_ptr + rows[:, None] * stride_i + kcols[None, :],
                 sel_i.to(indices_ptr.dtype.element_ty), mask=rmask[:, None] & kmask[None, :])


def _rows_per_block(block_e, block_k, indices_type, num_rows, cores):
    # UB budget: 3 * BLOCK_E + 2 * BLOCK_K fp32 values per row, multi-buffered by the compiler; stay <= 110 KiB.
    per_row = 3 * block_e * 4 + 2 * block_k * 4
    r_max = 1
    for r in (16, 8, 4, 2, 1):
        if r * per_row <= 110 * 1024:
            r_max = r
            break
    # int64 indices add an int64 cast tile to the working set: cap R there
    if indices_type == torch.int64:
        r_max = min(r_max, 8)
    r = 1
    while r < r_max and r * cores < num_rows:
        r *= 2
    return r


def _moe_router_topk_impl(router_logits: torch.Tensor, top_k: int, indices_type: torch.dtype):
    num_rows, num_experts = router_logits.shape
    weights = torch.empty(num_rows, top_k, dtype=router_logits.dtype, device=router_logits.device)
    indices = torch.empty(num_rows, top_k, dtype=indices_type, device=router_logits.device)
    if num_rows == 0:
        return weights, indices
    block_e = triton.next_power_of_2(num_experts)
    block_k = triton.next_power_of_2(top_k)
    properties = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
    cores = int(properties["num_vectorcore"])
    r = _rows_per_block(block_e, block_k, indices_type, num_rows, cores)
    grid = min((num_rows + r - 1) // r, cores)
    # The kernel indexes rows by stride_row, so a row-strided view launches directly; a
    # .contiguous() call here silently funnels every strided input through a re-pack copy.
    _moe_router_topk_kernel[(grid,)](
        router_logits, router_logits.stride(0), weights, weights.stride(0), indices, indices.stride(0),
        num_rows, num_experts, top_k,
        R=r, BLOCK_E=block_e, BLOCK_K=block_k,
    )
    return weights, indices


@torch.library.custom_op(
    "mojo_npu_triton_a2::moe_router_topk_fwd",
    mutates_args=(),
)
def moe_router_topk_fwd(
    router_logits: torch.Tensor,
    top_k: int,
    indices_type: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _moe_router_topk_impl(router_logits, top_k, indices_type)


@moe_router_topk_fwd.register_fake
def _moe_router_topk_fake(router_logits, top_k, indices_type):
    num_rows = router_logits.shape[0]
    weights = torch.empty(num_rows, top_k, dtype=router_logits.dtype, device=router_logits.device)
    indices = torch.empty(num_rows, top_k, dtype=indices_type, device=router_logits.device)
    return weights, indices
