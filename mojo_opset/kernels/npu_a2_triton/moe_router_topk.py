"""Fused Qwen3.5 MoE router top-k for A2 (910B): softmax, selection and renorm in one launch.

Row blocks of ``R`` tokens per program on a persistent grid (``grid =
min(ceil(num_tokens / R), cores)``; blocks walked with a grid stride). ``R``
is the one-wave block size at or below the UB budget: the live set is the
three wide ``[R, BLOCK_E]`` fp32 tiles (logits, exp, probability) plus the two
``[R, BLOCK_K]`` selection tiles, and the compiler multi-buffers them, so the
raw set stays at or below 110 KiB (R=16 with both BLOCK_E and BLOCK_K at 512
measured 267840 B resident against the 192 KiB UB and failed to compile).
Within that cap, ``R`` is doubled from 1 while the block count exceeds the
vector cores: batches below one wave are latency bound and keep the smallest
block, while batches above one wave pay the serial selection chain per block
and take the widest block that fits.

Per row block: an fp32 max-subtract softmax over the ``next_pow2(num_experts)``
tile (``tl.exp`` is bit-equal to ``aten.exp`` on this backend, so the
probabilities match the eager reference bit-exactly), then a runtime loop of
``top_k`` iterations in lock step across the ``R`` rows — one ``tl.max``
reduction pair per iteration covers all rows at once, and the selected index
comes from ``min`` over the lanes equal to the row max, which implements the
ascending-index side of the tie contract (the eager reference expresses the
same contract with a stable descending sort). ``tl.argmax`` also implements the
rule, but this backend lowers it to scalar element loops and measured much
slower than the min-where pair.

Nothing is stored inside the loop: the selected values and indices accumulate
into ``[R, BLOCK_K]`` registers and each row block is written with two masked
stores after the loop, renormalized by the register-vector sum. The loop is
runtime (not ``static_range``): a per-K unroll recompiles for every K and
measured over four minutes of bishengir compile at K=10.
"""

import torch
import triton
import triton.language as tl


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
    """One-wave row block, capped by the 192 KiB UB budget.

    The raw live set is ``3 * BLOCK_E + 2 * BLOCK_K`` fp32 columns per row and
    the compiler multi-buffers it; keep it at or below 110 KiB. Within that
    cap, take the smallest block whose block count fits the core count: below
    one wave the kernel is latency bound, so a wider block only adds masked
    lanes, while above one wave each block pays the serial selection chain and
    the widest block wins.
    """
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
    logits = router_logits.contiguous()
    num_rows, num_experts = logits.shape
    weights = torch.empty(num_rows, top_k, dtype=logits.dtype, device=logits.device)
    indices = torch.empty(num_rows, top_k, dtype=indices_type, device=logits.device)
    if num_rows == 0:
        return weights, indices
    block_e = triton.next_power_of_2(num_experts)
    block_k = triton.next_power_of_2(top_k)
    properties = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
    cores = int(properties["num_vectorcore"])
    r = _rows_per_block(block_e, block_k, indices_type, num_rows, cores)
    grid = min((num_rows + r - 1) // r, cores)
    _moe_router_topk_kernel[(grid,)](
        logits, logits.stride(0), weights, weights.stride(0), indices, indices.stride(0),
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
