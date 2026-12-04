"""Fused Qwen3.5 MoE router top-k for A5 (950PR): softmax, selection and renorm in one launch.

Row blocks of ``R`` tokens per program on a persistent grid (``grid =
min(ceil(num_tokens / R), cores)``; blocks walked with a grid stride). ``R``
follows the UB budget — four live ``[R, BLOCK_E]`` tiles — capped at 16 and
recomputed from ``BLOCK_E`` (16 at ``num_experts <= 512``, 8 at 1024, 2 at
4096; R=32 measured a bishengir ub overflow at 512 experts).

Per row block: an fp32 max-subtract softmax over the ``next_pow2(num_experts)``
tile (``tl.exp`` is bit-equal to ``aten.exp`` on this backend, so the
probabilities match the eager reference bit-exactly), then a runtime loop of
``top_k`` iterations in lock step across the ``R`` rows — one ``tl.max``
reduction pair per iteration covers all rows at once, and the selected index
comes from ``min`` over the lanes equal to the row max, which implements the
ascending-index side of the tie contract (the eager reference expresses the
same contract with a stable descending sort). ``tl.argmax`` also implements the
rule, but this backend lowers it to scalar element loops and measured 56x
slower than the min-where pair at 8192 tokens.

Nothing is stored inside the loop: the selected values and indices accumulate
into tile-wide registers and each row block is written with two masked stores
after the loop, renormalized by the register-vector sum. The loop is runtime
(not ``static_range``): a per-K unroll recompiles for every K and measured over
four minutes of bishengir compile at K=10.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _moe_router_topk_kernel(logits_ptr, stride_row, weights_ptr, stride_w, indices_ptr, stride_i,
                            num_rows, num_experts, top_k, R: tl.constexpr, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_E)
    lmask = cols < num_experts
    for blk in range(pid, tl.cdiv(num_rows, R), nprog):
        rows = blk * R + tl.arange(0, R)
        rmask = rows < num_rows
        x = tl.load(logits_ptr + rows[:, None] * stride_row + cols[None, :],
                    mask=rmask[:, None] & lmask[None, :], other=float("-inf")).to(tl.float32)
        m = tl.max(x, axis=1)
        e = tl.where(lmask[None, :], tl.exp(x - m[:, None]), 0.0)
        p = e / tl.sum(e, axis=1)[:, None]
        sel_v = tl.zeros([R, BLOCK_E], dtype=tl.float32)
        sel_i = tl.zeros([R, BLOCK_E], dtype=tl.int32)
        for k in range(top_k):
            v = tl.max(p, axis=1)
            i = tl.min(tl.where(p == v[:, None], cols[None, :], BLOCK_E), axis=1)
            sel_v = tl.where(cols[None, :] == k, v[:, None], sel_v)
            sel_i = tl.where(cols[None, :] == k, i[:, None], sel_i)
            p = tl.where(cols[None, :] == i[:, None], float("-inf"), p)
        s = tl.sum(sel_v, axis=1)
        kmask = cols < top_k
        tl.store(weights_ptr + rows[:, None] * stride_w + cols[None, :],
                 (sel_v / s[:, None]).to(weights_ptr.dtype.element_ty),
                 mask=rmask[:, None] & kmask[None, :])
        tl.store(indices_ptr + rows[:, None] * stride_i + cols[None, :],
                 sel_i.to(indices_ptr.dtype.element_ty), mask=rmask[:, None] & kmask[None, :])


def _rows_per_block(block_e):
    """R from the UB budget, on measured bishengir boundaries: 16 rows compile
    at BLOCK_E=512 (178 us at 8192 tokens), 8 rows overflow it at BLOCK_E=1024
    (286 KB required against 249 KB), so E <= 512 keeps 16 and wider tiles fall
    to R = 4096 // BLOCK_E (two-fold margin under the failed point)."""
    if block_e <= 512:
        return 16
    return max(1, 4096 // block_e)


def _moe_router_topk_impl(router_logits: torch.Tensor, top_k: int, indices_type: torch.dtype):
    logits = router_logits.contiguous()
    num_rows, num_experts = logits.shape
    weights = torch.empty(num_rows, top_k, dtype=logits.dtype, device=logits.device)
    indices = torch.empty(num_rows, top_k, dtype=indices_type, device=logits.device)
    if num_rows == 0:
        return weights, indices
    block_e = triton.next_power_of_2(num_experts)
    # int64 indices add an int64 cast tile to the working set: halve R there
    # (R=16 with BLOCK_E=512 measured a bishengir ub overflow in that variant).
    r = _rows_per_block(block_e)
    if indices_type == torch.int64:
        r = min(r, 8)
    properties = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
    grid = min((num_rows + r - 1) // r, int(properties["num_vectorcore"]))
    _moe_router_topk_kernel[(grid,)](
        logits, logits.stride(0), weights, weights.stride(0), indices, indices.stride(0),
        num_rows, num_experts, top_k,
        R=r, BLOCK_E=block_e,
    )
    return weights, indices


@torch.library.custom_op(
    "mojo_npu_triton_a5::moe_router_topk_fwd",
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
