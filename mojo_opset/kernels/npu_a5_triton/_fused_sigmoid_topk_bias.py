# SPDX-License-Identifier: Apache-2.0
"""Fused ``sigmoid`` + bias-correction top-k router for the Kimi-K3 MoE gate.

For every token row of ``logits`` ``[T, E]``:

1. compute ``scores = sigmoid(logits)`` in fp32,
2. rank experts by ``scores + correction_bias``,
3. emit the ``top_k`` winning indices, ordered by descending ranking score,
4. gather the *unbiased* ``scores`` at those indices, renormalize them to sum
   to one and apply ``routed_scaling_factor``.

This reproduces ``KimiMoEGate.forward`` for the ``sigmoid`` scoring function
with ``num_expert_group == 1`` (Kimi-K3: E=896, top_k=16, renormalize=True,
routed_scaling_factor=1.0).

Naming: ``T`` is the number of token rows and ``E`` the number of experts.
A program handles ``BLOCK_T`` token rows at a time; ``BLOCK_E`` is ``E`` padded
up to a power of two.  The expert axis is never split: one tile holds a whole
row, and padding lanes are masked out.

Selection uses ``top_k`` iterative max-extractions over the expert axis rather
than a full sort, which is much cheaper for ``top_k << E`` and needs no
power-of-two expert count.  Ties are broken toward the smaller expert index,
which keeps the output deterministic.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores

# Maximum number of elements in one row tile (BLOCK_T * BLOCK_E).  The budgets
# are empirical: a padded expert axis (E != BLOCK_E) keeps an extra masked-load
# temporary and bf16/fp16 lower differently, so both need the smaller budget.
_TILE_BUDGET_ALIGNED = 16384
_TILE_BUDGET_PADDED = 8192

# Rows per program ceiling for prefill-sized token counts.
_MAX_BLOCK_T = 16

# The expert axis is held as one row-wide tile, so the padded axis has a hard
# UB limit.  Measured on Ascend950PR: BLOCK_E=8192 compiles up to 32 token rows
# and overflows from 64 rows (1838080 bits required, 1769472 available), while
# BLOCK_E>=16384 overflows even at one row.  Reject the unsupported envelope
# explicitly instead of surfacing a BiShengIR "ub overflow" from the compiler.
_MAX_BLOCK_E = 8192
_MAX_ROWS_AT_ALIGNED_MAX_BLOCK_E = 32


@triton.jit
def _topk_rows(
    LOGITS, IDX, WEIGHT, token_rows, token_mask, bias, expert_id, expert_mask, slot_id,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_T: tl.constexpr,
    KEEP_SCORES: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    SCALE,
):
    """Select top-k for ``BLOCK_T`` token rows, then renormalize and store.

    ``bias`` is ``-inf`` on padding lanes, so ``rank_score`` is ``-inf`` there
    and a padding expert can never win.  That removes a separate
    ``where(expert_mask, ...)`` pass over the full row.

    ``KEEP_SCORES`` selects between the two variants:

    * ``True``  - keep the unbiased ``scores`` tile alive and gather the top-k
      weights at the end (used when UB allows the score tile to stay live);
    * ``False`` - keep only ``rank_score`` alive and re-read the ``TOP_K``
      selected logits afterwards (the "inline" variant), which frees enough UB
      to double ``BLOCK_T`` on padded expert counts.
    """
    logits = tl.load(
        LOGITS + token_rows[:, None] * E + expert_id[None, :],
        mask=token_mask[:, None] & expert_mask[None, :], other=0.0,
    ).to(tl.float32)

    if KEEP_SCORES:
        scores = 1.0 / (1.0 + tl.exp(-logits))
        rank_score = scores + bias[None, :]
    else:
        rank_score = 1.0 / (1.0 + tl.exp(-logits)) + bias[None, :]

    topk_index = tl.zeros((BLOCK_T, TOP_K), dtype=tl.int32)
    for slot in range(TOP_K):
        best = tl.max(rank_score, axis=1)                      # [BLOCK_T]
        is_best = rank_score == best[:, None]
        # Smallest expert id among (rare) ties keeps the output deterministic.
        chosen = tl.min(tl.where(is_best, expert_id[None, :], BLOCK_E), axis=1)
        topk_index = tl.where(slot_id[None, :] == slot, chosen[:, None], topk_index)
        # Drop the chosen expert so the next round finds the next largest.
        rank_score = tl.where(expert_id[None, :] == chosen[:, None], -1e38, rank_score)

    # NaN lanes make ``is_best`` all-false and leave the sentinel BLOCK_E,
    # which would index past the row in the weight reload.  Clamp once instead
    # of per slot: with finite model logits no entry changes.
    topk_index = tl.where(topk_index < E, topk_index, 0)

    if KEEP_SCORES:
        # One 2D gather for all TOP_K weights.  K separate 1D gathers cost
        # ~1.35x more on this target because of their fixed overhead.
        topk_weight = tl.gather(scores, topk_index, axis=1).to(tl.float32)
    else:
        # Re-read only the K selected logits and recompute sigmoid.  This is
        # exact (same input, same op) and avoids keeping the row-wide score
        # tile live through the selection loop.
        selected_logits = tl.load(
            LOGITS + token_rows[:, None] * E + topk_index,
            mask=token_mask[:, None], other=0.0,
        ).to(tl.float32)
        topk_weight = 1.0 / (1.0 + tl.exp(-selected_logits))

    if RENORMALIZE:
        denom = tl.sum(topk_weight, axis=1) + 1e-20            # [BLOCK_T]
        topk_weight = topk_weight / denom[:, None]
    topk_weight = topk_weight * SCALE

    out_off = token_rows[:, None] * TOP_K + slot_id[None, :]
    tl.store(IDX + out_off, topk_index, mask=token_mask[:, None])
    tl.store(WEIGHT + out_off, topk_weight.to(WEIGHT.dtype.element_ty), mask=token_mask[:, None])


@triton.jit
def _fused_sigmoid_topk_bias_kernel(
    LOGITS, BIAS, IDX, WEIGHT, T,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_T: tl.constexpr,
    TAIL_T: tl.constexpr,
    SPLIT: tl.constexpr,
    KEEP_SCORES: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    SCALE,
):
    """Persistent-grid router kernel.

    The grid is ``min(cdiv(T, BLOCK_T), num_vector_cores)`` programs; each one
    walks a strided set of row blocks so a launch is not dominated by a long
    tail of tiny blocks.

    ``SPLIT`` re-tiles the last partial wave.  With ``num_blocks`` row blocks
    and ``num_programs`` programs, ``blocks_per_program`` full waves cover
    ``blocks_per_program * num_programs`` blocks; if the remaining rows are few
    enough, they are re-tiled with the smaller ``TAIL_T`` so every program
    still has work, instead of one wave where most cores idle.  When
    ``SPLIT=False`` the tail loop is compiled out entirely, which is required
    to keep the code size (and UB) down for the largest ``BLOCK_T``.
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    expert_id = tl.arange(0, BLOCK_E)
    expert_mask = expert_id < E
    slot_id = tl.arange(0, TOP_K)
    bias = tl.load(BIAS + expert_id, mask=expert_mask, other=float("-inf")).to(tl.float32)

    num_blocks = tl.cdiv(T, BLOCK_T)
    blocks_per_program = num_blocks // num_programs
    # SPLIT implies the tail loop covers the remainder, so every program does
    # exactly ``blocks_per_program`` full blocks.  Without SPLIT this is the
    # plain strided schedule over all blocks.
    num_iters = blocks_per_program if SPLIT else tl.cdiv(num_blocks - pid, num_programs)
    for i in range(num_iters):
        block = pid + i * num_programs
        token_rows = block * BLOCK_T + tl.arange(0, BLOCK_T)
        token_mask = token_rows < T
        _topk_rows(
            LOGITS, IDX, WEIGHT, token_rows, token_mask, bias,
            expert_id, expert_mask, slot_id,
            E=E, TOP_K=TOP_K, BLOCK_E=BLOCK_E, BLOCK_T=BLOCK_T,
            KEEP_SCORES=KEEP_SCORES, RENORMALIZE=RENORMALIZE, SCALE=SCALE,
        )

    if SPLIT:
        tail_start = blocks_per_program * num_programs * BLOCK_T
        remaining = tl.maximum(T - tail_start, 0)
        for t in range(pid, tl.cdiv(remaining, TAIL_T), num_programs):
            token_rows = tail_start + t * TAIL_T + tl.arange(0, TAIL_T)
            token_mask = token_rows < T
            _topk_rows(
                LOGITS, IDX, WEIGHT, token_rows, token_mask, bias,
                expert_id, expert_mask, slot_id,
                E=E, TOP_K=TOP_K, BLOCK_E=BLOCK_E, BLOCK_T=TAIL_T,
                KEEP_SCORES=KEEP_SCORES, RENORMALIZE=RENORMALIZE, SCALE=SCALE,
            )


def _select_block_t(num_tokens: int, is_fp32: bool = True) -> int:
    """Rows per program for the small/prefill token ranges.

    Chosen from a cold best-of-5 sweep over ``BLOCK_T`` in {1, 2, 4, 8} on
    Ascend950PR (fp32, E=896, top_k=16):

    * ``T <= 32``   : 1 row  (launch-floor bound, ~12 us)
    * ``T <= 64``   : 2 rows (14.5 us vs 22.4 us at 1)
    * ``T <= 192``  : 4 rows (128 rows: 23.9 us vs 27.3 us at 2)
    * ``T < 4096``  : 8 rows (256 rows: 29.0 us vs 50.4 us at 16; 1024 rows:
      84.1 us vs 100.0 us at 16; 2048 rows: 138.9 us vs 149.3 us at 16).
      Larger tiles leave too few programs for the 56 vector cores below this.
    * ``T >= 4096`` : 16 rows for fp32, 8 for bf16/fp16 (16 overflows UB).

    A ``@triton.autotune`` over ``BLOCK_T`` was avoided: the shared NPU makes
    do_bench picks flip between runs, so the tile is derived deterministically
    from the token count instead.
    """
    if num_tokens <= 32:
        return 1
    if num_tokens <= 64:
        return 2
    if num_tokens <= 192:
        return 4
    if num_tokens < 4096:
        return 8
    return 16 if is_fp32 else 8


def _choose_tiling(num_tokens: int, num_experts: int, is_fp32: bool):
    """Return ``(block_e, block_t, use_inline)`` for this problem size.

    ``use_inline`` selects the ``KEEP_SCORES=False`` kernel variant.  It is
    faster for ``BLOCK_E`` in [1024, 4096] whenever there is padding, and also
    for the aligned ``BLOCK_E`` of 1024/2048: dropping the score tile lets
    ``BLOCK_T`` grow.  At aligned ``BLOCK_E=4096`` the score-keeping variant
    fits a decent tile and is faster; ``BLOCK_E=8192`` is score-keeping only.
    """
    block_e = triton.next_power_of_2(num_experts)
    if block_e > _MAX_BLOCK_E:
        raise ValueError(
            "A5 fused_sigmoid_topk_bias keeps one expert row per tile and "
            f"supports at most {_MAX_BLOCK_E} padded experts; got "
            f"num_experts={num_experts} (BLOCK_E={block_e})"
        )
    if num_experts == _MAX_BLOCK_E and num_tokens > _MAX_ROWS_AT_ALIGNED_MAX_BLOCK_E:
        raise ValueError(
            "A5 fused_sigmoid_topk_bias supports the aligned "
            f"{_MAX_BLOCK_E}-expert case only up to "
            f"{_MAX_ROWS_AT_ALIGNED_MAX_BLOCK_E} token rows; got "
            f"num_tokens={num_tokens}"
        )

    is_padded = block_e != num_experts
    use_inline = 1024 <= block_e <= 4096 and (is_padded or block_e <= 2048)

    if use_inline:
        # The inline variant keeps only ``rank_score`` live, so the aligned
        # window fits every BLOCK_E <= 4096 even with the masked-load temporary
        # of a padded expert axis (measured for bf16/fp16 up to E=3000).  That
        # lets bf16/fp16 Kimi use BLOCK_T=16 instead of 8 (~6.5% faster).
        tile_budget = _TILE_BUDGET_ALIGNED
        preferred = _MAX_BLOCK_T if num_tokens >= 4096 else _select_block_t(num_tokens, is_fp32)
    else:
        tile_budget = (
            _TILE_BUDGET_ALIGNED if (is_fp32 and not is_padded) else _TILE_BUDGET_PADDED
        )
        preferred = min(_select_block_t(num_tokens, is_fp32), 8)

    block_t = min(preferred, max(1, tile_budget // block_e))
    return block_e, block_t, use_inline


def _tail_tiling(num_tokens: int, num_blocks: int, num_programs: int,
                 block_t: int, use_inline: bool) -> int:
    """Rows per tile for the last partial wave, or ``block_t`` for no split.

    The equal full waves cover ``blocks_per_program`` blocks per program.  If
    the remainder is at most ~6 rows per program, 2-row units still spread over
    all cores and recover the idle tail wave; otherwise the extra per-iteration
    overhead is not worth it and the plain schedule is kept.
    """
    if not use_inline:
        return block_t
    blocks_per_program = num_blocks // num_programs
    remaining_rows = num_tokens - blocks_per_program * num_programs * block_t
    return 2 if 0 < remaining_rows <= 6 * num_programs else block_t


def fused_sigmoid_topk_bias_impl(
    logits: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    out_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(
            f"Triton router supports float32/bfloat16/float16 logits, got {logits.dtype}"
        )
    shape = logits.shape
    num_experts = shape[-1]
    flat_logits = logits.reshape(-1, num_experts)
    if not flat_logits.is_contiguous():
        flat_logits = flat_logits.contiguous()
    bias = correction_bias.reshape(-1)
    if not bias.is_contiguous():
        bias = bias.contiguous()
    num_tokens = flat_logits.shape[0]

    index = torch.empty((num_tokens, top_k), device=logits.device, dtype=torch.int32)
    # Input/output precision parity: accumulate in fp32, then cast the weights
    # to the caller's output dtype (the logits dtype when it is the same).
    weight_dtype = logits.dtype if out_dtype is None else out_dtype
    weight = torch.empty((num_tokens, top_k), device=logits.device, dtype=weight_dtype)
    out_shape = (*shape[:-1], top_k)
    if num_tokens == 0:
        return index.to(torch.int64).reshape(out_shape), weight.reshape(out_shape)

    block_e, block_t, use_inline = _choose_tiling(
        num_tokens, num_experts, flat_logits.dtype == torch.float32
    )
    num_blocks = triton.cdiv(num_tokens, block_t)
    num_programs = min(num_blocks, get_num_cores())
    tail_t = _tail_tiling(num_tokens, num_blocks, num_programs, block_t, use_inline)

    _fused_sigmoid_topk_bias_kernel[(num_programs,)](
        flat_logits, bias, index, weight, num_tokens,
        E=num_experts, TOP_K=top_k, BLOCK_E=block_e, BLOCK_T=block_t,
        TAIL_T=tail_t, SPLIT=tail_t != block_t, KEEP_SCORES=not use_inline,
        RENORMALIZE=renormalize and top_k > 1, SCALE=routed_scaling_factor,
        num_stages=1,
    )
    out_shape = (*shape[:-1], top_k)
    return index.to(torch.int64).reshape(out_shape), weight.reshape(out_shape)
