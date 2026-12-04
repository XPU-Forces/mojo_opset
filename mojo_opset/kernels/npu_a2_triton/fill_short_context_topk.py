"""Ascend A2 (910B) Triton short-context top-k fill.

Semantics (vllm DeepSeek V4 CPU indexer ``_fill_short_context_topk``)::

    num_compressed = (positions[r] + 1) // compress_ratio
    out[r, i] = i   if i < num_compressed
    out[r, i] = -1  otherwise

Pure integer arithmetic, so the result is bit-exact against the torch reference.

A2 keeps the one-program-per-row structure: the row-merge (RPP) tile exceeds the
per-core UB budget at ``[8, 2048]`` ("ub overflow") and the feasible tiles were
not competitive, so RPP is not compiled for this arch.

The one-row kernel materialises two int32 tiles of ``BLOCK`` elements and walks
the row in chunks of ``BLOCK`` columns, so every ``top_k`` the entry accepts fits
the 192 KB unified buffer of 910B (950PR has 256 KB). A row of at most
``_CHUNK`` columns is a single chunk.

On 910B the kernel is launched as one block per vector core, each walking the
rows with a stride of 40: per row a core loads one scalar from GM and uses it,
through 64-bit arithmetic, as the mask of the row's vector copy. A kernel whose
first launch makes every core run that row loop at least twice (80 rows or
more) stays slow for the rest of the process: the scalar unit then stalls about
30 us per row (hardware counters: scalar pipe 98% busy, vector 2%), 6.27 ms for
8192 rows instead of 30 us, 244 us for 256 rows instead of 4.5 us. Launches of
at most 72 rows are unaffected and the output stays correct. So the first full
launch of each specialization is preceded by a one-row launch of the same
kernel, which writes row 0 exactly as the full launch does.
"""

import torch
import triton
import triton.language as tl

# Two int32 tiles of 4096 elements take 32 KB of unified buffer.
_CHUNK = 4096


@triton.jit
def _fill_short_context_topk_indices(
    output,
    positions,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Row offsets are int64: a 32-bit row index times TOP_K wraps past 2**31 on
    # batches of several hundred thousand rows.
    row = tl.program_id(0).to(tl.int64)
    num_compressed = (tl.load(positions + row) + 1) // COMPRESS_RATIO
    for start in tl.static_range(0, TOP_K, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        tl.store(
            output + row * TOP_K + offsets,
            tl.where(offsets < num_compressed, offsets, -1),
            mask=offsets < TOP_K,
        )


# Kernel specializations that have already been launched in this process.
_LAUNCHED = set()


def _fill_short_context_topk_impl(topk_indices_buffer, positions, top_k, compress_ratio):
    num_tokens = positions.numel()
    if num_tokens == 0:
        return
    block = min(triton.next_power_of_2(top_k), _CHUNK)
    # Triton compiles a separate kernel per positions dtype, device and pointer
    # alignment, and each of them has its own first launch.
    key = (top_k, compress_ratio, block, positions.dtype, positions.device,
           positions.data_ptr() % 16, topk_indices_buffer.data_ptr() % 16)
    if key not in _LAUNCHED:
        _LAUNCHED.add(key)
        if num_tokens > 1:
            # A first launch of 80 rows or more (every vector core runs the row
            # loop twice) leaves the kernel slow for the rest of the process. A
            # one-row launch first avoids it; it writes row 0 exactly as the
            # full launch does.
            _fill_short_context_topk_indices[(1,)](
                topk_indices_buffer,
                positions,
                TOP_K=top_k,
                COMPRESS_RATIO=compress_ratio,
                BLOCK=block,
            )
    _fill_short_context_topk_indices[(num_tokens,)](
        topk_indices_buffer,
        positions,
        TOP_K=top_k,
        COMPRESS_RATIO=compress_ratio,
        BLOCK=block,
    )


@torch.library.custom_op(
    "mojo_npu_triton_a2::fill_short_context_topk_fwd",
    mutates_args=("topk_indices_buffer",),
)
def fill_short_context_topk_fwd(
    topk_indices_buffer: torch.Tensor,
    positions: torch.Tensor,
    top_k: int,
    compress_ratio: int,
) -> None:
    _fill_short_context_topk_impl(topk_indices_buffer, positions.contiguous(), top_k, compress_ratio)


@fill_short_context_topk_fwd.register_fake
def _fill_short_context_topk_fake(topk_indices_buffer, positions, top_k, compress_ratio) -> None:
    return None
