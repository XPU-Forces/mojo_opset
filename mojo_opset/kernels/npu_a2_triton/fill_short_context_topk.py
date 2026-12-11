"""Ascend A2 (910B) Triton short-context top-k fill.
Each row r: out[r, i] = i for i < (positions[r] + 1) // compress_ratio, else -1.
"""

import torch
import triton
import triton.language as tl

# 4096-column chunks keep the row's two int32 tiles within the 910B unified buffer.
_CHUNK = 4096


@triton.jit
def _fill_short_context_topk_indices(
    output,
    positions,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Row offsets are int64: a 32-bit row index times TOP_K wraps past 2**31.
    row = tl.program_id(0).to(tl.int64)
    num_compressed = (tl.load(positions + row) + 1) // COMPRESS_RATIO
    for start in tl.static_range(0, TOP_K, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        tl.store(
            output + row * TOP_K + offsets,
            tl.where(offsets < num_compressed, offsets, -1),
            mask=offsets < TOP_K,
        )


_LAUNCHED = set()


def _fill_short_context_topk_impl(topk_indices_buffer, positions, top_k, compress_ratio):
    num_tokens = positions.numel()
    if num_tokens == 0:
        return
    block = min(triton.next_power_of_2(top_k), _CHUNK)
    # Triton compiles a separate kernel per dtype, device and pointer alignment; each has its own first launch.
    key = (top_k, compress_ratio, block, positions.dtype, positions.device,
           positions.data_ptr() % 16, topk_indices_buffer.data_ptr() % 16)
    if key not in _LAUNCHED:
        _LAUNCHED.add(key)
        if num_tokens > 1:
            # On 910B a first launch of 80+ rows leaves the kernel slow for the rest of the
            # process; the one-row launch writes row 0 exactly as the full launch does.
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
