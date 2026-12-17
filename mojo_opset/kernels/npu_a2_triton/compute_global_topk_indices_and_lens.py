"""A2 Triton block-table lookup with fused valid-entry counting; forward only."""

import torch
import triton
import triton.backends.ascend.runtime  # noqa: F401  replaces triton.autotune with the Ascend tuner
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import libentry


def _launch_configs() -> list[triton.Config]:
    """``(ROWS, tile)`` pairs this list actually contains.

    ``ROWS = 1`` mis-indexes the block-table row. ``ROWS * tile`` stays at or
    below 4096 elements: 8192 elements across the 7 tile buffers are 224 KB,
    past the 192 KB UB, so ``(16, 512)``, ``(8, 1024)`` and ``(16, 1024)``
    are left out. Configs set no ``num_stages``, and the autotune call passes
    no ``hints``, so each pair is compiled once at the default stage count.
    """
    return [
        triton.Config({"ROWS": 2, "TRITON_BLOCK_SIZE": 128}),
        triton.Config({"ROWS": 4, "TRITON_BLOCK_SIZE": 128}),
        triton.Config({"ROWS": 8, "TRITON_BLOCK_SIZE": 128}),
        triton.Config({"ROWS": 16, "TRITON_BLOCK_SIZE": 128}),
        triton.Config({"ROWS": 2, "TRITON_BLOCK_SIZE": 256}),
        triton.Config({"ROWS": 4, "TRITON_BLOCK_SIZE": 256}),
        triton.Config({"ROWS": 8, "TRITON_BLOCK_SIZE": 256}),
        triton.Config({"ROWS": 16, "TRITON_BLOCK_SIZE": 256}),
        triton.Config({"ROWS": 2, "TRITON_BLOCK_SIZE": 512}),
        triton.Config({"ROWS": 4, "TRITON_BLOCK_SIZE": 512}),
        triton.Config({"ROWS": 8, "TRITON_BLOCK_SIZE": 512}),
        triton.Config({"ROWS": 2, "TRITON_BLOCK_SIZE": 1024}),
        triton.Config({"ROWS": 4, "TRITON_BLOCK_SIZE": 1024}),
    ]


@triton.autotune(
    configs=_launch_configs(),
    key=["topk", "num_tokens", "TABLE_SPAN", "TABLE_COLS"],
)
@libentry()
@triton.jit
def _compute_global_topk_indices_and_lens_kernel(
    global_topk_indices_ptr,
    global_topk_indices_stride: tl.constexpr,
    topk_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride: tl.constexpr,
    topk: tl.constexpr,
    token_to_req_indices_ptr,
    block_table_ptr,
    block_table_stride: tl.constexpr,
    block_table_cols,
    block_size: tl.constexpr,
    is_valid_token_ptr,
    num_tokens,
    ROWS: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    TABLE_SPAN: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
    table_elems: tl.constexpr,
):
    token_idx = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = token_idx < num_tokens
    tile_offsets = tl.arange(0, TRITON_BLOCK_SIZE)
    offset = tile_offsets
    mask = offset < topk
    next_local_idx = tl.load(
        topk_indices_ptr + token_idx[:, None] * topk_indices_stride + offset[None, :],
        mask=mask[None, :] & row_mask[:, None],
        other=-1,
    )
    req_idx = tl.load(token_to_req_indices_ptr + token_idx, mask=row_mask, other=0)
    is_valid_token = tl.load(is_valid_token_ptr + token_idx, mask=row_mask, other=0)

    # Broadcast when the table fits: span cap 4096, plus 7 tile buffers,
    # inside 192 KB UB minus 16 KB. Constexpr, so one branch is compiled.
    if (
        TABLE_SPAN <= 4096
        and TABLE_SPAN * ROWS * 4 + 7 * ROWS * TRITON_BLOCK_SIZE * 4
        <= 196608 - 16384
    ):
        span = tl.arange(0, TABLE_SPAN)
        table_row = tl.load(
            block_table_ptr + span,
            mask=span < table_elems,
            other=0,
        )
        table = tl.broadcast_to(
            table_row[None, :],
            (ROWS, TABLE_SPAN),
        )
        row_base = req_idx * block_table_stride
    else:
        cols = tl.arange(0, TABLE_COLS)
        table = tl.load(
            block_table_ptr + req_idx[:, None] * block_table_stride + cols[None, :],
            mask=cols[None, :] < block_table_cols,
            other=0,
        )
        row_base = tl.zeros((ROWS,), dtype=tl.int32)

    count_acc = tl.zeros((ROWS, TRITON_BLOCK_SIZE), dtype=tl.int32)
    for i in range(0, topk, TRITON_BLOCK_SIZE):
        local_idx = next_local_idx
        offset = i + tile_offsets
        mask = offset < topk
        next_base = i + TRITON_BLOCK_SIZE
        if next_base < topk:
            next_offset = next_base + tile_offsets
            next_mask = next_offset < topk
            next_local_idx = tl.load(
                topk_indices_ptr
                + token_idx[:, None] * topk_indices_stride
                + next_offset[None, :],
                mask=next_mask[None, :] & row_mask[:, None],
                other=-1,
            )
        is_valid = local_idx >= 0
        count_acc += is_valid.to(tl.int32)
        block_indices = local_idx // block_size
        block_indices = tl.where(is_valid, block_indices, 0)
        block_numbers = tl.gather(table, row_base[:, None] + block_indices, 1)
        slot_ids = tl.where(
            is_valid,
            local_idx + (block_numbers - block_indices) * block_size,
            -1,
        )

        tl.store(
            global_topk_indices_ptr
            + token_idx[:, None] * global_topk_indices_stride
            + offset[None, :],
            slot_ids,
            mask=mask[None, :] & row_mask[:, None],
        )
    count = tl.sum(count_acc, axis=1)
    tl.store(
        topk_lens_ptr + token_idx, tl.where(is_valid_token, count, 0), mask=row_mask
    )


@torch.library.custom_op("mojo_npu_triton_a2::compute_global_topk_indices_and_lens", mutates_args=())
def compute_global_topk_indices_and_lens_fwd(
    topk_indices: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map local topk indices to global KV cache slots and count valid entries.

    Fuses three operations into a single kernel:
    1. Block-table lookup (local index → global slot id)
    2. Valid-entry counting (topk_lens per token)
    3. Masking padding tokens to length 0
    """
    num_tokens = topk_indices.shape[0]
    topk = topk_indices.shape[-1]
    global_topk_indices = torch.empty_like(topk_indices)
    topk_lens = torch.empty(num_tokens, dtype=torch.int32, device=topk_indices.device)

    table_elems = (block_table.shape[0] - 1) * block_table.stride(0) + block_table.shape[1]
    # Compare the rounded-up span, not the element count: 4097 elements round
    # to a span of 8192 and double the UB the flat path needs.
    table_span = triton.next_power_of_2(table_elems)
    _compute_global_topk_indices_and_lens_kernel[lambda meta: (triton.cdiv(num_tokens, meta["ROWS"]),)](
        global_topk_indices,
        global_topk_indices.stride(0),
        topk_lens,
        topk_indices,
        topk_indices.stride(0),
        topk,
        token_to_req_indices,
        block_table,
        block_table.stride(0),
        block_table.shape[1],
        block_size,
        is_valid_token,
        num_tokens,
        TABLE_COLS=triton.next_power_of_2(block_table.shape[1]),
        TABLE_SPAN=table_span,
        table_elems=table_elems,
    )
    return global_topk_indices, topk_lens


@compute_global_topk_indices_and_lens_fwd.register_fake
def _compute_global_topk_indices_and_lens_fake(
    topk_indices: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(topk_indices),
        topk_indices.new_empty((topk_indices.shape[0],), dtype=torch.int32),
    )
