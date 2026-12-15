"""Ascend A5 (950) Triton folded index-cache copy.

The kernel body is migrated byte-for-byte from
``workdir/week5/_write_mxfp4_indexer_cache_kernel/src/fold_indexer_cache.py``
(r10 adopted state, SHA256 9e37cadd613e432cd3b9edd369480067a5bf8c503567b9b7d68b5a99df7e2d80).
Only host-side placement differs: validation stays in the public function and the
launch lives behind a ``torch.library`` custom op.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

FOLDED_GROUP_ROWS = 8
INDEX_KEY_BYTES = 64
INDEX_SCALE_BYTES = 4
FOLDED_ROW_BYTES = FOLDED_GROUP_ROWS * (INDEX_KEY_BYTES + INDEX_SCALE_BYTES)
_FOLD_TILE_ROWS = 32
_FOLD_TILE_MIN_TOKENS = 4096
_INT32_MAX_OFFSET = 2**31 - 1


@triton.jit
def _fold_indexer_rows(
    slots_ptr,
    key_ptr,
    scale_ptr,
    folded_ptr,
    key_page_stride,
    key_row_stride,
    scale_page_stride,
    scale_row_stride,
    folded_page_stride,
    folded_row_stride,
    total_tokens,
    FOLDED_GROUP_ROWS: tl.constexpr,
    INDEX_KEY_BYTES: tl.constexpr,
    INDEX_SCALE_BYTES: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    I64_ADDR: tl.constexpr,
):
    if ROWS_PER_PROGRAM == 1:
        # Small batches: one token per program, same instructions as the baseline.
        token = tl.program_id(0)
        page_raw = tl.load(slots_ptr + token * 2)
        row_raw = tl.load(slots_ptr + token * 2 + 1)
        valid = (page_raw >= 0) & (row_raw >= 0)
        if I64_ADDR:
            page = page_raw.to(tl.int64)
            row = row_raw.to(tl.int64)
        else:
            # Clamp the masked rows so the int32 products stay in range.
            page = tl.maximum(page_raw, 0)
            row = tl.maximum(row_raw, 0)
        group = row // FOLDED_GROUP_ROWS
        within = row % FOLDED_GROUP_ROWS
        key_offset = tl.arange(0, INDEX_KEY_BYTES)
        scale_offset = tl.arange(0, INDEX_SCALE_BYTES)
        key = tl.load(
            key_ptr + page * key_page_stride + row * key_row_stride + key_offset,
            mask=valid,
            other=0,
        )
        scale = tl.load(
            scale_ptr + page * scale_page_stride + row * scale_row_stride + scale_offset,
            mask=valid,
            other=0,
        )
        destination = folded_ptr + page * folded_page_stride + group * folded_row_stride
        tl.store(destination + within * INDEX_KEY_BYTES + key_offset, key, mask=valid)
        tl.store(
            destination + FOLDED_GROUP_ROWS * INDEX_KEY_BYTES + within * INDEX_SCALE_BYTES + scale_offset,
            scale,
            mask=valid,
        )
    else:
        # Large batches: ROWS_PER_PROGRAM tokens per program so each copy is one
        # contiguous burst instead of a 64 B / 4 B transfer per token.
        token = tl.program_id(0) * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
        token_mask = token < total_tokens
        # One contiguous (T, 2) int32 fetch replaces the two stride-2 copies;
        # split on the trailing pair axis keeps page/row in one load.
        pair = tl.load(
            slots_ptr + token[:, None] * 2 + tl.arange(0, 2)[None, :],
            mask=tl.broadcast_to(token_mask[:, None], (ROWS_PER_PROGRAM, 2)),
            other=-1,
        )
        page_raw, row_raw = tl.split(pair)
        valid = (page_raw >= 0) & (row_raw >= 0) & token_mask
        if I64_ADDR:
            page = page_raw.to(tl.int64)[:, None]
            row = row_raw.to(tl.int64)[:, None]
        else:
            # Clamp the masked rows so the int32 products stay in range.
            page = tl.maximum(page_raw, 0)[:, None]
            row = tl.maximum(row_raw, 0)[:, None]
        valid = valid[:, None]
        group = row // FOLDED_GROUP_ROWS
        within = row % FOLDED_GROUP_ROWS
        key_offset = tl.arange(0, INDEX_KEY_BYTES)
        scale_offset = tl.arange(0, INDEX_SCALE_BYTES)
        key = tl.load(
            key_ptr + page * key_page_stride + row * key_row_stride + key_offset[None, :],
            mask=tl.broadcast_to(valid, (ROWS_PER_PROGRAM, INDEX_KEY_BYTES)),
            other=0,
        )
        scale = tl.load(
            scale_ptr + page * scale_page_stride + row * scale_row_stride + scale_offset[None, :],
            mask=tl.broadcast_to(valid, (ROWS_PER_PROGRAM, INDEX_SCALE_BYTES)),
            other=0,
        )
        destination = folded_ptr + page * folded_page_stride + group * folded_row_stride
        tl.store(
            destination + within * INDEX_KEY_BYTES + key_offset[None, :],
            key,
            mask=tl.broadcast_to(valid, (ROWS_PER_PROGRAM, INDEX_KEY_BYTES)),
        )
        tl.store(
            destination + FOLDED_GROUP_ROWS * INDEX_KEY_BYTES + within * INDEX_SCALE_BYTES + scale_offset[None, :],
            scale,
            mask=tl.broadcast_to(valid, (ROWS_PER_PROGRAM, INDEX_SCALE_BYTES)),
        )


def _max_byte_offset(t: torch.Tensor) -> int:
    """Largest byte offset this view can reach; pure host-side arithmetic."""
    return t.storage_offset() + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))


def _fold_indexer_cache_rows_impl(cache, folded, slots):
    key, scale = cache
    tokens = slots.shape[0]
    rows_per_program = _FOLD_TILE_ROWS if tokens >= _FOLD_TILE_MIN_TOKENS else 1
    # r10: pick the narrower address math when every reachable offset fits int32.
    i64_addr = (
        max(
            _max_byte_offset(key),
            _max_byte_offset(scale),
            _max_byte_offset(folded),
        )
        > _INT32_MAX_OFFSET
    )
    _fold_indexer_rows[((tokens + rows_per_program - 1) // rows_per_program,)](
        slots,
        key,
        scale,
        folded,
        key.stride(0),
        key.stride(1),
        scale.stride(0),
        scale.stride(1),
        folded.stride(0),
        folded.stride(1),
        tokens,
        FOLDED_GROUP_ROWS,
        INDEX_KEY_BYTES,
        INDEX_SCALE_BYTES,
        ROWS_PER_PROGRAM=rows_per_program,
        I64_ADDR=i64_addr,
    )


@torch.library.custom_op("mojo_npu_triton_a5::fold_indexer_cache_rows", mutates_args=("folded",))
def _fold_indexer_cache_rows_leaf(
    key: torch.Tensor,
    scale: torch.Tensor,
    folded: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    _fold_indexer_cache_rows_impl((key, scale), folded, slots)


@_fold_indexer_cache_rows_leaf.register_fake
def _fold_indexer_cache_rows_fake(key, scale, folded, slots) -> None:
    return None


def fold_indexer_cache_rows_fwd(cache, folded, slots):
    key, scale = cache
    _fold_indexer_cache_rows_leaf(key, scale, folded, slots)
    return None
