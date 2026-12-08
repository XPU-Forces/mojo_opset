"""GLM-5 DSA sparse indexer read side: pool scoring, top-k selection, expansion."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl

_OP = "glm5_next_lightning_indexer"
_ACT_DTYPES = (torch.bfloat16, torch.float16)
_INDEX_DTYPES = (torch.int32, torch.int64)


def glm5_next_lightning_indexer(
    query: torch.Tensor,
    weights: torch.Tensor,
    pool_cache: torch.Tensor,
    block_table: torch.Tensor,
    cum_query_lens: torch.Tensor,
    pool_seq_lens: torch.Tensor,
    positions: torch.Tensor,
    index_topk: int,
    index_kpool: int,
    max_pool_seq_len: int,
    pack_tail: bool = False,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Select the top-k pooled keys visible to every query token and expand them to token indices.

    Per token ``t`` in request ``r`` (``cum_query_lens[r] <= t < cum_query_lens[r+1]``),
    the score of pool ``g`` is ``sum_h weights[t, h] * relu(sum_d query[t, h, d] * pool_key[g, d])``:
    the ReLU is per head, before the head-weighted reduction, so the head weighting cannot be
    folded into the query as a single dot product. ``weights`` is expected to already carry
    ``softmax_scale`` (``1/sqrt(head_dim)``) and ``n_heads**-0.5``; nothing is rescaled here.
    A token only sees pools ``[0, min((positions[t] + 1) // index_kpool, pool_seq_lens[r]))``;
    the top ``min(index_topk // index_kpool, max_pool_seq_len)`` pools are selected and each
    selected pool ``g`` expands to the ``index_kpool`` consecutive token indices
    ``g * index_kpool + i`` in output columns ``[0, index_topk)``. The trailing
    ``positions[t] + 1 - (positions[t] + 1) // index_kpool * index_kpool`` tokens of the last
    partial pool occupy ``index_kpool - 1`` more columns: at ``[index_topk, index_topk + index_kpool)``
    by default, or starting at ``min(tail_start, index_topk)`` when ``pack_tail`` is ``True``.
    Unselected slots are ``-1``. Exactly tied scores select an implementation-defined subset of the
    tied pools, so when ties are possible compare sorted output rows (the selected multiset) rather
    than element order.

    Shapes and dtypes:

    * ``query``: ``[T, H, D]`` bf16 or fp16, unit stride in the last dimension.
    * ``weights``: ``[T, H]``, same dtype as ``query``.
    * ``pool_cache``: ``[pages, block, D]``, same dtype as ``query``; ``pages`` and ``block``
      must be positive.
    * ``block_table``: ``[R, page_cols]`` int32 or int64; ``page_cols`` must cover
      ``ceil(max_pool_seq_len / block)`` pages.
    * ``cum_query_lens``: ``[R + 1]`` int32 or int64 prefix sums whose first element is ``0``.
    * ``pool_seq_lens``: ``[R]`` int32 or int64.
    * ``positions``: ``[T]`` int32 or int64.

    Precedence conditions (not validated, they would require a device sync): pool slots stay
    inside ``block_table`` rows and the cache, ``pool_seq_lens[r] <= max_pool_seq_len``, and
    ``positions`` is consistent with the request layout. Output is ``[T, 1, index_topk + index_kpool - 1]``
    int32. ``T == 0`` or ``R == 0`` returns an all-``-1`` output without launching a kernel.
    """
    _require_inference(_OP, query, weights, pool_cache, block_table, cum_query_lens, pool_seq_lens, positions)
    for name, value in (
        ("index_topk", index_topk),
        ("index_kpool", index_kpool),
        ("max_pool_seq_len", max_pool_seq_len),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive int")
    if index_topk % index_kpool != 0:
        raise ValueError("index_topk must be a multiple of index_kpool")
    if query.ndim != 3 or query.dtype not in _ACT_DTYPES:
        raise ValueError("query must be a [T, H, D] bf16/fp16 tensor")
    if query.stride(-1) != 1:
        raise ValueError("query must have unit stride in the last dimension")
    tokens, heads, dim = query.shape
    if heads < 1 or dim < 1:
        raise ValueError("query must have positive head count and head dim")
    if weights.shape != (tokens, heads) or weights.dtype != query.dtype:
        raise ValueError("weights must be a [T, H] tensor with query's dtype")
    if weights.stride(-1) != 1:
        raise ValueError("weights must have unit stride in the last dimension")
    if pool_cache.ndim != 3 or pool_cache.dtype != query.dtype:
        raise ValueError("pool_cache must be a [pages, block, D] tensor with query's dtype")
    if pool_cache.shape[-1] != dim:
        raise ValueError("pool_cache must match query's head dim")
    if pool_cache.stride(-1) != 1:
        raise ValueError("pool_cache must have unit stride in the last dimension")
    pages, block = pool_cache.shape[0], pool_cache.shape[1]
    if pages < 1 or block < 1:
        raise ValueError("pool_cache must have positive page count and block size")
    if block_table.ndim != 2 or block_table.dtype not in _INDEX_DTYPES:
        raise ValueError("block_table must be a [R, page_cols] int32/int64 tensor")
    if block_table.stride(-1) != 1:
        raise ValueError("block_table must have unit stride in the last dimension")
    requests = block_table.shape[0]
    if cum_query_lens.ndim != 1 or cum_query_lens.dtype not in _INDEX_DTYPES:
        raise ValueError("cum_query_lens must be a [R + 1] int32/int64 tensor")
    if cum_query_lens.stride(-1) != 1:
        raise ValueError("cum_query_lens must have unit stride in the last dimension")
    if cum_query_lens.numel() != requests + 1:
        raise ValueError("cum_query_lens must have R + 1 elements for block_table's R")
    if pool_seq_lens.ndim != 1 or pool_seq_lens.dtype not in _INDEX_DTYPES:
        raise ValueError("pool_seq_lens must be an [R] int32/int64 tensor")
    if pool_seq_lens.stride(-1) != 1:
        raise ValueError("pool_seq_lens must have unit stride in the last dimension")
    if pool_seq_lens.numel() != requests:
        raise ValueError("pool_seq_lens must have one entry per block_table row")
    if positions.shape != (tokens,) or positions.dtype not in _INDEX_DTYPES:
        raise ValueError("positions must be a [T] int32/int64 tensor")
    if positions.stride(-1) != 1:
        raise ValueError("positions must have unit stride in the last dimension")
    if (max_pool_seq_len + block - 1) // block > block_table.shape[1]:
        raise ValueError("block_table must have ceil(max_pool_seq_len / block) page columns")
    for name, tensor in (
        ("weights", weights),
        ("pool_cache", pool_cache),
        ("block_table", block_table),
        ("cum_query_lens", cum_query_lens),
        ("pool_seq_lens", pool_seq_lens),
        ("positions", positions),
    ):
        if tensor.device != query.device:
            raise ValueError(f"{name} must be on the query device")
    output_width = index_topk + index_kpool - 1
    if tokens == 0 or requests == 0:
        return torch.full((tokens, 1, output_width), -1, dtype=torch.int32, device=query.device)
    forward, _ = load_impl(_OP, implementation)
    return forward(
        query,
        weights,
        pool_cache,
        block_table,
        cum_query_lens,
        pool_seq_lens,
        positions,
        index_topk,
        index_kpool,
        max_pool_seq_len,
        pack_tail,
    )
