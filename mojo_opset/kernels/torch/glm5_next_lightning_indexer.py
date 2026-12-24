"""Reference eager torch implementation of the GLM-5 DSA sparse indexer read side."""

import torch

_NEG_SENTINEL = torch.finfo(torch.float32).min


def _request_ids(cum_query_lens: torch.Tensor, tokens: int, device: torch.device) -> torch.Tensor:
    """Request owning every token; padding tokens past the last request map to ``R``."""
    cum = cum_query_lens.to(torch.int64)
    # The right-side insertion point skips zero-length requests, which own no tokens.
    return torch.searchsorted(cum[1:], torch.arange(tokens, device=device), right=True)


def _pool_scores(
    query: torch.Tensor,
    weights: torch.Tensor,
    pool_cache: torch.Tensor,
    block_table: torch.Tensor,
    cum_query_lens: torch.Tensor,
    pool_seq_lens: torch.Tensor,
    positions: torch.Tensor,
    pool_size: int,
    max_pool_seq_len: int,
) -> torch.Tensor:
    """Per-token pool scores in fp32, ``[T, max_pool_seq_len]``; invisible lanes hold the sentinel."""
    tokens, heads, dim = query.shape
    num_requests = block_table.shape[0]
    block = pool_cache.shape[1]
    neg = torch.tensor(_NEG_SENTINEL, dtype=torch.float32, device=query.device)

    pos = positions.to(torch.int64)
    seq_lens = pool_seq_lens.to(torch.int64)
    req = _request_ids(cum_query_lens, tokens, query.device)
    visible = torch.minimum((pos + 1) // pool_size, seq_lens[req.clamp(max=num_requests - 1)])
    visible = torch.where(req < num_requests, visible, torch.zeros_like(visible))

    # Physical row of every logical pool, resolved once per request.
    pools = torch.arange(max_pool_seq_len, device=query.device)
    page_slot = pools // block
    row_in_block = pools - page_slot * block
    pages = block_table.to(torch.int64)[:, page_slot]
    keys = pool_cache[pages, row_in_block].to(torch.float32)

    scores = torch.empty((tokens, max_pool_seq_len), dtype=torch.float32, device=query.device)
    qf = query.to(torch.float32)
    wf = weights.to(torch.float32)
    chunk = max(1, min(tokens, 2**28 // max(1, heads * max_pool_seq_len)))
    for t0 in range(0, tokens, chunk):
        t1 = min(t0 + chunk, tokens)
        # Padding rows own no request; clamping keeps the gather in-bounds, and visible == 0
        # already forces their whole score row to the sentinel.
        token_keys = keys[req[t0:t1].clamp(max=num_requests - 1)]
        per_head = torch.einsum("thd,tgd->thg", qf[t0:t1], token_keys)
        per_head.relu_()
        merged = torch.einsum("th,thg->tg", wf[t0:t1], per_head)
        merged = torch.where(merged == merged, merged, neg)
        merged.masked_fill_(pools >= visible[t0:t1, None], neg)
        scores[t0:t1] = merged
    return scores


def glm5_next_lightning_indexer_fwd(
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
) -> torch.Tensor:
    """Score pools per token, top-k select pools and expand them back to token indices.
    Weights arrive already folded with ``softmax_scale`` (``1/sqrt(D)``) and ``n_heads**-0.5``;
    returns int32 ``[T, 1, index_topk + index_kpool - 1]`` with unselected slots at -1.
    """
    tokens, heads, dim = query.shape
    num_requests = block_table.shape[0]
    output_width = index_topk + index_kpool - 1
    out = torch.full((tokens, output_width), -1, dtype=torch.int32, device=query.device)
    if tokens == 0 or num_requests == 0:
        return out.unsqueeze(1)

    neg = torch.tensor(_NEG_SENTINEL, dtype=torch.float32, device=query.device)
    pos = positions.to(torch.int64)
    req = _request_ids(cum_query_lens, tokens, query.device)
    scores = _pool_scores(
        query, weights, pool_cache, block_table, cum_query_lens, pool_seq_lens, positions, index_kpool, max_pool_seq_len
    )

    select_k = min(index_topk // index_kpool, max_pool_seq_len)
    topk_scores, pool_ids = torch.topk(scores, select_k, dim=1)
    pool_ids = torch.where(topk_scores > neg, pool_ids, -1).to(torch.int32)

    columns = torch.arange(index_topk, device=query.device)
    slot = columns // index_kpool
    in_pool = columns - slot * index_kpool
    # Gather along the pool axis: indexing a [T, 1] tensor with a 1-D index list misbehaves on
    # the NPU backend, and select_k == 1 makes pool_ids exactly that.
    gather_slot = slot.clamp(max=select_k - 1).unsqueeze(0).expand(tokens, -1)
    selected = pool_ids.gather(1, gather_slot)
    valid = (slot < select_k) & (selected >= 0)
    out[:, :index_topk] = torch.where(valid, selected * index_kpool + in_pool, -1)

    tail_start = (pos + 1) // index_kpool * index_kpool
    tail_count = pos + 1 - tail_start
    fixed_column = torch.full_like(tail_start, index_topk)
    tail_column = torch.minimum(tail_start, fixed_column) if pack_tail else fixed_column
    rows = torch.arange(tokens, device=query.device)
    for offset in range(index_kpool - 1):
        value = torch.where(offset < tail_count, (tail_start + offset).to(torch.int32), -1)
        value = torch.where(req < num_requests, value, -1)
        out[rows, tail_column + offset] = value
    return out.unsqueeze(1)
