"""Device-independent reference for projected C2 pooling."""

import torch

STATE_RING_ROWS = 32


def compressor_from_projected_fwd(
    kv, scores, state_cache, metadata, out, max_query_len, num_cores, prev_rows, prev_row_indices
):
    _, width = kv.shape
    starts, lengths, _, bases, pages = metadata.long().unbind()
    valid = (pages > 0) & (pages < state_cache.shape[0]) & (lengths > 0)
    requests = valid.nonzero(as_tuple=True)[0]
    starts, lengths, bases, pages = (field[requests] for field in (starts, lengths, bases, pages))

    offsets = torch.arange(max_query_len, device=kv.device)
    complete = (offsets < lengths[:, None]) & ((starts[:, None] + offsets) % 2 == 1)
    request, offset = complete.nonzero(as_tuple=True)
    completion = bases[request] + offset
    previous = (completion - 1).clamp_min(0)
    k0 = kv[previous]
    s0 = scores[previous]

    # Take history only for the first completion of an odd-start request.
    leading = (offset == 0).nonzero(as_tuple=True)[0]
    leading_request = request[leading]
    ring_slot = (starts[leading_request] - 1) % STATE_RING_ROWS
    if prev_rows is not None:
        predecessor = prev_row_indices[requests[leading_request]]
        from_gather = predecessor >= 0
        k0[leading[from_gather]] = prev_rows[predecessor[from_gather], :width]
        s0[leading[from_gather]] = prev_rows[predecessor[from_gather], width:]
        leading = leading[~from_gather]
        leading_request = leading_request[~from_gather]
        ring_slot = ring_slot[~from_gather]
    history = state_cache[pages[leading_request], ring_slot]
    k0[leading] = history[:, :width]
    s0[leading] = history[:, width:]

    pair_k = torch.stack((k0, kv[completion]), dim=1)
    pair_s = torch.stack((s0, scores[completion]), dim=1)
    pooled = (pair_k * pair_s.softmax(dim=1)).sum(dim=1)
    out.index_copy_(0, completion, pooled.to(torch.bfloat16))

    if prev_rows is None:
        tail = lengths.clamp_max(STATE_RING_ROWS)
        tail_offsets = torch.arange(min(max_query_len, STATE_RING_ROWS), device=kv.device)
        request, offset = (tail_offsets < tail[:, None]).nonzero(as_tuple=True)
        offsets = lengths[request] - tail[request] + offset
        slots = (starts[request] + offsets) % STATE_RING_ROWS
        targets = pages[request] * STATE_RING_ROWS + slots

        # Stable sorting leaves the last request as the last writer to each slot.
        order = targets.argsort(stable=True)
        sorted_targets = targets[order]
        keep = torch.ones_like(sorted_targets, dtype=torch.bool)
        keep[:-1] = sorted_targets[:-1] != sorted_targets[1:]
        selected = order[keep]
        source = bases[request[selected]] + offsets[selected]
        state_cache.view(-1, 2 * width).index_copy_(0, targets[selected], torch.cat((kv[source], scores[source]), 1))
    return out
