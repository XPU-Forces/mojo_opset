"""Eager reference for the folded A5 index-cache view (pure copy semantics)."""

import torch

FOLDED_GROUP_ROWS = 8
INDEX_KEY_BYTES = 64
INDEX_SCALE_BYTES = 4
FOLDED_ROW_BYTES = FOLDED_GROUP_ROWS * (INDEX_KEY_BYTES + INDEX_SCALE_BYTES)


def fold_indexer_cache_rows_fwd(cache, folded, slots):
    """Copy ``[page, row]`` key/scale rows into their eight-row folded group."""
    key, scale = cache
    for token in range(slots.shape[0]):
        page, row = int(slots[token, 0]), int(slots[token, 1])
        if page < 0 or row < 0:
            continue
        group, lane = divmod(row, FOLDED_GROUP_ROWS)
        key_start = lane * INDEX_KEY_BYTES
        scale_start = FOLDED_GROUP_ROWS * INDEX_KEY_BYTES + lane * INDEX_SCALE_BYTES
        folded[page, group, 0, key_start : key_start + INDEX_KEY_BYTES] = key[page, row, 0]
        folded[page, group, 0, scale_start : scale_start + INDEX_SCALE_BYTES] = scale[page, row, 0]
    return None
