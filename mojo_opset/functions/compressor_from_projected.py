"""Token-aligned C2 pooling of FP32 projections."""

from operator import index

import torch

from ._dispatch import load_impl

STATE_RING_ROWS = 32


def _validate(kv, scores, state_cache, metadata, out, max_query_len, num_cores, prev_rows, prev_row_indices):
    if kv.dtype != torch.float32 or scores.dtype != torch.float32 or state_cache.dtype != torch.float32:
        raise ValueError("Projections and ring state must be FP32")
    if kv.ndim != 2 or scores.shape != kv.shape:
        raise ValueError("Expected matching [tokens, width] projections")
    tokens, width = kv.shape
    if width < 1 or width & (width - 1):
        raise ValueError("Compressor width must be a positive power of two")
    if state_cache.ndim != 3 or state_cache.shape[1:] != (STATE_RING_ROWS, 2 * width):
        raise ValueError("Expected FP32 [blocks, 32, 2*width] ring state")
    if metadata.dtype != torch.int32 or metadata.ndim != 2 or metadata.shape[0] != 5:
        raise ValueError("Expected INT32 [5, requests] device metadata")
    if out.dtype != torch.bfloat16 or out.shape != kv.shape:
        raise ValueError("Expected token-aligned BF16 pooled output")
    tensors = [kv, scores, state_cache, metadata, out]
    if (prev_rows is None) != (prev_row_indices is None):
        raise ValueError("Expected both gathered rows and predecessor indices, or neither")
    if prev_rows is not None:
        if prev_rows.dtype != torch.float32 or prev_rows.ndim != 2 or prev_rows.shape[1] != 2 * width:
            raise ValueError("Expected FP32 [gathered rows, 2*width] projections")
        if prev_row_indices.dtype != torch.int64 or prev_row_indices.shape != (metadata.shape[1],):
            raise ValueError("Expected one INT64 predecessor index per request")
        tensors.extend((prev_rows, prev_row_indices))
    if any(not tensor.is_contiguous() or tensor.device != kv.device for tensor in tensors):
        raise ValueError("Compressor tensors must be contiguous and share one device")
    try:
        max_query_len, num_cores = index(max_query_len), index(num_cores)
    except TypeError as error:
        raise ValueError("Compressor launch bounds must be integers") from error
    if num_cores <= 0 or not 0 <= max_query_len <= tokens:
        raise ValueError("Invalid compressor launch bounds")
    return max_query_len, num_cores


def compressor_from_projected(
    kv,
    scores,
    state_cache,
    metadata,
    out,
    *,
    max_query_len,
    num_cores,
    prev_rows=None,
    prev_row_indices=None,
    implementation=None,
):
    """Write BF16 pooled rows at the local indices of globally odd tokens.

    Metadata is device INT32 [5, requests] with rows for start, length, reserved
    output base, input base and ring page. An odd start uses a gathered
    predecessor when its index is nonnegative and otherwise reads the old ring.
    The ring is updated in place after pooling only when no gather is supplied.
    The supplied output is cleared and returned.
    """
    max_query_len, num_cores = _validate(
        kv, scores, state_cache, metadata, out, max_query_len, num_cores, prev_rows, prev_row_indices
    )
    if kv.shape[0] == 0 or metadata.shape[1] == 0 or max_query_len == 0 or state_cache.shape[0] <= 1:
        return out.zero_()
    if implementation is None and kv.device.type == "cpu":
        implementation = "torch"
    forward, _ = load_impl("compressor_from_projected", implementation)
    out.zero_()
    forward(kv, scores, state_cache, metadata, out, max_query_len, num_cores, prev_rows, prev_row_indices)
    return out
