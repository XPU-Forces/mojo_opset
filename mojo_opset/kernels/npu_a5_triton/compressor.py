"""A5/950 provider for the projected compressor with 950-specific tiling."""

import triton

from mojo_opset.kernels._compressor_triton import STATE_RING_ROWS
from mojo_opset.kernels._compressor_triton import _cache_update_kernel
from mojo_opset.kernels._compressor_triton import _pool_kernel

# Ascend950 has 56 vector cores. Eight pair-groups per program improves K2
# launch amortization on the large even-length workloads without changing the
# kernel's pair order or memory contract.
GROUP_CHUNK = 8
ODD_GROUP_CHUNK = 1


def compressor_from_projected_fwd(
    kv,
    scores,
    state_cache,
    metadata,
    out,
    max_query_len,
    num_cores,
    prev_rows,
    prev_row_indices,
):
    if kv.device.type != "npu":
        raise ValueError("Projected Triton compressor requires an NPU")
    out.zero_()
    tokens, width = kv.shape
    requests = metadata.shape[1]
    if tokens == 0 or requests == 0 or max_query_len == 0:
        return out

    groups = (max_query_len + 1) // 2
    if groups < 16:
        group_chunk = 1
    elif max_query_len % 2:
        group_chunk = ODD_GROUP_CHUNK
    else:
        group_chunk = GROUP_CHUNK
    group_slots = triton.cdiv(groups, group_chunk)
    has_prev = prev_rows is not None
    _pool_kernel[(min(num_cores, requests * group_slots),)](
        out,
        kv,
        scores,
        state_cache,
        metadata,
        prev_rows if has_prev else kv,
        prev_row_indices if has_prev else metadata,
        requests * group_slots,
        group_slots,
        requests,
        state_cache.shape[0],
        width,
        group_chunk,
        has_prev,
        STATE_RING_ROWS,
        enable_fp_fusion=False,
    )
    if not has_prev:
        writes = min(max_query_len, STATE_RING_ROWS)
        write_chunk = 16 if width <= 128 and writes >= 16 else (8 if writes >= 8 else 1)
        write_slots = triton.cdiv(writes, write_chunk)
        _cache_update_kernel[(min(num_cores, requests * write_slots),)](
            kv,
            scores,
            state_cache,
            metadata,
            requests * write_slots,
            write_slots,
            requests,
            state_cache.shape[0],
            width,
            write_chunk,
            STATE_RING_ROWS,
        )
    return out


__all__ = ["compressor_from_projected_fwd", "GROUP_CHUNK", "ODD_GROUP_CHUNK"]
