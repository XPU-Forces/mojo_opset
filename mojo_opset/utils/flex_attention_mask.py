"""Packed BlockMask construction with bounded temporary memory."""

import torch
import torch.nn.functional as _F

from torch.nn.attention.flex_attention import BlockMask
from torch.nn.attention.flex_attention import _convert_mask_to_block_mask
from torch.nn.attention.flex_attention import _dense_to_ordered as _torch_dense_to_ordered
from torch.nn.attention.flex_attention import _ordered_to_dense as _torch_ordered_to_dense
from torch.nn.attention.flex_attention import create_mask as _torch_create_mask
from torch.nn.attention.flex_attention import noop_mask

from mojo_opset.utils.attention_dropout import _mark_verified_block_mask
from mojo_opset.utils.target import get_torch_device as _get_torch_device

_STRIPE_TARGET_BYTES = 256 * 1024**2

_BYTES_PER_MASK_ELEMENT = 8
_SORT_CHUNK_ELEMENTS = 4 * 1024**2


def binary_mask_to_ordered(dense_mask):
    """Encode a 0/1 BlockMask with stable column order and int32 metadata."""
    if dense_mask.device.type != "npu":
        return _torch_dense_to_ordered(dense_mask)

    integer_mask = dense_mask.to(torch.int32)
    counts = integer_mask.sum(dim=-1)
    # Binary values are exact in FP32; CANN's FP32 stable Sort uses vector cores.
    if integer_mask.numel() <= _SORT_CHUNK_ELEMENTS:
        indices = torch.argsort(integer_mask.to(torch.float32), dim=-1, descending=True, stable=True)
    else:
        columns = integer_mask.shape[-1]
        rows = integer_mask.reshape(-1, columns)
        indices = torch.empty_like(rows, memory_format=torch.contiguous_format)
        rows_per_chunk = max(_SORT_CHUNK_ELEMENTS // columns, 1)
        # Sort rows independently to bound CANN's FP32 Sort workspace.
        for start in range(0, rows.shape[0], rows_per_chunk):
            chunk = rows[start : start + rows_per_chunk].to(torch.float32)
            ordered = torch.argsort(chunk, dim=-1, descending=True, stable=True)
            indices[start : start + rows_per_chunk].copy_(ordered.to(torch.int32))
        indices = indices.reshape(integer_mask.shape)
    return counts.to(torch.int32).contiguous(), indices.to(torch.int32).contiguous()


def ordered_mask_to_dense(num_blocks_in_row, col_indices):
    """Rebuild binary BlockMask metadata with the NPU integer scatter-add path."""
    if col_indices.device.type != "npu":
        return _torch_ordered_to_dense(num_blocks_in_row, col_indices)
    if col_indices.numel() == 0:
        return torch.empty_like(col_indices, dtype=torch.int32, memory_format=torch.contiguous_format)

    columns = col_indices.shape[-1]
    indices = col_indices.reshape(-1, columns).to(torch.int64)
    valid = torch.arange(columns, dtype=torch.int32, device=col_indices.device) < num_blocks_in_row.reshape(-1, 1)
    # Preserve indexed assignment's negative indices and its discarded padding column.
    indices = torch.where(indices < 0, indices + columns + 1, indices)
    destinations = torch.where(valid, indices, columns)
    output = torch.zeros((indices.shape[0], columns + 1), dtype=torch.int32, device=col_indices.device)
    output.scatter_add_(1, destinations, valid.to(torch.int32))
    # Repeated valid indices still represent one visible block.
    return (output[:, :columns] > 0).to(torch.int32).reshape(col_indices.shape).contiguous()


def _create_sparse_block_from_block_mask(block_mask, mask_mod, seq_lengths, Q_BLOCK_SIZE=128, KV_BLOCK_SIZE=128):
    """Build both index directions directly, without a strided reverse-index view."""

    def ordered(mask):
        # Explicit copy avoids singleton-view argsort failures on some torch_npu/CANN versions.
        return binary_mask_to_ordered(mask.clone(memory_format=torch.contiguous_format))

    partial, full = block_mask
    kv_num_blocks, kv_indices = ordered(partial)
    q_num_blocks, q_indices = ordered(partial.transpose(-2, -1))
    full_kv_num_blocks, full_kv_indices = ordered(full) if full is not None else (None, None)
    full_q_num_blocks, full_q_indices = ordered(full.transpose(-2, -1)) if full is not None else (None, None)
    if seq_lengths is None:
        seq_lengths = (partial.shape[-2] * Q_BLOCK_SIZE, partial.shape[-1] * KV_BLOCK_SIZE)
    return BlockMask(
        seq_lengths=seq_lengths,
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        q_num_blocks=q_num_blocks,
        q_indices=q_indices,
        full_q_num_blocks=full_q_num_blocks,
        full_q_indices=full_q_indices,
        BLOCK_SIZE=(Q_BLOCK_SIZE, KV_BLOCK_SIZE),
        mask_mod=mask_mod if mask_mod is not None else noop_mask,
    )


def _round_up_to_multiple(x, multiple):
    """Round *x* up to the nearest multiple of *multiple*."""
    return (x + multiple - 1) // multiple * multiple


def _generate_stripe_mask(mask_mod, q_start, actual_q, KV_LEN, B, H, device):
    """Evaluate ``mask_mod`` for a horizontal stripe of Q rows.

    Returns a bool tensor of shape ``[B, H, actual_q, KV_LEN]``.

    For the common B=1/H=1 case we call ``mask_mod`` directly with 2-D index
    tensors, which avoids the Python overhead of ``create_mask``'s vmap stack.
    For multi-batch/multi-head we fall back to ``create_mask`` with a shifted
    mask_mod closure.
    """
    if B == 1 and H == 1:
        q_idx = torch.arange(q_start, q_start + actual_q, device=device, dtype=torch.int64)[:, None]
        kv_idx = torch.arange(0, KV_LEN, device=device, dtype=torch.int64)[None, :]
        mask_2d = mask_mod(0, 0, q_idx, kv_idx)
        return mask_2d.view(1, 1, actual_q, KV_LEN)

    def _shifted_mm(b, h, q_idx, kv_idx, _mm=mask_mod, _offset=q_start):
        return _mm(b, h, q_idx + _offset, kv_idx)

    return _torch_create_mask(_shifted_mm, B, H, actual_q, KV_LEN, device=device)


def _classify_stripe_blocks(stripe_mask, Q_BLOCK_SIZE, KV_BLOCK_SIZE):
    """Classify each (Q-block, KV-block) tile as full / partial / empty.

    Args:
        stripe_mask: bool tensor ``[B, H, stripe_q, KV_LEN_PADDED]`` whose Q and
            KV dimensions are already padded to multiples of block sizes.

    Returns:
        flags: int8 tensor ``[stripe_q_nb, KV_num_blocks]`` where
            0 = empty, 1 = partial, 2 = full.
    """
    if stripe_mask.device.type == "npu":
        from mojo_opset.utils.target import detect_target

        if detect_target().arch_key == "npu.a5":
            from mojo_opset import functions as _functions

            classify_mask_blocks = getattr(_functions, "classify_mask_blocks", None)
            if classify_mask_blocks is not None:
                return classify_mask_blocks(stripe_mask, Q_BLOCK_SIZE, KV_BLOCK_SIZE)

    stripe_q_nb = stripe_mask.shape[2] // Q_BLOCK_SIZE
    kv_num_blocks = stripe_mask.shape[3] // KV_BLOCK_SIZE
    partial_dense, full_dense = _convert_mask_to_block_mask(
        stripe_mask, Q_BLOCK_SIZE=Q_BLOCK_SIZE, KV_BLOCK_SIZE=KV_BLOCK_SIZE, separate_full_blocks=True
    )
    flags = torch.zeros((stripe_q_nb, kv_num_blocks), dtype=torch.int8, device=stripe_mask.device)
    flags[partial_dense[0, 0] == 1] = 1
    flags[full_dense[0, 0] == 1] = 2
    return flags


def _pack_stripe_partial_blocks(
    stripe_mask, flags, qs_block, Q_BLOCK_SIZE, KV_BLOCK_SIZE, running_total, partial_block_table, num_partial=None
):
    """Extract partial blocks from a stripe into the packed cache.

    For every (Q-block, KV-block) classified as partial, copy the
    ``[Q_BLOCK_SIZE, KV_BLOCK_SIZE]`` tile from ``stripe_mask`` into a flat list
    and record its packed index in ``partial_block_table``.

    Returns:
        packed_tiles: ``[num_partial, Q_BLOCK_SIZE, KV_BLOCK_SIZE]`` bool tensor.
        num_partial:  count of partial blocks in this stripe.
    """
    partial_bool = flags == 1
    if num_partial is None:
        num_partial = int(partial_bool.sum().item())
    if num_partial == 0:
        empty = torch.zeros((0, Q_BLOCK_SIZE, KV_BLOCK_SIZE), dtype=torch.bool, device=stripe_mask.device)
        return (empty, 0)
    stripe_q_nb = flags.shape[0]
    kv_num_blocks = flags.shape[1]
    sq_idx, kv_blk_idx = partial_bool.nonzero(as_tuple=True)
    blocks = stripe_mask.view(stripe_q_nb, Q_BLOCK_SIZE, kv_num_blocks, KV_BLOCK_SIZE)
    packed_tiles = blocks[sq_idx, :, kv_blk_idx, :]
    cumsum_per_row = partial_bool.to(torch.int32).cumsum(dim=-1)
    per_row_count = cumsum_per_row.max(dim=-1).values
    row_offset_local = per_row_count.cumsum(dim=-1) - per_row_count
    local_idx = cumsum_per_row[sq_idx, kv_blk_idx] - 1
    packed_idx = (row_offset_local[sq_idx] + local_idx + running_total).to(torch.int32)
    partial_block_table[qs_block + sq_idx, kv_blk_idx] = packed_idx
    return (packed_tiles, num_partial)


def _assemble_packed_block_mask(
    block_flags,
    packed_partial_mask,
    partial_block_table,
    global_per_row_count,
    Q_LEN,
    KV_LEN,
    Q_BLOCK_SIZE,
    KV_BLOCK_SIZE,
):
    """Assemble the final BlockMask from streaming stripe outputs.

    Args:
        block_flags:          ``[B, H, Q_nb, KV_nb]`` int8 (0/1/2).
        packed_partial_mask:  ``[total_partial, Q_BLOCK_SIZE, KV_BLOCK_SIZE]`` bool.
        partial_block_table:  ``[Q_nb, KV_nb]`` int32 (packed index or -1).
        global_per_row_count: ``[Q_nb]`` int32, partial count per Q-block row.
    """
    Q_num_blocks = block_flags.shape[2]
    partial_mask_offsets = (
        (global_per_row_count.cumsum(dim=-1) - global_per_row_count).view(1, 1, Q_num_blocks).contiguous()
    )
    partial_bm = (block_flags == 1).to(dtype=torch.int8)
    full_bm = (block_flags == 2).to(dtype=torch.int8)
    packed_block_mask = _create_sparse_block_from_block_mask(
        (partial_bm, full_bm), 2, (Q_LEN, KV_LEN), Q_BLOCK_SIZE, KV_BLOCK_SIZE
    )
    packed_block_mask.packed_partial_mask = packed_partial_mask
    packed_block_mask.partial_mask_offsets = partial_mask_offsets
    packed_block_mask.partial_block_table = partial_block_table
    if block_flags.shape[:2] == (1, 1):
        _mark_verified_block_mask(packed_block_mask)
    return packed_block_mask


def create_block_mask_patched(
    mask_mod, B=1, H=1, Q_LEN=None, KV_LEN=None, device=None, BLOCK_SIZE=128, stripe_q_blocks=None
):
    """Build a packed BlockMask with streaming stripe processing.

    Parameters are aligned with ``torch.nn.attention.flex_attention.create_block_mask``.

    The mask is built incrementally: Q rows are processed in horizontal stripes,
    each stripe small enough to keep peak HBM bounded. For every stripe we
    evaluate ``mask_mod``, classify blocks (full/partial/empty), and immediately
    pack partial blocks into a flat cache. This avoids materialising the full
    ``[Q_LEN, KV_LEN]`` dense mask at any point.

    Args:
        mask_mod: A mask_mod callable ``(b, h, q_idx, kv_idx) -> bool``.
            Supports any flexible mask pattern, e.g. ``_full_mask_mod``,
            ``_cross_sample_causal_video_bidir_mask_mod``, ``_sparse_mask_mod``, etc.
        B: Batch size (default 1).
        H: Number of heads (default 1).
        Q_LEN: Query sequence length. If None, inferred from KV_LEN.
        KV_LEN: Key/value sequence length. If None, inferred from Q_LEN.
        device: Device for tensor allocation. If None, uses NPU/CUDA.
        BLOCK_SIZE: Block size as int (square) or ``(Q_BLOCK_SIZE, KV_BLOCK_SIZE)`` tuple.
        stripe_q_blocks: Number of Q blocks per streaming stripe. If None, auto-computed
            to target ~256MB per stripe. Controls HBM peak consumption.

    Returns:
        BlockMask with ``packed_partial_mask``, ``partial_mask_offsets``,
        and ``partial_block_table`` attributes set.
    """
    if B != 1 or H != 1:
        raise NotImplementedError(
            "NPU packed BlockMask currently supports only batch/head-independent masks with B=1 and H=1"
        )
    if device is None:
        device = _get_torch_device()
    if Q_LEN is None and KV_LEN is not None:
        Q_LEN = KV_LEN
    if KV_LEN is None and Q_LEN is not None:
        KV_LEN = Q_LEN
    assert Q_LEN is not None and KV_LEN is not None, "Q_LEN and KV_LEN must be provided"
    if isinstance(BLOCK_SIZE, int):
        Q_BLOCK_SIZE, KV_BLOCK_SIZE = (BLOCK_SIZE, BLOCK_SIZE)
    else:
        Q_BLOCK_SIZE, KV_BLOCK_SIZE = BLOCK_SIZE
    Q_num_blocks = _round_up_to_multiple(Q_LEN, Q_BLOCK_SIZE) // Q_BLOCK_SIZE
    KV_num_blocks = _round_up_to_multiple(KV_LEN, KV_BLOCK_SIZE) // KV_BLOCK_SIZE
    KV_LEN_padded = KV_num_blocks * KV_BLOCK_SIZE
    if stripe_q_blocks is None:
        max_rows = max(1, _STRIPE_TARGET_BYTES // (KV_LEN_padded * _BYTES_PER_MASK_ELEMENT))
        stripe_q_blocks = max(1, max_rows // Q_BLOCK_SIZE)
    stripe_q_blocks = min(stripe_q_blocks, Q_num_blocks)
    block_flags = torch.zeros((B, H, Q_num_blocks, KV_num_blocks), device=device, dtype=torch.int8)
    partial_block_table = torch.full((Q_num_blocks, KV_num_blocks), -1, dtype=torch.int32, device=device)
    global_per_row_count = torch.zeros(Q_num_blocks, dtype=torch.int32, device=device)
    packed_tiles_list = []
    running_total = 0
    running_active = 0
    has_full_blocks = False
    for qs_block in range(0, Q_num_blocks, stripe_q_blocks):
        qe_block = min(qs_block + stripe_q_blocks, Q_num_blocks)
        q_start = qs_block * Q_BLOCK_SIZE
        stripe_q = (qe_block - qs_block) * Q_BLOCK_SIZE
        actual_q = min(stripe_q, Q_LEN - q_start)
        stripe_mask = _generate_stripe_mask(mask_mod, q_start, actual_q, KV_LEN, B, H, device)
        pad_q = stripe_q - actual_q
        pad_kv = KV_LEN_padded - KV_LEN
        if pad_q > 0 or pad_kv > 0:
            stripe_mask = _F.pad(stripe_mask, (0, pad_kv, 0, pad_q))
        flags = _classify_stripe_blocks(stripe_mask, Q_BLOCK_SIZE, KV_BLOCK_SIZE)
        block_flags[:, :, qs_block:qe_block, :] = flags
        partial_bool = flags == 1
        per_row_count = partial_bool.to(torch.int32).cumsum(dim=-1).max(dim=-1).values
        global_per_row_count[qs_block:qe_block] = per_row_count.to(torch.int32)
        stripe_partial, stripe_full = torch.stack([partial_bool.sum(), (flags == 2).sum()]).tolist()
        has_full_blocks = has_full_blocks or stripe_full > 0
        packed_tiles, num_partial = _pack_stripe_partial_blocks(
            stripe_mask,
            flags,
            qs_block,
            Q_BLOCK_SIZE,
            KV_BLOCK_SIZE,
            running_total,
            partial_block_table,
            num_partial=stripe_partial,
        )
        packed_tiles_list.append(packed_tiles)
        running_total += num_partial
        running_active += stripe_partial + stripe_full
        del stripe_mask, flags, partial_bool, per_row_count
    if running_total > 0:
        packed_partial_mask = torch.cat(packed_tiles_list, dim=0)
    else:
        packed_partial_mask = torch.zeros((0, Q_BLOCK_SIZE, KV_BLOCK_SIZE), dtype=torch.bool, device=device)
    del packed_tiles_list
    packed_block_mask = _assemble_packed_block_mask(
        block_flags,
        packed_partial_mask,
        partial_block_table,
        global_per_row_count,
        Q_LEN,
        KV_LEN,
        Q_BLOCK_SIZE,
        KV_BLOCK_SIZE,
    )
    packed_block_mask.has_full_blocks = has_full_blocks
    packed_block_mask.active_kv_blocks = running_active
    del block_flags, global_per_row_count
    return packed_block_mask


def try_create_video_block_mask(q_ranges, k_ranges, total_s, device, BLOCK_SIZE=128, tiles_per_chunk=512):
    """Pack frame-causal video masks without scanning dense token-pair stripes.

    Accept only contiguous frames and contiguous videos with prefix K ranges.
    Return None for other layouts so the caller can retain its generic path.
    SeedViT may attach CPU ranges at their producer to avoid reading NPU
    scalars here; callers without that hint incur one bulk copy per tensor.
    This constructs metadata only; attention still uses the selected provider.
    """
    total_s = int(total_s)
    if total_s <= 0 or q_ranges.ndim != 2 or k_ranges.shape != q_ranges.shape or q_ranges.shape[1] != 2:
        return None
    if q_ranges.dtype not in (torch.int32, torch.int64) or k_ranges.dtype not in (torch.int32, torch.int64):
        return None

    def host_ranges(ranges):
        host = getattr(ranges, "_mojo_host_ranges", None)
        return ranges.detach().cpu().tolist() if host is None else host

    q_host, k_host = host_ranges(q_ranges), host_ranges(k_ranges)
    if len(q_host) != q_ranges.shape[0] or len(k_host) != len(q_host):
        return None
    lengths, videos = [], []
    cursor, video_start, video_index = 0, None, -1
    for (q_start, q_end), (k_start, k_end) in zip(q_host, k_host):
        if q_start != cursor or q_end < q_start or q_end > total_s or k_end != q_end:
            return None
        if k_start != video_start:
            # A new video must begin at this frame, never revisit an old one.
            if k_start != q_start:
                return None
            video_start, video_index = k_start, video_index + 1
        lengths.append(q_end - q_start)
        videos.append(video_index)
        cursor = q_end
    if cursor != total_s:
        return None

    if isinstance(BLOCK_SIZE, int):
        bs_q, bs_kv = BLOCK_SIZE, BLOCK_SIZE
    else:
        bs_q, bs_kv = BLOCK_SIZE
    if min(bs_q, bs_kv, tiles_per_chunk) <= 0:
        raise ValueError("Block sizes and tiles_per_chunk must be positive")

    # Repeat on CPU, then transfer once: no per-frame NPU scalar extraction or
    # per-frame fill kernels. The producer hint is immutable host metadata.
    repeats = torch.tensor(lengths, dtype=torch.int64, device="cpu")
    frame_id = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.int32, device="cpu"), repeats, output_size=total_s
    ).to(device)
    video_id = torch.repeat_interleave(
        torch.tensor(videos, dtype=torch.int32, device="cpu"), repeats, output_size=total_s
    ).to(device)
    q_begin = torch.arange((total_s + bs_q - 1) // bs_q, device=device) * bs_q
    k_begin = torch.arange((total_s + bs_kv - 1) // bs_kv, device=device) * bs_kv
    q_end, k_end = (q_begin + bs_q - 1).clamp(max=total_s - 1), (k_begin + bs_kv - 1).clamp(max=total_s - 1)
    qv0, qv1 = video_id[q_begin][:, None], video_id[q_end][:, None]
    kv0, kv1 = video_id[k_begin][None, :], video_id[k_end][None, :]
    skip = (qv1 < kv0) | (qv0 > kv1) | (frame_id[q_end][:, None] < frame_id[k_begin][None, :])
    full = (
        ~skip
        & (qv0 == qv1)
        & (qv1 == kv0)
        & (kv0 == kv1)
        & (frame_id[q_begin][:, None] >= frame_id[k_end][None, :])
        & ((q_begin + bs_q)[:, None] <= total_s)
        & ((k_begin + bs_kv)[None, :] <= total_s)
    )
    partial = ~skip & ~full
    positions = partial.nonzero(as_tuple=False)
    # One dynamic nonzero remains; avoid a scalar sum().item() per stripe.
    q_offset = torch.arange(bs_q, device=device).view(1, bs_q, 1)
    k_offset = torch.arange(bs_kv, device=device).view(1, 1, bs_kv)
    tiles = []
    for start in range(0, positions.shape[0], tiles_per_chunk):
        pairs = positions[start : start + tiles_per_chunk]
        qi = pairs[:, 0, None, None] * bs_q + q_offset
        ki = pairs[:, 1, None, None] * bs_kv + k_offset
        valid = (qi < total_s) & (ki < total_s)
        qi, ki = qi.clamp(max=total_s - 1), ki.clamp(max=total_s - 1)
        tiles.append((video_id[qi] == video_id[ki]) & (frame_id[ki] <= frame_id[qi]) & valid)
    packed = torch.cat(tiles) if tiles else torch.empty((0, bs_q, bs_kv), dtype=torch.bool, device=device)
    table = torch.full(partial.shape, -1, dtype=torch.int32, device=device)
    table[positions[:, 0], positions[:, 1]] = torch.arange(positions.shape[0], dtype=torch.int32, device=device)
    flags = (partial.to(torch.int8) + 2 * full.to(torch.int8))[None, None]
    return _assemble_packed_block_mask(
        flags, packed, table, partial.sum(-1, dtype=torch.int32), total_s, total_s, bs_q, bs_kv
    )


create_flex_block_mask = create_block_mask_patched
