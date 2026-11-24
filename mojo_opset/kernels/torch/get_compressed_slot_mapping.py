"""Eager reference for the compressed-KV slot mapping."""

import torch


def get_compressed_slot_mapping_fwd(
    num_tokens,
    slot_mapping,
    query_start_loc,
    seq_lens,
    block_table,
    block_size,
    compress_ratio,
    out,
    dcp_world_size,
    cp_interleave,
    max_query_len,
    slot_contig=None,
    positions=None,
):
    """Vectorised implementation, written into ``out``."""
    if out.numel() > num_tokens:
        out[num_tokens:] = -1
    if num_tokens:
        # qsl[-1] == num_tokens under cu_seqlens semantics.
        qsl = query_start_loc.to(torch.int64)
        q_lens = qsl[1:] - qsl[:-1]
        request = torch.repeat_interleave(torch.arange(q_lens.numel(), device=qsl.device), q_lens)
        token = torch.arange(num_tokens, device=qsl.device)
        token_pos = seq_lens.to(torch.int64)[request] - q_lens[request] + (token - qsl[request])
        slots = slot_mapping.to(torch.int64)
        valid = ((token_pos + 1) % compress_ratio == 0) & (slots != -1)
        # DCP rank-local position: the state lives on the rank owning its last token.
        local_pos = (
            token_pos // (cp_interleave * dcp_world_size) * cp_interleave
            + token_pos % cp_interleave
        )
        pos_after_compress = local_pos // compress_ratio
        col = pos_after_compress // block_size
        # PAD / non-tail tokens can reach past the table width; gather page 0 there,
        # ``valid`` still decides the stored value.
        safe_col = torch.where(valid, col, torch.zeros_like(col))
        block_numbers = block_table.to(torch.int64)[request, safe_col]
        values = block_numbers * block_size + pos_after_compress % block_size
        out[:num_tokens] = torch.where(valid, values, torch.full_like(values, -1))
    if slot_contig is not None and positions is not None:
        slots = out[:num_tokens]
        pos = positions[:num_tokens].to(torch.int64)
        prev = torch.full_like(slots, -2)
        prev[compress_ratio:] = slots[:-compress_ratio]
        prev_pos = torch.full_like(pos, -2)
        prev_pos[compress_ratio:] = pos[:-compress_ratio]
        contig = (
            (slots != -1)
            & (prev != -1)
            & (slots == prev + 1)
            & (pos == prev_pos + compress_ratio)
            & ((pos + 1) % compress_ratio == 0)
        )
        slot_contig[:num_tokens] = contig.to(torch.uint8)
    return None
