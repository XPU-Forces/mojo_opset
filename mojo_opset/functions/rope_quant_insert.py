"""Latent RoPE + quantised insert into the paged compressed-KV cache."""

from typing import Optional

import torch

from ._checks import _require_inference
from ._dispatch import load_impl


def rope_quant_insert(
    latent: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    compress_ratio: int,
    fp8_scale: Optional[torch.Tensor] = None,
    slot_contig: Optional[torch.Tensor] = None,
    *,
    implementation: Optional[str] = None,
) -> torch.Tensor:
    """Rotate the last 64 latent dims and write the group-tail token into ``kv_cache``.

    Only tokens with ``(positions[t] + 1) % compress_ratio == 0`` and
    ``slot_mapping[t] >= 0`` write; every other token leaves the cache untouched.
    The rotation is a GPT-J half-rotation at the group start position
    (``position // compress_ratio * compress_ratio``).

    ``latent`` is bf16 ``[tokens, 512]``; ``cos_sin_cache`` is FP32
    ``[max_pos, 64]`` holding 32 cos then 32 sin values; ``slot_mapping`` is int64.
    ``positions`` may be longer than ``slot_mapping``; only the first
    ``slot_mapping.numel()`` entries are read.
    ``slot_contig`` (optional, ``[tokens]`` uint8/int32/int64, same device) is the
    flag buffer of ``get_compressed_slot_mapping``: ``slot_contig[t] > 0`` marks a
    valid group-tail token whose slot and position both continue the previous
    group tail's (slot + 1, position + compress_ratio). The insert writes a
    group of tokens as one 2D tile only when all its
    flags are set and its slots lie inside one page; every other token is written
    on its own. When omitted, every token is written on its own; pass the flags
    to enable the 2D group tile path on A5 (the A2 provider has no 2D path and
    ignores them).
    ``kv_cache`` selects the record layout:

    * ``uint8 [pages, block, 584]`` - 448 UE8M0 FP8 dims + 128-byte BF16 RoPE tail,
      with the 7 scale bytes in the page's trailing scale area; the page stride must
      be at least ``block * 584`` bytes and, together with the cache's base address,
      even so the 2-byte BF16 tail writes stay aligned;
    * ``uint8 [pages, block, 528]`` - MXFP8 over all 512 rotated dims, 16 scales
      inside the record; the page stride must be at least ``block * 528`` bytes;
    * ``bf16`` / ``float8_e4m3fn`` ``[pages, block, 512]`` - plain ``[448 | 64]`` row;
      the FP8 variant needs ``fp8_scale`` (a one-element FP32 tensor).

    The ``npu.a2`` provider supports the plain bf16 record only; the FP8 and MXFP8
    records fail fast on A2 and need A5.

    The cache is written in place and returned.
    """
    _require_inference("rope_quant_insert", latent, cos_sin_cache, kv_cache)
    if latent.ndim != 2 or latent.shape[1] != 512 or latent.dtype != torch.bfloat16:
        raise ValueError("latent must be a bf16 [tokens, 512] tensor")
    if not latent.is_contiguous():
        raise ValueError("latent must be contiguous")
    if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("positions must be a 1D int32/int64 tensor")
    if slot_mapping.ndim != 1 or slot_mapping.dtype != torch.int64:
        raise ValueError("slot_mapping must be a 1D int64 tensor")
    if slot_mapping.numel() > min(latent.shape[0], positions.numel()):
        raise ValueError("slot_mapping cannot be longer than latent/positions")
    if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[-1] != 64 or cos_sin_cache.dtype != torch.float32:
        raise ValueError("cos_sin_cache must be an FP32 [max_pos, 64] tensor")
    if cos_sin_cache.stride(-1) != 1:
        raise ValueError("cos_sin_cache must be contiguous in the last dimension")
    if compress_ratio not in (1, 2):
        raise ValueError("compress_ratio must be 1 or 2")
    for name, tensor in (
        ("positions", positions),
        ("cos_sin_cache", cos_sin_cache),
        ("kv_cache", kv_cache),
        ("slot_mapping", slot_mapping),
    ):
        if tensor.device != latent.device:
            raise ValueError(f"{name} must be on the latent device")
    if kv_cache.ndim != 3:
        raise ValueError("kv_cache must be [pages, block, record]")
    if kv_cache.dtype == torch.uint8:
        if kv_cache.shape[-1] not in (584, 528):
            raise ValueError(
                "uint8 records must be 584 (FP8 + BF16 tail) or 528 (MXFP8); "
                "288-byte NVFP4 records have no Ascend equivalent"
            )
        if kv_cache.stride(-1) != 1:
            raise ValueError("kv_cache must be contiguous in the record dimension")
        if kv_cache.stride(1) != kv_cache.shape[-1]:
            raise ValueError(
                "uint8 records must be one record per row: stride(1) must equal the record size"
            )
        page_bytes = kv_cache.shape[1] * kv_cache.shape[-1]
        if kv_cache.stride(0) < page_bytes:
            raise ValueError(
                f"uint8 page stride must be at least {page_bytes} bytes "
                f"(block * record), got {kv_cache.stride(0)}"
            )
        if kv_cache.shape[-1] == 584:
            # The BF16 RoPE tail is written through a 2-byte pointer, so the record
            # offsets of every page must stay 2-byte aligned.
            if kv_cache.stride(0) % 2 != 0:
                raise ValueError("uint8 584-byte records need an even page stride for the 2-byte BF16 tail")
            if kv_cache.data_ptr() % 2 != 0:
                raise ValueError("uint8 584-byte records need an even base address for the 2-byte BF16 tail")
    elif kv_cache.dtype in (torch.bfloat16, torch.float8_e4m3fn):
        if kv_cache.shape[-1] != 512 or kv_cache.stride(-1) != 1:
            raise ValueError("plain records must be [pages, block, 512] with unit last stride")
        if kv_cache.dtype == torch.float8_e4m3fn:
            if fp8_scale is None or fp8_scale.numel() != 1 or fp8_scale.dtype != torch.float32:
                raise ValueError("float8_e4m3fn caches need a one-element FP32 fp8_scale")
            if fp8_scale.device != latent.device:
                raise ValueError("fp8_scale must be on the latent device")
    else:
        raise ValueError("kv_cache must be uint8, bfloat16 or float8_e4m3fn")
    if slot_contig is not None:
        if slot_contig.dtype not in (torch.uint8, torch.int32, torch.int64):
            raise ValueError("slot_contig must be uint8/int32/int64")
        if slot_contig.numel() != slot_mapping.numel() or slot_contig.device != latent.device:
            raise ValueError("slot_contig must be [tokens] on the latent device")
    forward, _ = load_impl("rope_quant_insert", implementation)
    forward(
        latent,
        positions,
        cos_sin_cache,
        kv_cache,
        slot_mapping,
        int(compress_ratio),
        fp8_scale,
        slot_contig,
    )
    return kv_cache
