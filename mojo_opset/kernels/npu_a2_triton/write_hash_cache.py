import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import libentry

# Cache value for tokens that take no part in an n-gram (image spans).
DEAD_ID = -1

# Tokens per program. Tuned on 910B3 (10 prefill cases, 48k..1m tokens, cold):
# 256 is the geomean optimum, 512 measures 2.1% more time and 1024 10.5% more,
# because widening the block only adds BAR traffic to the per-row scatter
# handshake. 256 is also the vLLM launch-site value.
BLOCK_SIZE = 256

# float32 represents every integer below 2**24 exactly. The fast kernel below
# compares in float32, so both the slot values (bounded by the cache length)
# and the row indices (bounded by num_tokens) must stay inside that range.
_EXACT_F32_LIMIT = 2**24


@libentry()
@triton.jit(do_not_specialize=["num_tokens"])
def _write_hash_cache_kernel(
    input_ids,
    token_map,
    dead_mask,
    slot_mapping,
    cache,
    num_tokens,
    input_stride,
    mask_stride,
    slot_stride,
    BLOCK_SIZE: tl.constexpr,
    dead_id,
):
    token_idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    slot = tl.load(slot_mapping + token_idx * slot_stride, token_idx < num_tokens, other=-1).to(tl.int64)
    # Scalar pipe cost is dominated by the scatter handshake, so the row mask is
    # the one place where a narrower compare pays: float32 vector compares
    # replace the int64 comparisons and measure ~6% end to end on 910B3.
    valid = (token_idx.to(tl.float32) < num_tokens.to(tl.float32)) & (slot.to(tl.float32) >= 0.0)
    token = tl.load(input_ids + token_idx * input_stride, valid, other=0)
    value = tl.load(token_map + token, valid, other=0)
    dead = tl.load(dead_mask + token_idx * mask_stride, valid, other=False)
    value = tl.where(dead, dead_id, value)
    tl.store(cache + slot, value, valid)


@libentry()
@triton.jit(do_not_specialize=["num_tokens"])
def _write_hash_cache_kernel_i64(
    input_ids,
    token_map,
    dead_mask,
    slot_mapping,
    cache,
    num_tokens,
    input_stride,
    mask_stride,
    slot_stride,
    BLOCK_SIZE: tl.constexpr,
    dead_id,
):
    token_idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    slot = tl.load(slot_mapping + token_idx * slot_stride, token_idx < num_tokens, other=-1).to(tl.int64)
    valid = (token_idx < num_tokens) & (slot >= 0)
    token = tl.load(input_ids + token_idx * input_stride, valid, other=0)
    value = tl.load(token_map + token, valid, other=0)
    dead = tl.load(dead_mask + token_idx * mask_stride, valid, other=False)
    value = tl.where(dead, dead_id, value)
    tl.store(cache + slot, value, valid)


def write_hash_cache_infer_impl(
    input_ids: torch.Tensor,
    token_map: torch.Tensor,
    dead_mask: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache: torch.Tensor,
    dead_id: int,
):
    num_tokens = input_ids.shape[0]
    if num_tokens == 0:
        return
    # Both operands must be exactly representable in float32; otherwise the
    # rounded compare would silently drop rows at the 2**24 boundary.
    if cache.numel() < _EXACT_F32_LIMIT and num_tokens < _EXACT_F32_LIMIT:
        kern = _write_hash_cache_kernel
    else:
        kern = _write_hash_cache_kernel_i64
    kern[(triton.cdiv(num_tokens, BLOCK_SIZE),)](
        input_ids,
        token_map,
        dead_mask,
        slot_mapping,
        cache,
        num_tokens,
        input_ids.stride(0),
        dead_mask.stride(0),
        slot_mapping.stride(0),
        BLOCK_SIZE,
        dead_id,
    )


@torch.library.custom_op("mojo_npu_triton_a2::write_hash_cache_fwd", mutates_args=("cache",))
def write_hash_cache_fwd(
    input_ids: torch.Tensor,
    token_map: torch.Tensor,
    dead_mask: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache: torch.Tensor,
    dead_id: int,
) -> None:
    write_hash_cache_infer_impl(input_ids, token_map, dead_mask, slot_mapping, cache, dead_id)


@write_hash_cache_fwd.register_fake
def _write_hash_cache_fake(input_ids, token_map, dead_mask, slot_mapping, cache, dead_id):
    return None
