import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import libentry

# Cache value for tokens that take no part in an n-gram (image spans).
DEAD_ID = -1

# Tokens per program. Tuned on 950PR: the vLLM launch site used 256, but the
# AIV vector pipe saturates there and the per-program fixed cost dominates for
# small chunks, so 1024 measures 1.16~1.65x faster across the 48k~1m ladder.
BLOCK_SIZE = 1024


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
    _write_hash_cache_kernel[(triton.cdiv(num_tokens, BLOCK_SIZE),)](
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


@torch.library.custom_op("mojo_npu_triton_a5::write_hash_cache_fwd", mutates_args=("cache",))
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
