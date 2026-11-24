"""rope_quant_insert performance cases (fp8 / mxfp8 / plain records, production shapes)."""

import pytest
import torch

from mojo_opset import functions

MAX_POS = 4096
VARIANTS = [("fp8", 584), ("mxfp8", 528), ("plain_bf16", 512)]
CASES = [
    ("decode_256_cr2", 256, 2),
    ("mid_2048_cr2", 2048, 2),
    ("prefill_4096_cr1", 4096, 1),
    # Non-64-aligned token counts: exercise the masked tail of the RPP unroll
    # and the partial-group fallback of the contiguous-run path.
    ("mid_1023_cr2", 1023, 2),
    ("decode_255_cr2", 255, 2),
]
# (case, num_tokens, compress_ratio): the bf16 record only, beyond the shared shapes: the
# largest prefill chunk, a compress_ratio 1 prefill, a small decode batch and two more
# non-64-aligned token counts.
PLAIN_CASES = [
    ("prefill_8192_cr2", 8192, 2),
    ("mid_2048_cr1", 2048, 1),
    ("decode_64_cr1", 64, 1),
    ("mid_4095_cr2", 4095, 2),
    ("decode_127_cr1", 127, 1),
]


def _inputs(variant, record, num_tokens, compress_ratio, device, block=64, seed=0, contiguous=False):
    torch.manual_seed(seed)
    max_pos = max(MAX_POS, num_tokens) if contiguous else MAX_POS
    latent = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
    if contiguous:
        # Production prefill walks tokens in position order over consecutive
        # slots, the shape the 2D group fast path is built for.
        if compress_ratio != 1:
            raise ValueError("contiguous inputs need compress_ratio == 1")
        positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    else:
        positions = torch.randint(0, MAX_POS, (num_tokens,), dtype=torch.int64, device=device)
        positions[0::3] = (positions[0::3] // compress_ratio) * compress_ratio
        positions[1::3] = (positions[1::3] // compress_ratio) * compress_ratio + compress_ratio - 1
    angles = torch.randn(max_pos, 32, dtype=torch.float32, device=device)
    cos_sin = torch.cat((angles.cos(), angles.sin()), -1)
    if contiguous:
        slots = torch.arange(num_tokens, dtype=torch.int64, device=device)
    else:
        # Slots must stay inside the cache: the page count rounds `2 * num_tokens` down to
        # whole pages, so the draw range is capped at `pages * block`.
        capacity = (num_tokens * 2 // block + 1) * block
        slots = torch.randperm(min(num_tokens * 2 + block, capacity), device=device)[:num_tokens].to(torch.int64)
    if record != 512:
        page_elems = ((block * record + 511) // 512) * 512
        backing = torch.randint(0, 256, (num_tokens * 2 // block + 1, page_elems), dtype=torch.uint8, device=device)
    else:
        page_elems = block * record
        dtype = torch.bfloat16
        backing = torch.randint(
            0, 256, ((num_tokens * 2 // block + 1) * page_elems * dtype.itemsize,),
            dtype=torch.uint8, device=device,
        ).view(dtype).view(num_tokens * 2 // block + 1, page_elems)
    cache = backing.as_strided(
        (backing.shape[0], block, record), (backing.shape[1], record, 1)
    )
    return latent, positions, cos_sin, cache, slots


def _continuation_flags(slots, positions, compress_ratio):
    """``slot_contig[t] = 1`` where token t is a group tail whose slot and position
    continue the previous token's: the flag the producer hands down in production."""
    prev = torch.cat((torch.full((1,), -2, dtype=slots.dtype, device=slots.device), slots[:-1]))
    prev_pos = torch.cat((torch.tensor([-2], device=positions.device), positions[:-1]))
    tail = (positions + 1) % compress_ratio == 0
    return ((slots >= 0) & (slots == prev + 1) & (positions == prev_pos + 1) & tail).to(torch.uint8)


def _bench(benchmark, perf_environment, variant, record, num_tokens, compress_ratio, case, contiguous=False):
    _, device, target, implementation = perf_environment
    if str(target).startswith("npu.a2") and variant != "plain_bf16":
        pytest.skip("910B (A2) has no FP8")
    latent, positions, cos_sin, cache, slots = _inputs(
        variant, record, num_tokens, compress_ratio, device, contiguous=contiguous
    )
    # In production the producer (``get_compressed_slot_mapping``) hands the flags
    # down with the slot mapping. Supplying them measures the group path itself;
    # the scattered cases derive them on the host and pay for that instead.
    flags = _continuation_flags(slots, positions, compress_ratio) if contiguous else None

    def factory():
        return lambda: functions.rope_quant_insert(
            latent, positions, cos_sin, cache, slots, compress_ratio, slot_contig=flags,
            implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="rope_quant_insert",
        case=case,
        variant=variant,
        tokens=num_tokens,
        compress_ratio=compress_ratio,
        dtype="uint8" if record != 512 else "bfloat16",
        phase="forward",
    )


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.parametrize("case,num_tokens,compress_ratio", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("variant,record", VARIANTS, ids=[v[0] for v in VARIANTS])
def test_rope_quant_insert(benchmark, perf_environment, variant, record, num_tokens, compress_ratio, case):
    _bench(benchmark, perf_environment, variant, record, num_tokens, compress_ratio, case)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.parametrize("case,num_tokens,compress_ratio", PLAIN_CASES, ids=[c[0] for c in PLAIN_CASES])
def test_rope_quant_insert_plain(benchmark, perf_environment, case, num_tokens, compress_ratio):
    _bench(benchmark, perf_environment, "plain_bf16", 512, num_tokens, compress_ratio, case)


# Production prefill fills one compressed block at a time: slots and positions
# both advance by one per token (compress_ratio 1), so the whole batch is written
# by the 2D group fast path instead of the per-token fallback of the scattered
# cases above.
CONTIG_CASES = [
    ("plain_bf16", "prefill_4096_cr1_contig", 4096, 1),
    ("plain_bf16", "prefill_8192_cr1_contig", 8192, 1),
    ("fp8", "prefill_4096_cr1_contig", 4096, 1),
]


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.parametrize(
    "variant,case,num_tokens,compress_ratio", CONTIG_CASES, ids=[f"{c[0]}-{c[1]}" for c in CONTIG_CASES]
)
def test_rope_quant_insert_contiguous(benchmark, perf_environment, variant, case, num_tokens, compress_ratio):
    _bench(benchmark, perf_environment, variant, dict(VARIANTS)[variant], num_tokens, compress_ratio, case,
           contiguous=True)
