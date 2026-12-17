"""Performance cases for functions.compute_global_topk_indices_and_lens.

Each case is the full block-table lookup plus valid-entry counting in one kernel:
it reads ``topk_indices`` once and writes ``global_topk_indices`` once, so the
resident traffic is ``8 * T * K`` bytes (int32 in, int32 out). Shapes are sized
to 112-120 MiB so the working set sits past L2 and the steady state comes from
HBM, split into small / medium / large tiers with two generalization widths.

``topk`` is 512, 896, 1024, 1536, 2048, or 4096. A5 steps by 512, 1024, 2048,
or 4096, and A2 steps by 128, 256, 512, or 1024. These cases use page sizes 64
and 128, which do not change the index byte count. Each case also carries its
own request count and block-table width, so the table load is not a fixed
``4 x 32`` shape.
"""

import pytest
import torch

from mojo_opset import functions

# (num_tokens, topk, block_size, num_reqs, max_blocks). Locals stay valid so the
# block-table load is live; padding and -1 stay in the accuracy tests. Index
# traffic is 8 * T * K bytes. Physical block ids stay in [0, 4096).
SMALL_CASES = [
    (14336, 1024, 64, 16, 64),   # 112 MiB, table 1024
    (7168, 2048, 64, 16, 128),   # 112 MiB, table 2048
    (28672, 512, 64, 32, 64),    # 112 MiB, table 2048
]
MEDIUM_CASES = [
    (14848, 1024, 64, 32, 128),  # 116 MiB, table 4096
    (7424, 2048, 64, 32, 128),   # 116 MiB, table 4096
    (7424, 2048, 128, 32, 128),  # same table, the other page size
]
LARGE_CASES = [
    (15360, 1024, 64, 64, 64),   # 120 MiB, table 4096
    (7680, 2048, 64, 48, 64),    # 120 MiB, 3072 elems, span 4096
    (3840, 4096, 64, 24, 128),   # 120 MiB, 3072 elems, span 4096
]
GENERAL_CASES = [
    (16383, 896, 64, 32, 96),    # 2^14 - 1 tokens, 3072 elems, span 4096
    (10240, 1536, 64, 48, 80),   # non-power-of-two width, 3840 elems, span 4096
]

ALL_CASES = SMALL_CASES + MEDIUM_CASES + LARGE_CASES + GENERAL_CASES


def _case_id(num_tokens, topk, block_size, num_reqs, max_blocks):
    return f"T{num_tokens}-K{topk}-BS{block_size}-R{num_reqs}-MB{max_blocks}"


def _make(num_tokens, topk, block_size, num_reqs, max_blocks, device):
    """All-valid locals and no padding, so the block-table load stays live."""
    generator = torch.Generator()
    generator.manual_seed(42)
    span = max_blocks * block_size
    topk_indices = torch.randint(
        0, span, (num_tokens, topk), generator=generator, dtype=torch.int32
    ).to(device)
    token_to_req = torch.randint(
        0, num_reqs, (num_tokens,), generator=generator, dtype=torch.int32
    ).to(device)
    block_table = torch.randint(
        0, 4096, (num_reqs, max_blocks), generator=generator, dtype=torch.int32
    ).to(device)
    is_valid = torch.ones(num_tokens, dtype=torch.bool, device=device)
    # Order matches the public signature so ``*args`` cannot shift the scalars.
    return topk_indices, token_to_req, block_table, block_size, is_valid


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.parametrize(
    "num_tokens,topk,block_size,num_reqs,max_blocks",
    ALL_CASES,
    ids=[_case_id(*case) for case in ALL_CASES],
)
@pytest.mark.parametrize("phase", ["forward"])
def test_compute_global_topk_indices_and_lens(
    benchmark, perf_environment, num_tokens, topk, block_size, num_reqs, max_blocks, phase
):
    _, device, _, implementation = perf_environment

    def factory():
        args = _make(num_tokens, topk, block_size, num_reqs, max_blocks, device)
        return lambda: functions.compute_global_topk_indices_and_lens(
            *args, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="compute_global_topk_indices_and_lens",
        num_tokens=num_tokens,
        topk=topk,
        block_size=block_size,
        num_reqs=num_reqs,
        max_blocks=max_blocks,
        dtype="int32",
        phase=phase,
    )
