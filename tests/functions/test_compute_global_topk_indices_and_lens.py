"""Tests for functions.compute_global_topk_indices_and_lens.

Integer routing requires exact equality with the CPU int64 reference. Shapes
stay inside section 4: tile edges from 512 through 4096, an empty token axis
and an empty K, a non-contiguous row view, and page-size boundaries. Token
counts include the original 56-token boundary. The kernel step is chosen by
autotune and is not fixed at 1024.
Table shapes rotate through products under, on, and above 4096 instead of a
full cross of K, tokens, and page size. Four input patterns stand in for the
integer distributions: all valid, all invalid, all padding, and mixed.
"""

import pytest
import torch

from mojo_opset import functions
from mojo_opset import preload
from tests._checks import assert_close
from tests._compile import compile_fullgraph

# 1024 is a K width from the original precision matrix, not the step the
# current kernel is required to use. 56 is the token-count boundary taken from
# that matrix, not a core count read off the current device.
TRITON_BLOCK_SIZE = 1024
VECTOR_CORES = 56

# (num_reqs, max_blocks). Products sit under 4096, on 4096, and above it:
# 4097 elements round up to span 8192 and take the per-row path.
_TABLE_SHAPES = [
    (1, 1),
    (2, 3),
    (4, 16),
    (8, 32),
    (16, 64),
    (24, 128),
    (32, 128),
    (48, 80),
    (33, 125),
    (64, 96),
    (7, 13),
    (12, 40),
]

# K samples the 1024-wide tile: a single column, the masked tail, a full tile,
# one element into the next tile, and the two-tile indexer width.
_TILE_BOUNDARY_K = [1, 1023, 1024, 1025, 2048]
_TOKEN_GRID = [1, VECTOR_CORES, VECTOR_CORES + 1, 127, 128]

# Powers of two and one less than a power of two, plus the 1024-column tile
# edges. ``topk`` and ``block_size`` are constexpr, so each distinct pair is a
# separate compile; ``num_tokens`` only changes the grid.
TOPK_SWEEP = [
    0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64,
    127, 128, 255, 256, 511, 512, 513,
    1023, 1024, 1025, 1536, 2047, 2048, 2049,
    3071, 3072, 4095, 4096,
]
TOKEN_SWEEP = [
    0, 1, 2, 3, 7, 8, 15, 16, 31, 32,
    VECTOR_CORES, VECTOR_CORES + 1,
    63, 64, 127, 128, 255, 256, 511, 512,
    1023, 1024, 4096,
]
BLOCK_SIZE_SWEEP = [1, 7, 32, 64, 96, 128, 256]


def _table_shape(index):
    return _TABLE_SHAPES[index % len(_TABLE_SHAPES)]


def _shaped(values):
    return [(value, *_table_shape(i)) for i, value in enumerate(values)]


def _shape_id(n, num_reqs, max_blocks):
    return f"{n}-R{num_reqs}-MB{max_blocks}"


def _pattern(seed):
    """Rotate the four data patterns the kernel actually branches on."""
    kind = seed % 4
    if kind == 0:
        return 1.0, 0.0
    if kind == 1:
        return 0.0, 0.0
    if kind == 2:
        return 1.0, 1.0
    return 0.6, 0.25


_TILE_BOUNDARY_CASES = _shaped(_TILE_BOUNDARY_K)
_TOKEN_GRID_CASES = _shaped(_TOKEN_GRID)
_TOPK_CASES = _shaped(TOPK_SWEEP)
_TOKEN_CASES = _shaped(TOKEN_SWEEP)
_BLOCK_CASES = _shaped(BLOCK_SIZE_SWEEP)
# Offset from ``_BLOCK_CASES`` so this sweep does not repeat the same tables.
_EDGE_CASES = [(block_size, *_table_shape(i + 5)) for i, block_size in enumerate(BLOCK_SIZE_SWEEP)]


def make_inputs(
    num_tokens,
    topk,
    num_reqs,
    block_size,
    max_blocks,
    seed,
    *,
    valid_ratio=0.7,
    pad_ratio=0.15,
):
    """Build a legal int32 case on CPU.

    Local indices stay inside ``[0, max_blocks * block_size)`` before masking, so
    ``local // block_size`` always addresses a real block-table column. Physical
    block ids stay small enough that ``block_id * block_size`` fits in int32.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    span = max(1, max_blocks * block_size)
    local = torch.randint(0, span, (num_tokens, topk), generator=generator, dtype=torch.int32)
    if num_tokens > 0 and topk > 0 and valid_ratio <= 0.0:
        local.fill_(-1)
    elif num_tokens > 0 and topk > 0 and valid_ratio < 1.0:
        local = local.masked_fill(torch.rand(num_tokens, topk, generator=generator) > valid_ratio, -1)
    req = torch.randint(0, num_reqs, (num_tokens,), generator=generator, dtype=torch.int32)
    is_valid = torch.rand(num_tokens, generator=generator) >= pad_ratio
    table = torch.randint(0, 4096, (num_reqs, max_blocks), generator=generator, dtype=torch.int32)
    return local, req, table, is_valid


def reference(topk_indices, token_to_req, block_table, block_size, is_valid_token):
    """CPU int64 golden of the block-table lookup, narrowed back to int32."""
    local = topk_indices.to(torch.int64)
    req = token_to_req.to(torch.int64)
    table = block_table.to(torch.int64)
    valid_token = is_valid_token.to(torch.bool)

    valid = local >= 0
    blocks = torch.div(local, block_size, rounding_mode="floor")
    safe = torch.where(valid, blocks, torch.zeros_like(blocks))
    gathered = table[req.unsqueeze(-1), safe]
    slots = gathered * block_size + torch.remainder(local, block_size)
    slots = torch.where(valid, slots, torch.full_like(gathered, -1))

    counted = valid.sum(dim=-1)
    lens = torch.where(valid_token, counted, torch.zeros_like(counted))
    return slots.to(torch.int32), lens.to(torch.int32)


def check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid):
    """Exact match: this operator moves integer slot ids, so both outputs are bitwise."""
    implementation, _, device = accuracy_backend
    expected_slots, expected_lens = reference(topk_indices, token_to_req, block_table, block_size, is_valid)

    actual_slots, actual_lens = functions.compute_global_topk_indices_and_lens(
        topk_indices.to(device),
        token_to_req.to(device),
        block_table.to(device),
        block_size,
        is_valid.to(device),
        implementation=implementation,
    )

    assert actual_slots.dtype == torch.int32
    assert actual_lens.dtype == torch.int32
    assert actual_slots.device.type == device
    assert actual_lens.device.type == device
    assert_close(actual_slots, expected_slots, rtol=0, atol=0, name="global_topk_indices")
    assert_close(actual_lens, expected_lens, rtol=0, atol=0, name="topk_lens")

    counted = (topk_indices >= 0).sum(dim=-1).to(torch.int32)
    counted = torch.where(is_valid.to(torch.bool), counted, torch.zeros_like(counted))
    assert_close(actual_lens, counted, rtol=0, atol=0, name="topk_lens_count")
    return actual_slots, actual_lens


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_hand_checked_mapping(accuracy_backend):
    """One request boundary, one block boundary, and one padding token."""
    block_size = 64
    block_table = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32)
    topk_indices = torch.tensor([[0, 63, 64, -1], [65, -1, 1, 128]], dtype=torch.int32)
    token_to_req = torch.tensor([0, 1], dtype=torch.int32)
    is_valid = torch.tensor([True, False])

    expected_slots = torch.tensor([[640, 703, 704, -1], [1345, -1, 1281, 1408]], dtype=torch.int32)
    expected_lens = torch.tensor([3, 0], dtype=torch.int32)
    reference_slots, reference_lens = reference(topk_indices, token_to_req, block_table, block_size, is_valid)
    assert_close(reference_slots, expected_slots, rtol=0, atol=0, name="reference_slots")
    assert_close(reference_lens, expected_lens, rtol=0, atol=0, name="reference_lens")
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_dtype_contract_is_int32(accuracy_backend):
    """Indices and lengths are int32. The upstream score is not an input."""
    topk_indices, token_to_req, block_table, is_valid = make_inputs(4, 8, 2, 64, 4, 0)
    assert topk_indices.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert block_table.dtype == torch.int32
    assert is_valid.dtype == torch.bool
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.parametrize(
    "topk,num_reqs,max_blocks",
    _TILE_BOUNDARY_CASES,
    ids=[_shape_id(*case) for case in _TILE_BOUNDARY_CASES],
)
@pytest.mark.accuracy
def test_topk_tile_boundary(accuracy_backend, topk, num_reqs, max_blocks):
    """K is 1, the 1024 tail, a full 1024 columns, one column past it, and 2048."""
    topk_indices, token_to_req, block_table, is_valid = make_inputs(
        7, topk, num_reqs, 64, max_blocks, 1000 + topk
    )
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.parametrize(
    "num_tokens,num_reqs,max_blocks",
    _TOKEN_GRID_CASES,
    ids=[_shape_id(*case) for case in _TOKEN_GRID_CASES],
)
@pytest.mark.accuracy
def test_token_grid(accuracy_backend, num_tokens, num_reqs, max_blocks):
    """One token, the 56-token boundary, one past it, and the 128-token edge."""
    topk_indices, token_to_req, block_table, is_valid = make_inputs(
        num_tokens, TRITON_BLOCK_SIZE, num_reqs, 64, max_blocks, 2000 + num_tokens
    )
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_block_size_128(accuracy_backend):
    topk_indices, token_to_req, block_table, is_valid = make_inputs(9, 130, 2, 128, 4, 3)
    check(accuracy_backend, topk_indices, token_to_req, block_table, 128, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_all_invalid_indices(accuracy_backend):
    topk_indices, token_to_req, block_table, is_valid = make_inputs(
        5, 16, 2, 64, 4, 4, valid_ratio=0.0, pad_ratio=0.0
    )
    assert bool((topk_indices == -1).all())
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_padding_tokens_zero_length_only(accuracy_backend):
    """A padding token keeps translated slots and stores length 0."""
    topk_indices, token_to_req, block_table, _ = make_inputs(
        6, 32, 2, 64, 4, 5, valid_ratio=1.0, pad_ratio=0.0
    )
    is_valid = torch.zeros(6, dtype=torch.bool)
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_row_stride_not_contiguous(accuracy_backend):
    """``stride(0)`` is honored. The last dimension stays contiguous."""
    num_tokens, topk = 4, 16
    index_buffer = torch.randint(0, 256, (num_tokens * 2, topk), dtype=torch.int32)
    index_buffer[::2, 0] = -1
    topk_indices = index_buffer[::2]
    token_to_req = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    table_buffer = torch.randint(1, 100, (4, 8), dtype=torch.int32)
    block_table = table_buffer[::2]
    assert not topk_indices.is_contiguous() and not block_table.is_contiguous()
    assert topk_indices.stride(-1) == 1 and block_table.stride(-1) == 1
    is_valid = torch.tensor([True, True, False, True])
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_empty_tokens(accuracy_backend):
    topk_indices, token_to_req, block_table, is_valid = make_inputs(0, 8, 1, 64, 2, 6)
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_zero_topk(accuracy_backend):
    topk_indices, token_to_req, block_table, is_valid = make_inputs(4, 0, 2, 64, 2, 7, pad_ratio=0.0)
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.parametrize(
    "topk,num_reqs,max_blocks",
    _TOPK_CASES,
    ids=[_shape_id(*case) for case in _TOPK_CASES],
)
@pytest.mark.accuracy
def test_topk_width_sweep(accuracy_backend, topk, num_reqs, max_blocks):
    """K walks 2^k, 2^k-1, and every 1024-tile boundary up to four tiles."""
    valid_ratio, pad_ratio = _pattern(4000 + topk)
    topk_indices, token_to_req, block_table, is_valid = make_inputs(
        5,
        topk,
        num_reqs,
        64,
        max_blocks,
        4000 + topk,
        valid_ratio=valid_ratio,
        pad_ratio=pad_ratio,
    )
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.parametrize(
    "num_tokens,num_reqs,max_blocks",
    _TOKEN_CASES,
    ids=[_shape_id(*case) for case in _TOKEN_CASES],
)
@pytest.mark.accuracy
def test_token_count_sweep(accuracy_backend, num_tokens, num_reqs, max_blocks):
    """Token counts cover empty, the 56-token boundary, and 4096."""
    valid_ratio, pad_ratio = _pattern(5000 + num_tokens)
    topk_indices, token_to_req, block_table, is_valid = make_inputs(
        num_tokens,
        2048,
        num_reqs,
        64,
        max_blocks,
        5000 + num_tokens,
        valid_ratio=valid_ratio,
        pad_ratio=pad_ratio,
    )
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.parametrize(
    "block_size,num_reqs,max_blocks",
    _BLOCK_CASES,
    ids=[_shape_id(*case) for case in _BLOCK_CASES],
)
@pytest.mark.accuracy
def test_block_size_sweep(accuracy_backend, block_size, num_reqs, max_blocks):
    """Page size covers 1, a non-power-of-two, and the usual powers of two."""
    valid_ratio, pad_ratio = _pattern(6000 + block_size)
    topk_indices, token_to_req, block_table, is_valid = make_inputs(
        6,
        64,
        num_reqs,
        block_size,
        max_blocks,
        6000 + block_size,
        valid_ratio=valid_ratio,
        pad_ratio=pad_ratio,
    )
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.parametrize(
    "block_size,num_reqs,max_blocks",
    _EDGE_CASES,
    ids=[_shape_id(*case) for case in _EDGE_CASES],
)
@pytest.mark.accuracy
def test_local_range_edges(accuracy_backend, block_size, num_reqs, max_blocks):
    """First slot, last slot of a page, last legal local index, and sentinels.

    The second token is padding: slots are still written, length is 0.
    At least two requests and two columns, so page 1 and the padding token exist.
    """
    num_reqs = max(num_reqs, 2)
    max_blocks = max(max_blocks, 2)
    last = max_blocks * block_size - 1
    columns = [0, block_size - 1, block_size, last, -1, -2]
    topk_indices = torch.tensor([columns, columns], dtype=torch.int32)
    token_to_req = torch.tensor([0, 1], dtype=torch.int32)
    generator = torch.Generator()
    generator.manual_seed(block_size)
    block_table = torch.randint(0, 4096, (num_reqs, max_blocks), generator=generator, dtype=torch.int32)
    block_table[0, 0] = 0
    is_valid = torch.tensor([True, False])
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)


# Slots for local indices [block_size - 1, block_size, block_size + 1] on
# block table [[10, 20]]. 41, 47 and 97 are the page sizes whose exact
# boundary previously selected page 0. 64 is the power-of-two page that
# already returned page 1.
_PAGE_BOUNDARY_SLOTS = [
    (64, (703, 1280, 1281)),
    (41, (450, 820, 821)),
    (47, (516, 940, 941)),
    (97, (1066, 1940, 1941)),
]


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.parametrize(
    "block_size,boundary_slots",
    _PAGE_BOUNDARY_SLOTS,
    ids=[str(block_size) for block_size, _ in _PAGE_BOUNDARY_SLOTS],
)
@pytest.mark.accuracy
def test_page_boundary_selects_next_page(accuracy_backend, block_size, boundary_slots):
    """A local index equal to the page size is the first slot of page 1.

    The operator accepts any positive page size. On block table ``[[10, 20]]``,
    the row holds ``block_size - 1``, ``block_size`` and ``block_size + 1``.
    Page sizes 41, 47 and 97 previously returned page 0 at the exact boundary
    (slots 451, 517 and 1067). The correct boundary slots are 820, 940 and 1940.
    """
    block_table = torch.tensor([[10, 20]], dtype=torch.int32)
    topk_indices = torch.tensor(
        [[block_size - 1, block_size, block_size + 1]],
        dtype=torch.int32,
    )
    token_to_req = torch.tensor([0], dtype=torch.int32)
    is_valid = torch.tensor([True])
    expected_slots = torch.tensor([boundary_slots], dtype=torch.int32)
    expected_lens = torch.tensor([3], dtype=torch.int32)
    reference_slots, reference_lens = reference(topk_indices, token_to_req, block_table, block_size, is_valid)
    assert_close(reference_slots, expected_slots, rtol=0, atol=0, name="reference_slots")
    assert_close(reference_lens, expected_lens, rtol=0, atol=0, name="reference_lens")
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_duplicate_local_indices_count_twice(accuracy_backend):
    """The same local index twice is two valid entries, not one."""
    block_size = 64
    block_table = torch.tensor([[10]], dtype=torch.int32)
    topk_indices = torch.tensor([[0, 0, -1, 5]], dtype=torch.int32)
    token_to_req = torch.tensor([0], dtype=torch.int32)
    is_valid = torch.tensor([True])
    expected_slots = torch.tensor([[640, 640, -1, 645]], dtype=torch.int32)
    expected_lens = torch.tensor([3], dtype=torch.int32)
    reference_slots, reference_lens = reference(topk_indices, token_to_req, block_table, block_size, is_valid)
    assert_close(reference_slots, expected_slots, rtol=0, atol=0, name="reference_slots")
    assert_close(reference_lens, expected_lens, rtol=0, atol=0, name="reference_lens")
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_negative_sentinels_all_become_minus_one(accuracy_backend):
    """Invalid means ``< 0``, not only the usual ``-1`` placeholder."""
    block_size = 64
    block_table = torch.tensor([[2, 3]], dtype=torch.int32)
    topk_indices = torch.tensor([[-1, -2, -100000, 0, 64]], dtype=torch.int32)
    token_to_req = torch.tensor([0], dtype=torch.int32)
    is_valid = torch.tensor([True])
    expected_slots = torch.tensor([[-1, -1, -1, 128, 192]], dtype=torch.int32)
    expected_lens = torch.tensor([2], dtype=torch.int32)
    reference_slots, reference_lens = reference(topk_indices, token_to_req, block_table, block_size, is_valid)
    assert_close(reference_slots, expected_slots, rtol=0, atol=0, name="reference_slots")
    assert_close(reference_lens, expected_lens, rtol=0, atol=0, name="reference_lens")
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_one_request_per_token(accuracy_backend):
    """Each token reads a different block-table row, so a wrong req is visible."""
    block_size = 64
    num_tokens = 5
    block_table = torch.arange(10, 10 + num_tokens, dtype=torch.int32).unsqueeze(1)
    topk_indices = torch.zeros(num_tokens, 4, dtype=torch.int32)
    topk_indices[:, 1] = 63
    topk_indices[:, 2] = -1
    topk_indices[:, 3] = 1
    token_to_req = torch.arange(num_tokens, dtype=torch.int32)
    is_valid = torch.tensor([True, True, False, True, True])
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_all_tokens_share_one_request(accuracy_backend):
    block_size = 64
    topk_indices, _, block_table, is_valid = make_inputs(
        8, 32, 1, block_size, 4, 11, valid_ratio=0.5, pad_ratio=0.25
    )
    token_to_req = torch.zeros(8, dtype=torch.int32)
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_padding_does_not_change_slots(accuracy_backend):
    """Clearing ``is_valid_token`` zeros the length and leaves the slots."""
    implementation, _, device = accuracy_backend
    block_size = 64
    topk_indices, token_to_req, block_table, is_valid = make_inputs(
        4, 32, 2, block_size, 4, 12, valid_ratio=0.8, pad_ratio=0.0
    )
    assert bool(is_valid.all())

    def run(valid):
        return functions.compute_global_topk_indices_and_lens(
            topk_indices.to(device),
            token_to_req.to(device),
            block_table.to(device),
            block_size,
            valid.to(device),
            implementation=implementation,
        )

    slots, lens = run(is_valid)
    padded = torch.zeros_like(is_valid)
    slots_padded, lens_padded = run(padded)
    assert_close(slots_padded, slots, rtol=0, atol=0, name="slots_unchanged")
    assert int(lens_padded.sum().item()) == 0
    assert lens.shape == lens_padded.shape
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, padded)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_count_splits_across_tiles(accuracy_backend):
    """Entries before and after column 1024 both count.

    The second row is valid only past column 1024. The third row is padding,
    so its length is 0. The result does not depend on the autotune step.
    """
    block_size = 64
    topk = 2048
    block_table = torch.tensor([[3, 4, 5]], dtype=torch.int32)
    topk_indices = torch.full((3, topk), -1, dtype=torch.int32)
    topk_indices[0, :1024] = 0
    topk_indices[1, 1024:] = 65
    topk_indices[2, 2047] = 127
    token_to_req = torch.zeros(3, dtype=torch.int32)
    is_valid = torch.tensor([True, True, False])
    _, lens = check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)
    assert_close(lens, torch.tensor([1024, 1024, 0], dtype=torch.int32), rtol=0, atol=0, name="tile_lens")


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_masked_tail_is_not_counted(accuracy_backend):
    """Columns past K are loaded as -1 and must not add to the length."""
    block_size = 64
    topk = 1025
    block_table = torch.tensor([[3, 4]], dtype=torch.int32)
    topk_indices = torch.full((2, topk), -1, dtype=torch.int32)
    topk_indices[0, 1024] = 70
    topk_indices[1, :1024] = 0
    token_to_req = torch.zeros(2, dtype=torch.int32)
    is_valid = torch.tensor([True, True])
    _, lens = check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)
    assert_close(lens, torch.tensor([1, 1024], dtype=torch.int32), rtol=0, atol=0, name="tail_lens")


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_three_and_four_tiles(accuracy_backend):
    """K=3072 and K=4096 count a live prefix and the last column.

    Autotune may step by 512, 1024, 2048, or 4096, so the loop count is not fixed.
    """
    block_size = 64
    for topk, live in ((3072, 1024), (4096, 2048)):
        topk_indices = torch.full((2, topk), -1, dtype=torch.int32)
        topk_indices[0, :live] = 1
        topk_indices[1, topk - 1] = 10
        token_to_req = torch.tensor([0, 1], dtype=torch.int32)
        block_table = torch.tensor([[8], [9]], dtype=torch.int32)
        is_valid = torch.tensor([True, True])
        check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_large_physical_block_id(accuracy_backend):
    """``block_id * block_size`` still fits in int32, but is far from zero.

    1000003 stays inside the fp32 exact-integer range used by the gather.
    """
    block_size = 64
    block_id = 1_000_003
    block_table = torch.tensor([[block_id, block_id + 1]], dtype=torch.int32)
    topk_indices = torch.tensor([[0, 63, 64, -1]], dtype=torch.int32)
    token_to_req = torch.tensor([0], dtype=torch.int32)
    is_valid = torch.tensor([True])
    expected_slots = torch.tensor(
        [[block_id * 64, block_id * 64 + 63, (block_id + 1) * 64, -1]],
        dtype=torch.int32,
    )
    reference_slots, _ = reference(topk_indices, token_to_req, block_table, block_size, is_valid)
    assert_close(reference_slots, expected_slots, rtol=0, atol=0, name="reference_slots")
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_empty_tokens_and_empty_topk(accuracy_backend):
    topk_indices, token_to_req, block_table, is_valid = make_inputs(0, 0, 1, 64, 1, 13)
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_single_column_block_table(accuracy_backend):
    """Every valid local index stays inside the one page."""
    block_size = 64
    topk_indices, token_to_req, block_table, is_valid = make_inputs(
        7, 15, 3, block_size, 1, 14, valid_ratio=0.7, pad_ratio=0.2
    )
    assert block_table.shape[1] == 1
    assert int(topk_indices[topk_indices >= 0].max().item()) < block_size
    check(accuracy_backend, topk_indices, token_to_req, block_table, block_size, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_grid_and_tile_tail_together(accuracy_backend):
    """One token past the 56-token boundary, and one column past a full 1024 tile."""
    topk_indices, token_to_req, block_table, is_valid = make_inputs(
        VECTOR_CORES + 1,
        TRITON_BLOCK_SIZE + 1,
        4,
        64,
        8,
        15,
        valid_ratio=0.5,
        pad_ratio=0.5,
    )
    check(accuracy_backend, topk_indices, token_to_req, block_table, 64, is_valid)


@pytest.mark.api("functions.compute_global_topk_indices_and_lens")
@pytest.mark.accuracy
def test_custom_op_supports_compile(accuracy_backend):
    """The registered custom op keeps schema/fake metadata and graph capture."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu."):
        pytest.skip("NPU Triton custom-op compile contract")
    preload("compute_global_topk_indices_and_lens", implementation="triton", target=target)
    ops = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    topk_indices = torch.zeros(5, 7, dtype=torch.int32, device=device)
    token_to_req = torch.zeros(5, dtype=torch.int32, device=device)
    block_table = torch.zeros(2, 4, dtype=torch.int32, device=device)
    is_valid = torch.ones(5, dtype=torch.bool, device=device)
    args = (topk_indices, token_to_req, block_table, 64, is_valid)
    torch.library.opcheck(
        ops.compute_global_topk_indices_and_lens.default,
        args,
        test_utils=("test_schema", "test_faketensor"),
    )

    def run(topk_indices, token_to_req, block_table, is_valid):
        return functions.compute_global_topk_indices_and_lens(
            topk_indices,
            token_to_req,
            block_table,
            64,
            is_valid,
            implementation="triton",
        )

    try:
        eager = tuple(tensor.clone() for tensor in run(*args[:3], args[4]))
        compiled = compile_fullgraph(run)
        actual = compiled(*args[:3], args[4])
        assert_close(actual, eager, rtol=0, atol=0)
    finally:
        torch._dynamo.reset()
