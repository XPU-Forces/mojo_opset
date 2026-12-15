"""fold_indexer_cache_rows accuracy and contract cases (A5 folded index cache).

The operator is a pure uint8 gather/scatter, so the expected planes come from the
``torch`` provider running the same call; every case compares bit-for-bit.
"""

import inspect

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload

FILL = 165


def _assert_bitexact(got: torch.Tensor, want: torch.Tensor, msg: str) -> None:
    assert got.dtype == want.dtype, f"{msg}: dtype {got.dtype} != {want.dtype}"
    assert got.shape == want.shape, f"{msg}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    assert torch.equal(got.cpu(), want.cpu()), f"{msg}: bitwise comparison failed"


def _make_inputs(pages: int, rows: int, tokens: int, seed: int, device: str):
    """Random key/scale planes plus unique (page,row) slots covering lane 0/7 and group edges."""
    torch.manual_seed(seed)
    key = torch.randint(0, 256, (pages, rows, 1, 64), dtype=torch.uint8, device=device)
    scale = torch.randint(0, 256, (pages, rows, 1, 4), dtype=torch.uint8, device=device)
    assert pages * rows >= tokens
    special_rows = [r % rows for r in (0, 7, 8, rows - 1)]
    extra = tokens - len(special_rows)
    other_rows = [r for r in range(rows) if r not in special_rows][:extra]
    chosen_rows = (special_rows + other_rows)[:tokens]
    slots = torch.stack(
        (torch.arange(tokens, dtype=torch.int32) % pages, torch.tensor(chosen_rows, dtype=torch.int32)),
        dim=1,
    )
    return key, scale, slots.to(device)


def _folded_plane(pages: int, rows: int, device: str) -> torch.Tensor:
    return torch.full((pages, rows // 8, 1, 544), FILL, dtype=torch.uint8, device=device)


@pytest.mark.api("functions.fold_indexer_cache_rows")
@pytest.mark.accuracy
@pytest.mark.parametrize("pages,rows,tokens", [(1, 8, 1), (1, 16, 7), (3, 64, 32), (2, 128, 96)])
def test_fold_matches_torch_reference(accuracy_backend, pages, rows, tokens):
    implementation, _, device = accuracy_backend
    key, scale, slots = _make_inputs(pages, rows, tokens, seed=pages * 1000 + rows + tokens, device=device)
    folded = _folded_plane(pages, rows, device)
    F.fold_indexer_cache_rows((key, scale), folded, slots, implementation=implementation)

    want_folded = _folded_plane(pages, rows, device)
    F.fold_indexer_cache_rows((key, scale), want_folded, slots, implementation="torch")
    _assert_bitexact(folded, want_folded, "folded plane")


@pytest.mark.api("functions.fold_indexer_cache_rows")
@pytest.mark.accuracy
def test_folded_write_layout_is_group_major(accuracy_backend):
    """Pin the layout: row 9 lands in group 1 lane 1, key at 64-127, scale at 516-519."""
    implementation, _, device = accuracy_backend
    pages, rows, tokens = 1, 16, 1
    key, scale, _ = _make_inputs(pages, rows, tokens, seed=99, device=device)
    slots = torch.tensor([[0, 9]], dtype=torch.int32, device=device)
    folded = _folded_plane(pages, rows, device)
    F.fold_indexer_cache_rows((key, scale), folded, slots, implementation=implementation)

    plane = folded[0, 1, 0].cpu()
    assert torch.equal(plane[64:128], key[0, 9, 0].cpu())
    assert torch.equal(plane[516:520], scale[0, 9, 0].cpu())
    assert torch.equal(plane[:64], torch.full((64,), FILL, dtype=torch.uint8))
    assert torch.equal(plane[128:516], torch.full((388,), FILL, dtype=torch.uint8))
    assert torch.equal(plane[520:], torch.full((24,), FILL, dtype=torch.uint8))


@pytest.mark.api("functions.fold_indexer_cache_rows")
@pytest.mark.accuracy
def test_masked_slots_leave_folded_untouched(accuracy_backend):
    """Negative page/row entries never write the folded plane (masked load/store)."""
    implementation, _, device = accuracy_backend
    pages, rows = 2, 16
    key, scale, _ = _make_inputs(pages, rows, 4, seed=5, device=device)
    slots = torch.tensor([[-1, 0], [0, -1], [-1, -1], [1, 3]], dtype=torch.int32, device=device)
    folded = _folded_plane(pages, rows, device)
    F.fold_indexer_cache_rows((key, scale), folded, slots, implementation=implementation)

    want_folded = _folded_plane(pages, rows, device)
    F.fold_indexer_cache_rows((key, scale), want_folded, slots, implementation="torch")
    _assert_bitexact(folded, want_folded, "folded plane")
    # Only (1,3) lands a write.
    assert torch.equal(folded[1, 0, 0, 192:256].cpu(), key[1, 3, 0].cpu())
    assert torch.equal(folded[0].cpu(), torch.full_like(folded[0].cpu(), FILL))


@pytest.mark.api("functions.fold_indexer_cache_rows")
@pytest.mark.accuracy
def test_fold_int64_address_widening_beyond_int32(accuracy_backend):
    """A page stride pushing byte offsets past INT32_MAX still selects the int64 address path."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(23)
    pages, rows = 3, 8
    page_stride = 2**30  # page 2 starts at byte 2**31, beyond int32
    key_buf = torch.empty(pages * page_stride + rows * 64, dtype=torch.uint8, device=device)
    key = key_buf.as_strided((pages, rows, 1, 64), (page_stride, 64, 64, 1))
    scale_buf = torch.empty(pages * page_stride + rows * 4, dtype=torch.uint8, device=device)
    scale = scale_buf.as_strided((pages, rows, 1, 4), (page_stride, 4, 4, 1), rows * 64)
    key.fill_(FILL)
    scale.fill_(FILL)
    # Make the rows past INT32_MAX distinguishable so a wrapped address cannot pass.
    marker = torch.arange(64, dtype=torch.uint8).to(device)
    key[2, 7, 0] = marker
    key[2, 0, 0] = torch.arange(1, 65, dtype=torch.uint8).to(device)
    scale[2, 7, 0] = torch.arange(2, 6, dtype=torch.uint8).to(device)
    folded = _folded_plane(pages, rows, device)
    slots = torch.tensor([[0, 0], [1, 3], [2, 7], [2, 0], [-1, 2]], dtype=torch.int32, device=device)

    F.fold_indexer_cache_rows((key, scale), folded, slots, implementation=implementation)

    want_folded = _folded_plane(pages, rows, device)
    F.fold_indexer_cache_rows((key, scale), want_folded, slots, implementation="torch")
    _assert_bitexact(folded, want_folded, "folded plane")
    assert torch.equal(folded[2, 0, 0, 448:512].cpu(), marker.cpu())


@pytest.mark.api("functions.fold_indexer_cache_rows")
@pytest.mark.accuracy
def test_zero_tokens_returns_without_launch(accuracy_backend):
    implementation, _, device = accuracy_backend
    pages, rows = 1, 16
    key, scale, _ = _make_inputs(pages, rows, 4, seed=6, device=device)
    folded = _folded_plane(pages, rows, device)
    slots = torch.empty(0, 2, dtype=torch.int32, device=device)
    F.fold_indexer_cache_rows((key, scale), folded, slots, implementation=implementation)
    assert torch.equal(folded.cpu(), torch.full_like(folded.cpu(), FILL))


@pytest.mark.api("functions.fold_indexer_cache_rows")
@pytest.mark.accuracy
def test_interface_is_frozen():
    signature = inspect.signature(F.fold_indexer_cache_rows)
    assert list(signature.parameters) == ["cache", "folded", "slots", "implementation"]
    assert signature.parameters["implementation"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.return_annotation is None


@pytest.mark.api("functions.fold_indexer_cache_rows")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "exc_builder, match",
    [
        pytest.param(lambda device: torch.zeros(8, dtype=torch.int32, device=device), r"int32 \[T,2\]",
                     id="slots_1d"),
        pytest.param(lambda device: torch.zeros(8, 3, dtype=torch.int32, device=device), r"int32 \[T,2\]",
                     id="slots_3col"),
        pytest.param(lambda device: torch.zeros(8, 2, dtype=torch.int64, device=device), r"int32 \[T,2\]",
                     id="slots_int64_rejected"),
        pytest.param(lambda device: torch.zeros(8, 2, dtype=torch.float32, device=device), r"int32 \[T,2\]",
                     id="slots_fp32"),
        pytest.param(
            lambda device: torch.zeros(16, 2, dtype=torch.int32, device=device)[::2],
            "contiguous slots",
            id="slots_noncontiguous",
        ),
    ],
)
def test_slots_validation_errors(accuracy_backend, exc_builder, match):
    _, _, device = accuracy_backend
    key = torch.randint(0, 256, (1, 16, 1, 64), dtype=torch.uint8, device=device)
    scale = torch.randint(0, 256, (1, 16, 1, 4), dtype=torch.uint8, device=device)
    folded = _folded_plane(1, 16, device)
    with pytest.raises(ValueError, match=match):
        F.fold_indexer_cache_rows((key, scale), folded, exc_builder(device))


@pytest.mark.api("functions.fold_indexer_cache_rows")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "exc_builder, match",
    [
        pytest.param(
            lambda device: torch.randint(0, 256, (1, 16, 1, 32), dtype=torch.uint8, device=device),
            "64 key and 4 scale bytes",
            id="key_tail_32",
        ),
        pytest.param(
            lambda device: torch.randint(0, 256, (1, 16, 1, 5), dtype=torch.uint8, device=device),
            "64 key and 4 scale bytes",
            id="scale_tail_5",
        ),
    ],
)
def test_cache_shape_validation_errors(accuracy_backend, exc_builder, match):
    _, _, device = accuracy_backend
    key = torch.randint(0, 256, (1, 16, 1, 64), dtype=torch.uint8, device=device)
    scale = torch.randint(0, 256, (1, 16, 1, 4), dtype=torch.uint8, device=device)
    bad = exc_builder(device)
    if bad.shape[-1] == 32:
        key = bad
    else:
        scale = bad
    folded = _folded_plane(1, 16, device)
    slots = torch.zeros(8, 2, dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match=match):
        F.fold_indexer_cache_rows((key, scale), folded, slots)


@pytest.mark.api("functions.fold_indexer_cache_rows")
@pytest.mark.accuracy
def test_page_and_folded_validation_errors(accuracy_backend):
    _, _, device = accuracy_backend
    key = torch.randint(0, 256, (1, 12, 1, 64), dtype=torch.uint8, device=device)
    scale = torch.randint(0, 256, (1, 12, 1, 4), dtype=torch.uint8, device=device)
    folded = _folded_plane(1, 8, device)
    slots = torch.zeros(4, 2, dtype=torch.int32, device=device)

    # Page size not divisible by eight.
    with pytest.raises(ValueError, match="divisible by eight"):
        F.fold_indexer_cache_rows((key, scale), folded, slots)

    # Folded shape differs from (pages, rows // 8, 1, 544).
    key16 = torch.randint(0, 256, (1, 16, 1, 64), dtype=torch.uint8, device=device)
    scale16 = torch.randint(0, 256, (1, 16, 1, 4), dtype=torch.uint8, device=device)
    folded_bad = torch.full((1, 3, 1, 544), FILL, dtype=torch.uint8, device=device)
    slots16 = torch.zeros(4, 2, dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="incompatible shape"):
        F.fold_indexer_cache_rows((key16, scale16), folded_bad, slots16)


@pytest.mark.api("functions.fold_indexer_cache_rows")
def test_fold_indexer_cache_rows_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu.a5"):
        pytest.skip("NPU Triton fake metadata")
    preload("fold_indexer_cache_rows", implementation="triton", target=target)
    namespace = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    key = torch.zeros((1, 16, 1, 64), dtype=torch.uint8, device=device)
    scale = torch.zeros((1, 16, 1, 4), dtype=torch.uint8, device=device)
    folded = _folded_plane(1, 16, device)
    slots = torch.zeros((4, 2), dtype=torch.int32, device=device)
    torch.library.opcheck(
        namespace.fold_indexer_cache_rows.default,
        (key, scale, folded, slots),
        test_utils=("test_schema", "test_faketensor"),
    )
