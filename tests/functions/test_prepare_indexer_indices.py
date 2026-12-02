"""Tests for functions.prepare_indexer_indices.

The op is integer-only (out of scope of docs/operator_accuracy_standard.md §1,
which covers floating-point compute), so every case pins the result bit-exactly
against the torch reference with ``torch.equal``. The row requires
``visible = (positions + 1) // compress_ratio <= INT32_MAX``: beyond it the row
padding sentinel would fall inside the valid range.
"""

from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from tests._checks import assert_repeatable
from tests._compile import compile_fullgraph

# Production shapes (DeepSeek V4.1 decode batches and prefill chunks) around the
# fused-lengths boundary: num_tokens * max(next_pow2(top_k), 32) crosses 512K
# between 256 and 257 rows at top_k 2048.
SHAPES = [
    (1, 2048, 2),
    (256, 2048, 2),
    (257, 2048, 2),
    (4096, 2048, 2),
    (2048, 2048, 1),
]

# top_k widths covering the padded-column ladders and the odd-width column mask;
# odd top_k also exercises the 32-byte core-boundary alignment of the launch.
PARAM_GRID = [(top_k, compress_ratio) for top_k in (2048, 128, 33, 3) for compress_ratio in (1, 2)]


def _run(implementation, num_tokens, top_k, compress_ratio, device, seed=0, positions_dtype=torch.int64):
    torch.manual_seed(seed)
    selected = torch.randint(-1, top_k * compress_ratio, (num_tokens, top_k), dtype=torch.int32, device=device)
    positions = torch.full((num_tokens,), top_k * compress_ratio - 1, dtype=torch.int64, device=device)
    lengths = torch.empty(num_tokens, 1, dtype=torch.int32, device=device)
    actual = F.prepare_indexer_indices(
        selected, positions, compress_ratio, lengths_output=lengths, implementation=implementation
    )
    expected = torch.empty_like(actual)
    expected_lengths = torch.empty_like(lengths)
    F.prepare_indexer_indices(selected, positions, compress_ratio, expected, lengths_output=expected_lengths, implementation="torch")
    assert torch.equal(actual, expected), f"mismatch: num_tokens={num_tokens} top_k={top_k} cr={compress_ratio}"
    assert torch.equal(lengths, expected_lengths), f"lengths mismatch: num_tokens={num_tokens} top_k={top_k}"
    return actual


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
@pytest.mark.parametrize("positions_dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
@pytest.mark.parametrize("num_tokens,top_k,compress_ratio", SHAPES)
def test_prepare_indexer_indices_shapes(accuracy_backend, num_tokens, top_k, compress_ratio, positions_dtype):
    implementation, _, device = accuracy_backend
    _run(implementation, num_tokens, top_k, compress_ratio, device, positions_dtype=positions_dtype)


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
@pytest.mark.parametrize("top_k,compress_ratio", PARAM_GRID)
def test_prepare_indexer_indices_parameter_grid(accuracy_backend, top_k, compress_ratio):
    implementation, _, device = accuracy_backend
    _run(implementation, 100, top_k, compress_ratio, device, seed=7)


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
@pytest.mark.parametrize("with_output", [False, True], ids=["alloc", "buffer"])
@pytest.mark.parametrize("with_lengths", [False, True], ids=["no_lengths", "lengths"])
def test_prepare_indexer_indices_output_options(accuracy_backend, with_output, with_lengths):
    """All four buffer combinations; supplied buffers are garbage-prefilled."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(3)
    selected = torch.randint(-1, 2000, (300, 1000), dtype=torch.int32, device=device)
    positions = torch.full((300,), 1999, dtype=torch.int64, device=device)
    output = None
    lengths_output = None
    if with_output:
        output = torch.full((300, 1000), 0x5A5A5A5A, dtype=torch.int32, device=device)
    if with_lengths:
        lengths_output = torch.full((300, 1), 0x5A5A5A5A, dtype=torch.int32, device=device)
    result = F.prepare_indexer_indices(
        selected, positions, 2, output, lengths_output=lengths_output, implementation=implementation
    )
    if with_output:
        assert result.data_ptr() == output.data_ptr()
    if with_lengths:
        expected_lengths = torch.sum(result >= 0, dim=-1, keepdim=True, dtype=torch.int32)
        assert torch.equal(lengths_output, expected_lengths)
    expected = F.prepare_indexer_indices(selected, positions, 2, implementation="torch")
    assert torch.equal(result, expected)


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
def test_prepare_indexer_indices_empty_batch(accuracy_backend):
    """Empty tensor (docs §1.4): no rows, no stores."""
    implementation, _, device = accuracy_backend
    selected = torch.empty(0, 2048, dtype=torch.int32, device=device)
    positions = torch.empty(0, dtype=torch.int64, device=device)
    output = torch.empty(0, 2048, dtype=torch.int32, device=device)
    lengths_output = torch.empty(0, 1, dtype=torch.int32, device=device)
    result = F.prepare_indexer_indices(selected, positions, 2, output, lengths_output=lengths_output, implementation=implementation)
    assert result.shape == (0, 2048) and result.numel() == 0


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
def test_prepare_indexer_indices_scalar_tensor(accuracy_backend):
    """Single row, single candidate (docs §1.4 lower boundary)."""
    implementation, _, device = accuracy_backend
    selected = torch.tensor([[5]], dtype=torch.int32, device=device)
    positions = torch.tensor([5], dtype=torch.int64, device=device)
    result = F.prepare_indexer_indices(selected, positions, 1, implementation=implementation)
    assert torch.equal(result, torch.tensor([[5]], dtype=torch.int32, device=device))


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
def test_prepare_indexer_indices_boundary_rows(accuracy_backend):
    """Whole-row -1, exactly one, exactly full, one short; orders and ties."""
    implementation, _, device = accuracy_backend
    top_k, compress_ratio = 8, 2
    rows = [
        [5, 0, 7, 2, 1, 6, 3, 4],  # shuffled
        list(range(top_k)),  # already ascending
        list(range(top_k - 1, -1, -1)),  # descending
        [3] * top_k,  # all ties (duplicates are kept)
        [-1] * top_k,  # nothing visible
    ]
    selected = torch.tensor(rows, dtype=torch.int32, device=device)
    positions = torch.tensor([15, 15, 15, 15, -1], dtype=torch.int64, device=device)
    lengths = torch.empty(5, 1, dtype=torch.int32, device=device)
    result = F.prepare_indexer_indices(selected, positions, compress_ratio, lengths_output=lengths, implementation=implementation)
    ascending = torch.arange(top_k, dtype=torch.int32, device=device)
    assert torch.equal(result[0], ascending)
    assert torch.equal(result[1], ascending)
    assert torch.equal(result[2], ascending)
    assert torch.equal(result[3], torch.full((top_k,), 3, dtype=torch.int32, device=device))
    assert torch.equal(result[4], torch.full((top_k,), -1, dtype=torch.int32, device=device))
    assert torch.equal(lengths[:4], torch.full((4, 1), top_k, dtype=torch.int32, device=device))
    assert int(lengths[4]) == 0


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
@pytest.mark.parametrize("compress_ratio", [1, 2])
def test_prepare_indexer_indices_boundary_values(accuracy_backend, compress_ratio):
    """Distinct INT32 picks around the FP32 exact-integer range, ties, negative
    sentinels and the causal boundaries (upstream boundary vector)."""
    implementation, _, device = accuracy_backend
    row = torch.tensor([0, -1, -3, 9, 9, 10, 11, 2**24 - 1, 2**24, 2**24 + 1, 2**24 + 2, 2**31 - 2, 2**31 - 1])
    selected = row.int().repeat(5, 1).to(device)
    positions = torch.tensor([-1, 0, 19, 2**25 + 3, 2**31 - 2], dtype=torch.int64, device=device)
    lengths = torch.empty(5, 1, dtype=torch.int32, device=device)
    result = F.prepare_indexer_indices(selected, positions, compress_ratio, lengths_output=lengths, implementation=implementation)
    expected = F.prepare_indexer_indices(selected, positions, compress_ratio, implementation="torch")
    assert torch.equal(result, expected)


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
@pytest.mark.parametrize("positions_dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
def test_prepare_indexer_indices_int32_position_wrap(accuracy_backend, positions_dtype):
    """INT32_MAX positions wrap to a negative visible on int32 and stay valid on int64."""
    implementation, _, device = accuracy_backend
    selected = torch.tensor(
        [[2**31 - 1, 5, -1, 7], [2**30 - 1, 2**30, 3, -1], [5, 2**30 - 1, 0, 2**30], [7, 3, 1, 0]],
        dtype=torch.int32,
        device=device,
    )
    positions = torch.tensor([2**31 - 1, 2**31 - 2, 2**31 - 3, 2**31 - 4], dtype=positions_dtype, device=device)
    lengths = torch.empty(4, 1, dtype=torch.int32, device=device)
    result = F.prepare_indexer_indices(selected, positions, 2, lengths_output=lengths, implementation=implementation)
    expected = F.prepare_indexer_indices(selected, positions, 2, implementation="torch")
    assert torch.equal(result, expected)
    assert torch.equal(lengths, torch.sum(expected >= 0, dim=-1, keepdim=True, dtype=torch.int32))


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
def test_prepare_indexer_indices_large_indices(accuracy_backend):
    """Picks above the FP32 exact-integer range ride the positive-key branch."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(42)
    selected = torch.randint(0, 2**31 - 1, (41, 2048), dtype=torch.int32, device=device)
    positions = torch.full((41,), 2**32, dtype=torch.int64, device=device)
    lengths = torch.empty(41, 1, dtype=torch.int32, device=device)
    result = F.prepare_indexer_indices(selected, positions, 2, lengths_output=lengths, implementation=implementation)
    expected = F.prepare_indexer_indices(selected, positions, 2, implementation="torch")
    assert torch.equal(result, expected)
    assert torch.equal(lengths, torch.sum(expected >= 0, dim=-1, keepdim=True, dtype=torch.int32))


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
def test_prepare_indexer_indices_noncontiguous(accuracy_backend):
    """Non-contiguous inputs are normalized; the inputs stay unmodified."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(11)
    wide = torch.randint(-1, 2000, (41, 256), dtype=torch.int32, device=device)
    selected = wide[:, ::2]
    positions = torch.arange(82, dtype=torch.int64, device=device)[::2]
    selected_snapshot = selected.clone()
    result = F.prepare_indexer_indices(selected, positions, 2, implementation=implementation)
    assert torch.equal(selected, selected_snapshot)
    expected = F.prepare_indexer_indices(selected.contiguous(), positions.contiguous(), 2, implementation="torch")
    assert torch.equal(result, expected)


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "name,make_call",
    [
        ("selected_not_2d", lambda f: f(torch.zeros(8, dtype=torch.int32), torch.zeros(4, dtype=torch.int64), 1)),
        ("selected_int64", lambda f: f(torch.zeros(4, 8, dtype=torch.int64), torch.zeros(4, dtype=torch.int64), 1)),
        ("positions_float32", lambda f: f(torch.zeros(4, 8, dtype=torch.int32), torch.zeros(4, dtype=torch.float32), 1)),
        ("positions_length", lambda f: f(torch.zeros(4, 8, dtype=torch.int32), torch.zeros(3, dtype=torch.int64), 1)),
        ("compress_ratio_3", lambda f: f(torch.zeros(4, 8, dtype=torch.int32), torch.zeros(4, dtype=torch.int64), 3)),
        ("top_k_zero", lambda f: f(torch.zeros(4, 0, dtype=torch.int32), torch.zeros(4, dtype=torch.int64), 1)),
        ("top_k_over_2048", lambda f: f(torch.zeros(4, 2049, dtype=torch.int32), torch.zeros(4, dtype=torch.int64), 1)),
        ("output_int64", lambda f: f(torch.zeros(4, 8, dtype=torch.int32), torch.zeros(4, dtype=torch.int64), 1, torch.zeros(4, 8, dtype=torch.int64))),
        ("output_shape", lambda f: f(torch.zeros(4, 8, dtype=torch.int32), torch.zeros(4, dtype=torch.int64), 1, torch.zeros(4, 4, dtype=torch.int32))),
    ],
)
def test_prepare_indexer_indices_rejects_invalid_inputs(accuracy_backend, name, make_call):
    implementation, _, device = accuracy_backend
    with pytest.raises(ValueError):
        make_call(partial(F.prepare_indexer_indices, implementation=implementation))


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.bitwise
def test_prepare_indexer_indices_repeatable(accuracy_backend):
    implementation, _, device = accuracy_backend
    torch.manual_seed(5)
    selected = torch.randint(-1, 4096, (2048, 2048), dtype=torch.int32, device=device)
    positions = torch.full((2048,), 4095, dtype=torch.int64, device=device)
    assert_repeatable(
        partial(F.prepare_indexer_indices, compress_ratio=2, implementation=implementation),
        (selected, positions),
        backward=False,
    )


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.reference
def test_prepare_indexer_indices_reference_matches_row_loop():
    """The vectorised torch provider matches a literal per-row loop."""

    def row_loop(selected, positions, compress_ratio):
        sentinel = torch.iinfo(torch.int32).max
        rows = []
        for r in range(selected.shape[0]):
            visible = (int(positions[r]) + 1) // compress_ratio
            picks = sorted(int(v) for v in selected[r] if 0 <= int(v) < visible)
            rows.append(picks + [-1] * (selected.shape[1] - len(picks)))
        return torch.tensor(rows, dtype=torch.int32)

    torch.manual_seed(6)
    selected = torch.randint(-1, 2 * 2048, (16, 2048), dtype=torch.int32)
    positions = torch.full((16,), 4095, dtype=torch.int64)
    expected = row_loop(selected, positions, 2)
    actual = F.prepare_indexer_indices(selected, positions, 2, implementation="torch")
    assert torch.equal(actual, expected)


@pytest.mark.api("functions.prepare_indexer_indices")
def test_prepare_indexer_indices_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith(("npu.a2", "npu.a5")):
        pytest.skip("NPU Triton fake metadata")
    preload("prepare_indexer_indices", implementation="triton", target=target)
    namespace = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    selected = torch.randint(0, 4095, (4, 2048), dtype=torch.int32, device=device)
    positions = torch.full((4,), 4095, dtype=torch.int64, device=device)
    output = torch.empty(4, 2048, dtype=torch.int32, device=device)
    lengths = torch.empty(4, 1, dtype=torch.int32, device=device)
    torch.library.opcheck(
        namespace.prepare_indexer_indices_fwd.default,
        (selected, positions, 2, output, lengths, True),
        test_utils=("test_schema", "test_faketensor"),
    )


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_prepare_indexer_indices_compiled(accuracy_backend, backend):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU Triton compile contract")
    implementation = implementation or "triton"
    preload("prepare_indexer_indices", implementation=implementation)
    torch.manual_seed(8)
    selected = torch.randint(-1, 4096, (256, 2048), dtype=torch.int32, device=device)
    positions = torch.full((256,), 4095, dtype=torch.int64, device=device)

    def run(sel, pos):
        return (F.prepare_indexer_indices(sel, pos, 2, implementation=implementation),)

    try:
        (eager,) = run(selected, positions)
        (actual,) = compile_fullgraph(run, backend=backend)(selected, positions)
        assert actual.is_contiguous()
        assert torch.equal(actual, eager)
        reference = F.prepare_indexer_indices(selected, positions, 2, implementation="torch")
        assert torch.equal(actual, reference)
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.accuracy
@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("tokens", [41, 129])
def test_prepare_indexer_indices_graph_replay(accuracy_backend, compress_ratio, tokens):
    """Graph-stable output: capture once, replay with new data, same pointer."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu.a5"):
        pytest.skip("NPU Triton graph replay")
    preload("prepare_indexer_indices", implementation="triton")
    torch.manual_seed(9)
    selected = torch.randint(-1, 4096, (tokens, 2048), dtype=torch.int32, device=device)
    positions = torch.full((tokens,), 4095, dtype=torch.int64, device=device)
    F.prepare_indexer_indices(selected, positions, compress_ratio, implementation="triton")
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        actual = F.prepare_indexer_indices(selected, positions, compress_ratio, implementation="triton")
    pointer = actual.data_ptr()
    for last_position in (0, 127, 8191):
        selected.copy_(torch.randint_like(selected, -1, 4096))
        positions.fill_(last_position)
        graph.replay()
        torch.npu.synchronize()
        assert actual.data_ptr() == pointer
        sentinel = torch.iinfo(torch.int32).max
        visible = ((positions.cpu() + 1) // compress_ratio).unsqueeze(-1)
        valid = (selected.cpu() >= 0) & (selected.cpu() < visible)
        sorted_picks = torch.where(valid, selected.cpu(), sentinel).sort(dim=-1).values
        expected = torch.where(sorted_picks == sentinel, -1, sorted_picks)
        assert torch.equal(actual.cpu(), expected)
