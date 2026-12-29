"""Tests for functions.prepare_lens_from_mask.

The operator is a pure integer reduction, so every comparison is bit-exact
against the torch reference (``|diff| == 0``).
"""

from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from tests._checks import assert_close
from tests._checks import assert_repeatable
from tests._compile import compile_fullgraph

# (B, T): empty tensors, unaligned T, the packed-word tile boundary, the fused
# and unfused shift paths, and large real masks.
CASES = [
    pytest.param(0, 8, id="empty-b"),
    pytest.param(8, 0, id="empty-t"),
    pytest.param(1, 1, id="minimal"),
    pytest.param(1, 7, id="single-row-unaligned"),
    pytest.param(2, 64, id="two-rows"),
    pytest.param(3, 33, id="unaligned"),
    pytest.param(7, 101, id="odd"),
    pytest.param(9, 63, id="fused-shift-edge"),
    pytest.param(16, 256, id="tile-256"),
    pytest.param(128, 1024, id="medium"),
    pytest.param(256, 4096, id="large"),
    pytest.param(512, 8192, id="large-2"),
    pytest.param(1024, 16384, id="xlarge"),
    pytest.param(4, 131072, id="unfused-shift"),
]


def _make_mask(B, T, dtype, pattern, device):
    if pattern == "ones":
        m = torch.ones(B, T, dtype=torch.bool)
    elif pattern == "all_zero":
        m = torch.zeros(B, T, dtype=torch.bool)
    elif pattern == "prefix":
        m = torch.zeros(B, T, dtype=torch.bool)
        for b in range(B):
            m[b, : (b * 7 + 1) % T] = True
    else:
        m = torch.rand(B, T) > 0.5
    if dtype != torch.bool:
        m = m.to(dtype)
    return m.to(device)


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.accuracy
@pytest.mark.parametrize("B,T", CASES)
def test_prepare_lens_from_mask_accuracy(accuracy_backend, B, T):
    implementation, _, device = accuracy_backend
    mask = _make_mask(B, T, torch.bool, "random", device)
    actual = F.prepare_lens_from_mask(mask, implementation=implementation)
    expected = F.prepare_lens_from_mask(mask, implementation="torch")
    assert actual.shape == (B,)
    assert actual.dtype == torch.int32
    assert_close(actual, expected, name="lens")


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.accuracy
@pytest.mark.parametrize("B,T", [(3, 33), (4, 128), (8, 512), (17, 12)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32, torch.int64])
def test_prepare_lens_from_mask_integer_masks(accuracy_backend, B, T, dtype):
    implementation, _, device = accuracy_backend
    mask = _make_mask(B, T, dtype, "random", device)
    assert_close(
        F.prepare_lens_from_mask(mask, implementation=implementation),
        F.prepare_lens_from_mask(mask, implementation="torch"),
        name="lens",
    )


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.accuracy
@pytest.mark.parametrize("kind", ["ones", "all_zero", "prefix"])
def test_prepare_lens_from_mask_patterns(accuracy_backend, kind):
    implementation, _, device = accuracy_backend
    mask = _make_mask(37, 129, torch.bool, kind, device)
    assert_close(
        F.prepare_lens_from_mask(mask, implementation=implementation),
        F.prepare_lens_from_mask(mask, implementation="torch"),
        name="lens",
    )


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.accuracy
def test_prepare_lens_from_mask_algebraic_invariants(accuracy_backend):
    """All-true, all-false, one-hot and prefix rows have closed-form lengths."""
    implementation, _, device = accuracy_backend
    B, T = 13, 257
    i32 = torch.int32

    ones = torch.ones(B, T, dtype=torch.bool, device=device)
    assert torch.equal(
        F.prepare_lens_from_mask(ones, implementation=implementation),
        torch.full((B,), T, dtype=i32, device=device),
    )

    zeros = torch.zeros(B, T, dtype=torch.bool, device=device)
    assert torch.equal(
        F.prepare_lens_from_mask(zeros, implementation=implementation),
        torch.zeros(B, dtype=i32, device=device),
    )

    onehot = torch.zeros(B, T, dtype=torch.bool, device=device)
    onehot[torch.arange(B, device=device), torch.arange(B, device=device) % T] = True
    assert torch.equal(
        F.prepare_lens_from_mask(onehot, implementation=implementation),
        torch.ones(B, dtype=i32, device=device),
    )

    prefix = torch.zeros(B, T, dtype=torch.bool, device=device)
    counts = [(b * 7 + 1) % T for b in range(B)]
    for b, count in enumerate(counts):
        prefix[b, :count] = True
    assert torch.equal(
        F.prepare_lens_from_mask(prefix, implementation=implementation),
        torch.tensor(counts, dtype=i32, device=device),
    )


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32, torch.int64])
def test_prepare_lens_from_mask_multivalue_masks(accuracy_backend, dtype):
    """Integer masks may carry values > 1; the generic kernel must sum them."""
    implementation, _, device = accuracy_backend
    values = torch.randint(0, 5, (9, 67), dtype=dtype, device=device)
    assert_close(
        F.prepare_lens_from_mask(values, implementation=implementation),
        F.prepare_lens_from_mask(values, implementation="torch"),
        name="lens",
    )


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.accuracy
def test_prepare_lens_from_mask_byte_lane_patterns(accuracy_backend):
    """Every byte lane of a packed word must contribute independently."""
    implementation, _, device = accuracy_backend
    B, T = 16, 256
    mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    lane = torch.arange(B * T // 4, device=device) % 4
    for k in range(4):
        mask.view(B, T // 4, 4)[:, :, k] = lane.reshape(B, T // 4) == k
    assert_close(
        F.prepare_lens_from_mask(mask, implementation=implementation),
        F.prepare_lens_from_mask(mask, implementation="torch"),
        name="lens",
    )


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.accuracy
def test_prepare_lens_from_mask_sequence_parallel_shards(accuracy_backend):
    """The row reduction is independent per row, so B shards must recombine bitwise."""
    implementation, _, device = accuracy_backend
    mask = torch.rand(37, 129, device=device) > 0.5
    full = F.prepare_lens_from_mask(mask, implementation=implementation)
    sharded = torch.cat(
        [F.prepare_lens_from_mask(part, implementation=implementation) for part in mask.chunk(4)]
    )
    assert torch.equal(sharded, full)


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.accuracy
def test_prepare_lens_from_mask_custom_op_supports_compile(accuracy_backend):
    """The registered custom op keeps schema/fake metadata and graph capture."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu"):
        pytest.skip("NPU Triton custom-op compile contract")
    preload("prepare_lens_from_mask", implementation="triton")
    namespace = "mojo_npu_triton_a5" if target.startswith("npu.a5") else "mojo_npu_triton_a2"
    mask = torch.rand(2, 128, device=device) > 0.5
    torch.library.opcheck(
        getattr(torch.ops, namespace).prepare_lens_from_mask_fwd.default,
        (mask,),
        test_utils=("test_schema", "test_faketensor"),
    )

    def run(m):
        return F.prepare_lens_from_mask(m, implementation="triton")

    try:
        eager = run(mask).clone()
        actual = compile_fullgraph(run)(mask)
        assert torch.equal(actual, eager)
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.accuracy
def test_prepare_lens_from_mask_1d(accuracy_backend):
    implementation, _, device = accuracy_backend
    mask = torch.rand(1024, device=device) > 0.5
    actual = F.prepare_lens_from_mask(mask, implementation=implementation)
    expected = F.prepare_lens_from_mask(mask, implementation="torch")
    assert actual.shape == ()
    assert_close(actual, expected, name="lens")


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.accuracy
def test_prepare_lens_from_mask_high_rank(accuracy_backend):
    implementation, _, device = accuracy_backend
    mask = torch.rand(2, 3, 64, device=device) > 0.5
    actual = F.prepare_lens_from_mask(mask, implementation=implementation)
    expected = F.prepare_lens_from_mask(mask, implementation="torch")
    assert actual.shape == (2, 3)
    assert_close(actual, expected, name="lens")


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.accuracy
def test_prepare_lens_from_mask_non_contiguous(accuracy_backend):
    implementation, _, device = accuracy_backend
    base = torch.rand(16, 512, device=device) > 0.5
    mask = base[:, ::2]
    assert not mask.is_contiguous()
    assert_close(
        F.prepare_lens_from_mask(mask, implementation=implementation),
        F.prepare_lens_from_mask(mask, implementation="torch"),
        name="lens",
    )


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.bitwise
def test_prepare_lens_from_mask_repeatable(accuracy_backend):
    implementation, _, device = accuracy_backend
    mask = torch.rand(64, 777, device=device) > 0.5
    assert_repeatable(
        partial(F.prepare_lens_from_mask, implementation=implementation),
        (mask,),
        backward=False,
    )


@pytest.mark.api("functions.prepare_lens_from_mask")
def test_prepare_lens_from_mask_rejects_invalid(accuracy_backend):
    _, _, device = accuracy_backend
    with pytest.raises(ValueError):
        F.prepare_lens_from_mask(torch.tensor(True))
    with pytest.raises(ValueError):
        F.prepare_lens_from_mask(torch.rand(4, 32, device=device) > 0.5, implementation="cuda")
    with pytest.raises(ValueError):
        F.prepare_lens_from_mask(torch.rand(4, 32) > 0.5, implementation="triton")
    with pytest.raises(RuntimeError):
        F.prepare_lens_from_mask(torch.rand(4, 32, device=device, requires_grad=True))


@pytest.mark.api("functions.prepare_lens_from_mask")
def test_prepare_lens_from_mask_rejects_unsupported_dtype(accuracy_backend):
    _, _, device = accuracy_backend
    with pytest.raises(ValueError):
        F.prepare_lens_from_mask(torch.rand(4, 32, device=device), implementation="triton")
