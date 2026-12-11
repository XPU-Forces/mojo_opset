"""Tests for functions.prepare_cu_seqlens_from_mask.

Pure integer scan, so every comparison is bit-exact against the torch reference.
"""

from functools import partial
from importlib import import_module

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from tests._checks import assert_close
from tests._checks import assert_repeatable
from tests._compile import compile_fullgraph

# (B, T): empty B/T, the single-program / two-pass scan boundary at B=256, and
# large real masks.
CASES = [
    pytest.param(0, 8, id="empty-b"),
    pytest.param(1, 1, id="minimal"),
    pytest.param(1, 7, id="single-row"),
    pytest.param(2, 64, id="two-rows"),
    pytest.param(3, 33, id="unaligned"),
    pytest.param(8, 0, id="empty-t"),
    pytest.param(16, 256, id="tile-256"),
    pytest.param(128, 1024, id="medium"),
    pytest.param(255, 128, id="single-scan-edge"),
    pytest.param(256, 128, id="single-scan-max"),
    pytest.param(257, 128, id="two-pass-min"),
    pytest.param(512, 8192, id="large"),
    pytest.param(1024, 16384, id="xlarge"),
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


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.accuracy
@pytest.mark.parametrize("B,T", CASES)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, None])
def test_prepare_cu_seqlens_from_mask_accuracy(accuracy_backend, B, T, dtype):
    implementation, _, device = accuracy_backend
    mask = _make_mask(B, T, torch.bool, "random", device)
    actual = F.prepare_cu_seqlens_from_mask(mask, dtype, implementation=implementation)
    expected = F.prepare_cu_seqlens_from_mask(mask, dtype, implementation="torch")
    assert actual.shape == (B + 1,)
    assert actual.dtype == expected.dtype
    assert actual[0].item() == 0
    assert_close(actual, expected, name="cu_seqlens")


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.accuracy
@pytest.mark.parametrize("kind", ["ones", "all_zero", "prefix"])
def test_prepare_cu_seqlens_from_mask_patterns(accuracy_backend, kind):
    implementation, _, device = accuracy_backend
    mask = _make_mask(37, 129, torch.bool, kind, device)
    assert_close(
        F.prepare_cu_seqlens_from_mask(mask, implementation=implementation),
        F.prepare_cu_seqlens_from_mask(mask, implementation="torch"),
        name="cu_seqlens",
    )


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.accuracy
def test_prepare_cu_seqlens_from_mask_algebraic_invariants(accuracy_backend):
    """All-true, all-false, one-hot and prefix rows have closed-form boundaries."""
    implementation, _, device = accuracy_backend
    B, T = 13, 257
    i32 = torch.int32

    ones = torch.ones(B, T, dtype=torch.bool, device=device)
    assert torch.equal(
        F.prepare_cu_seqlens_from_mask(ones, implementation=implementation),
        torch.arange(0, (B + 1) * T, T, dtype=i32, device=device),
    )

    zeros = torch.zeros(B, T, dtype=torch.bool, device=device)
    assert torch.equal(
        F.prepare_cu_seqlens_from_mask(zeros, implementation=implementation),
        torch.zeros(B + 1, dtype=i32, device=device),
    )

    onehot = torch.zeros(B, T, dtype=torch.bool, device=device)
    onehot[torch.arange(B, device=device), torch.arange(B, device=device) % T] = True
    assert torch.equal(
        F.prepare_cu_seqlens_from_mask(onehot, implementation=implementation),
        torch.arange(B + 1, dtype=i32, device=device),
    )

    prefix = torch.zeros(B, T, dtype=torch.bool, device=device)
    counts = [(b * 7 + 1) % T for b in range(B)]
    for b, count in enumerate(counts):
        prefix[b, :count] = True
    assert torch.equal(
        F.prepare_cu_seqlens_from_mask(prefix, implementation=implementation),
        torch.nn.functional.pad(torch.tensor(counts, dtype=i32).cumsum(0), (1, 0)).to(device),
    )


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_prepare_cu_seqlens_from_mask_multivalue_masks(accuracy_backend, dtype):
    """Integer masks may carry values > 1; the scan must use their sums."""
    implementation, _, device = accuracy_backend
    values = torch.randint(0, 5, (9, 67), dtype=dtype, device=device)
    assert_close(
        F.prepare_cu_seqlens_from_mask(values, implementation=implementation),
        F.prepare_cu_seqlens_from_mask(values, implementation="torch"),
        name="cu_seqlens",
    )


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.accuracy
def test_prepare_cu_seqlens_from_mask_sequence_parallel_shards(accuracy_backend):
    """Shard-local scans plus an exclusive offset must reproduce the full scan."""
    implementation, _, device = accuracy_backend
    mask = torch.rand(37, 129, device=device) > 0.5
    full = F.prepare_cu_seqlens_from_mask(mask, implementation=implementation)
    pieces = []
    offset = 0
    for part in mask.chunk(4):
        lens = F.prepare_lens_from_mask(part, implementation=implementation)
        piece = torch.nn.functional.pad(lens.cumsum(0) + offset, (1, 0))
        pieces.append(piece)
        offset += int(lens.sum().item())
    sharded = torch.cat([pieces[0], *[piece[1:] for piece in pieces[1:]]])
    assert torch.equal(sharded, full)


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.accuracy
def test_prepare_cu_seqlens_from_mask_custom_op_supports_compile(accuracy_backend):
    """The registered custom op keeps schema/fake metadata and graph capture."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu"):
        pytest.skip("NPU Triton custom-op compile contract")
    preload("prepare_cu_seqlens_from_mask", implementation="triton")
    namespace = "mojo_npu_triton_a5" if target.startswith("npu.a5") else "mojo_npu_triton_a2"
    mask = torch.rand(2, 128, device=device) > 0.5
    torch.library.opcheck(
        getattr(torch.ops, namespace).prepare_cu_seqlens_from_mask_fwd.default,
        (mask, torch.int32),
        test_utils=("test_schema", "test_faketensor"),
    )

    def run(m):
        return F.prepare_cu_seqlens_from_mask(m, implementation="triton")

    try:
        eager = run(mask).clone()
        actual = compile_fullgraph(run)(mask)
        assert torch.equal(actual, eager)
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.accuracy
def test_prepare_cu_seqlens_from_mask_consistency(accuracy_backend):
    implementation, _, device = accuracy_backend
    mask = torch.rand(64, 777, device=device) > 0.5
    cu = F.prepare_cu_seqlens_from_mask(mask, implementation=implementation)
    lens = F.prepare_lens_from_mask(mask, implementation=implementation)
    assert_close(cu[1:] - cu[:-1], lens, name="diffs")
    assert cu[0].item() == 0
    assert cu[-1].item() == int(lens.sum().item())


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.accuracy
def test_prepare_cu_seqlens_from_mask_non_contiguous(accuracy_backend):
    implementation, _, device = accuracy_backend
    base = torch.rand(16, 512, device=device) > 0.5
    mask = base[:, ::2]
    assert not mask.is_contiguous()
    assert_close(
        F.prepare_cu_seqlens_from_mask(mask, implementation=implementation),
        F.prepare_cu_seqlens_from_mask(mask, implementation="torch"),
        name="cu_seqlens",
    )


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.accuracy
def test_prepare_cu_seqlens_from_mask_high_rank_uses_torch(accuracy_backend):
    _, _, device = accuracy_backend
    mask = torch.rand(2, 5, 300, device=device) > 0.5
    actual = F.prepare_cu_seqlens_from_mask(mask)
    expected = F.prepare_cu_seqlens_from_mask(mask, implementation="torch")
    assert actual.shape == (2, 6)
    assert_close(actual, expected, name="cu_seqlens")


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.accuracy
def test_prepare_cu_seqlens_from_mask_exotic_dtype_uses_torch(accuracy_backend):
    _, _, device = accuracy_backend
    mask = torch.rand(8, 64, device=device) > 0.5
    actual = F.prepare_cu_seqlens_from_mask(mask, torch.float32)
    expected = F.prepare_cu_seqlens_from_mask(mask, torch.float32, implementation="torch")
    assert actual.dtype == torch.float32
    assert_close(actual, expected, name="cu_seqlens")


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.bitwise
def test_prepare_cu_seqlens_from_mask_repeatable(accuracy_backend):
    implementation, _, device = accuracy_backend
    mask = torch.rand(64, 777, device=device) > 0.5
    assert_repeatable(
        partial(F.prepare_cu_seqlens_from_mask, implementation=implementation),
        (mask,),
        backward=False,
    )


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.accuracy
@pytest.mark.parametrize("B", [8, 300])
def test_prepare_cu_seqlens_int64_scan_exceeds_int32(accuracy_backend, B):
    """A total above 2^31 must be accumulated in int64, not truncated in int32.

    Building a mask with >2^31 tokens needs >2 GiB, so drive the scan kernels
    with a synthetic int32 lens vector instead.
    """
    implementation, target, device = accuracy_backend
    if implementation == "torch":
        pytest.skip("torch reference has no kernel to inspect")

    big = 1 << 30
    lens = torch.full((B,), big, dtype=torch.int32, device=device)
    lens[::7] = 3
    out = torch.empty(B + 1, dtype=torch.int64, device=device)

    if target.startswith("npu.a5"):
        module = import_module("mojo_opset.kernels.npu_a5_triton.prepare_cu_seqlens_from_mask")
        module._cu_seqlens_kernel[(1,)](lens, out, B, OUT_INT64=True)
    else:
        module = import_module("mojo_opset.kernels.npu_a2_triton.prepare_cu_seqlens_from_mask")
        if B <= module._SINGLE_MAX_B:
            block = max(16, 1 << (B - 1).bit_length())
            module._prepend_scan_single_kernel[(1,)](
                lens, out, B, BLOCK=block, OUT_INT64=True, num_warps=1
            )
        else:
            nblk = (B + module._SCAN_BLOCK - 1) // module._SCAN_BLOCK
            nblk_max = 1 << (nblk - 1).bit_length()
            local = torch.empty(B, dtype=torch.int64, device=device)
            block_sum = torch.empty(nblk, dtype=torch.int64, device=device)
            module._scan_local_kernel[(nblk,)](
                lens, local, block_sum, B, BLOCK=module._SCAN_BLOCK, OUT_INT64=True, num_warps=1
            )
            module._scan_block_offset_kernel[(nblk,)](
                local,
                block_sum,
                out,
                B,
                nblk,
                BLOCK=module._SCAN_BLOCK,
                NBLK_MAX=nblk_max,
                OUT_INT64=True,
                num_warps=1,
            )

    expected = torch.nn.functional.pad(lens.to(torch.int64).cumsum(0), (1, 0))
    assert_close(out, expected, name="cu_seqlens_int64")
    assert out[-1].item() > (1 << 31)


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
def test_prepare_cu_seqlens_from_mask_rejects_invalid(accuracy_backend):
    _, _, device = accuracy_backend
    with pytest.raises(ValueError):
        F.prepare_cu_seqlens_from_mask(torch.ones(16, dtype=torch.bool, device=device))
    with pytest.raises(ValueError):
        F.prepare_cu_seqlens_from_mask(torch.tensor(True))
    with pytest.raises(ValueError):
        F.prepare_cu_seqlens_from_mask(torch.rand(4, 32, device=device) > 0.5, implementation="cuda")
    with pytest.raises(ValueError):
        F.prepare_cu_seqlens_from_mask(torch.rand(4, 32) > 0.5, implementation="triton")
    with pytest.raises(RuntimeError):
        F.prepare_cu_seqlens_from_mask(torch.rand(4, 32, device=device, requires_grad=True))


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
def test_prepare_cu_seqlens_from_mask_triton_rejects_unsupported(accuracy_backend):
    _, _, device = accuracy_backend
    mask = torch.rand(4, 32, device=device) > 0.5
    with pytest.raises(ValueError):
        F.prepare_cu_seqlens_from_mask(mask, torch.float32, implementation="triton")
    with pytest.raises(ValueError):
        F.prepare_cu_seqlens_from_mask(
            torch.rand(2, 5, 300, device=device) > 0.5, implementation="triton"
        )
