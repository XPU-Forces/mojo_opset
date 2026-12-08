"""Tests for functions.prepare_cu_seqlens_from_mask.

Pure integer scan, so every comparison is bit-exact against the torch reference.
"""

from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from tests._checks import assert_close
from tests._checks import assert_repeatable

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
