from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from tests._checks import assert_repeatable

from .._checks import assert_close

# (B, lengths, D)
UNPACK_CASES = [
    (2, [3, 3], 4),
    (3, [2, 4, 4], 8),
    (4, [5, 5, 5, 5], 32),
    (3, [7, 5, 3], 16),
    (1, [10], 16),
    (3, [1, 1, 1], 8),
    (5, [1, 2, 3, 4, 5], 64),
    (8, [1, 2, 1, 2, 1, 2, 1, 2], 128),
    (2, [17, 3], 33),
    (4, [1, 1, 1, 1], 1),
    (2, [2, 3], 127),
    (3, [8, 1, 4], 129),
    (16, [1, 2, 3, 4, 5, 6, 7, 8] * 2, 256),
]


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("B,lengths_list,D", UNPACK_CASES)
@pytest.mark.accuracy
def test_unpack_seq_accuracy(accuracy_backend, B, lengths_list, D, dtype):
    implementation, _, device = accuracy_backend
    Lmax = max(lengths_list)
    packed = torch.randn(B, Lmax, D, device=device, dtype=dtype)
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.unpack_seq(packed, lengths, implementation=implementation)
    expected = F.unpack_seq(packed, lengths, implementation="torch")

    assert actual.shape == (sum(lengths_list), D)
    assert actual.dtype == dtype
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.accuracy
def test_unpack_seq_3d(accuracy_backend, dtype):
    implementation, _, device = accuracy_backend
    lengths_list = [3, 5, 2]
    B, H, D = len(lengths_list), 4, 16
    packed = torch.randn(B, max(lengths_list), H, D, device=device, dtype=dtype)
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.unpack_seq(packed, lengths, implementation=implementation)
    expected = F.unpack_seq(packed, lengths, implementation="torch")

    assert actual.shape == (sum(lengths_list), H, D)
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.accuracy
def test_pack_unpack_roundtrip(accuracy_backend, dtype):
    implementation, _, device = accuracy_backend
    lengths_list = [7, 5, 3, 9]
    x = torch.randn(sum(lengths_list), 4, 16, device=device, dtype=dtype)
    lengths = torch.tensor(lengths_list, device=device)

    packed = F.pack_seq(x, lengths, implementation=implementation)
    out = F.unpack_seq(packed, lengths, implementation=implementation)

    assert out.shape == x.shape
    assert_close(out, x, rtol=0, atol=0)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.accuracy
def test_unpack_seq_strided_input(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [3, 5, 2]
    B, Lmax = len(lengths_list), max(lengths_list)
    base = torch.randn(B, Lmax, 32, device=device, dtype=torch.float16)
    packed = base[:, :, ::2]
    assert not packed.is_contiguous()
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.unpack_seq(packed, lengths, implementation=implementation)
    expected = F.unpack_seq(packed, lengths, implementation="torch")

    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.bitwise
def test_unpack_seq_bitwise(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [7, 5, 3, 9]
    packed = torch.randn(4, max(lengths_list), 16, device=device, dtype=torch.bfloat16)
    lengths = torch.tensor(lengths_list, device=device)
    assert_repeatable(partial(F.unpack_seq, implementation=implementation), (packed, lengths), backward=False)


@pytest.mark.reference
@pytest.mark.api("functions.unpack_seq")
def test_unpack_seq_rejects_2d_input():
    packed = torch.randn(4, 16)
    lengths = torch.tensor([3, 3, 5, 5])
    with pytest.raises(ValueError, match="at least 3-D"):
        F.unpack_seq(packed, lengths, implementation="torch")


@pytest.mark.reference
@pytest.mark.api("functions.unpack_seq")
def test_unpack_seq_rejects_batch_mismatch():
    packed = torch.randn(4, 5, 16)
    lengths = torch.tensor([3, 3])
    with pytest.raises(ValueError, match="shape\\[0\\]"):
        F.unpack_seq(packed, lengths, implementation="torch")


@pytest.mark.reference
@pytest.mark.api("functions.unpack_seq")
def test_unpack_seq_rejects_lengths_beyond_lmax():
    packed = torch.randn(2, 4, 16)
    lengths = torch.tensor([3, 5])
    with pytest.raises(ValueError, match="must not exceed"):
        F.unpack_seq(packed, lengths, implementation="torch")


@pytest.mark.reference
@pytest.mark.api("functions.unpack_seq")
@pytest.mark.parametrize(
    "lengths_list,message",
    [
        ([[3, 3]], "1-D"),
        ([], "at least one entry"),
        ([-1, 4], "non-negative"),
    ],
)
def test_unpack_seq_rejects_bad_lengths(lengths_list, message):
    packed = torch.randn(2, 4, 16)
    lengths = torch.tensor(lengths_list)
    with pytest.raises(ValueError, match=message):
        F.unpack_seq(packed, lengths, implementation="torch")


@pytest.mark.reference
@pytest.mark.api("functions.unpack_seq")
def test_unpack_seq_rejects_float_lengths():
    packed = torch.randn(2, 4, 16)
    lengths = torch.tensor([3.0, 3.0])
    with pytest.raises(ValueError, match="int32 or int64"):
        F.unpack_seq(packed, lengths, implementation="torch")


@pytest.mark.reference
@pytest.mark.api("functions.unpack_seq")
def test_unpack_seq_rejects_autograd():
    packed = torch.randn(2, 4, 16, requires_grad=True)
    lengths = torch.tensor([3, 3])
    with pytest.raises(RuntimeError, match="autograd"):
        F.unpack_seq(packed, lengths, implementation="torch")
