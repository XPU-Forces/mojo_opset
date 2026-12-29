from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from tests._checks import assert_repeatable

from .._checks import assert_close

# (B, lengths, D)
PACK_CASES = [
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

# Zero-length sequences and the all-empty group (N == 0, Lmax == 0).
ZERO_LENGTH_PATTERNS = [
    [3, 0, 4],  # zero-length sequence in the middle
    [0, 5, 0],  # zero-length sequences at both ends
    [0, 0, 0],  # every sequence empty: N == 0
    [0],  # a single empty sequence: Lmax == 0
]


@pytest.mark.api("functions.pack_seq")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("B,lengths_list,D", PACK_CASES)
@pytest.mark.accuracy
def test_pack_seq_accuracy(accuracy_backend, B, lengths_list, D, dtype):
    implementation, _, device = accuracy_backend
    N = sum(lengths_list)
    x = torch.randn(N, D, device=device, dtype=dtype)
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.pack_seq(x, lengths, implementation=implementation)
    expected = F.pack_seq(x, lengths, implementation="torch")

    assert actual.shape == (B, max(lengths_list), D)
    assert actual.dtype == dtype
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.pack_seq")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.accuracy
def test_pack_seq_3d(accuracy_backend, dtype):
    implementation, _, device = accuracy_backend
    lengths_list = [3, 5, 2]
    N, H, D = sum(lengths_list), 4, 16
    x = torch.randn(N, H, D, device=device, dtype=dtype)
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.pack_seq(x, lengths, implementation=implementation)
    expected = F.pack_seq(x, lengths, implementation="torch")

    assert actual.shape == (3, 5, H, D)
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.pack_seq")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("lengths_list", ZERO_LENGTH_PATTERNS)
@pytest.mark.accuracy
def test_pack_seq_zero_length(accuracy_backend, lengths_list, dtype):
    implementation, _, device = accuracy_backend
    B, Lmax, D = len(lengths_list), max(lengths_list), 16
    x = torch.randn(sum(lengths_list), D, device=device, dtype=dtype)
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.pack_seq(x, lengths, implementation=implementation)
    expected = F.pack_seq(x, lengths, implementation="torch")

    assert actual.shape == (B, Lmax, D)
    assert_close(actual, expected, rtol=0, atol=0)
    # A zero-length sequence must be pad end to end. Guard Lmax > 0 so the
    # slice is never empty (the all-empty group is covered by the shape check).
    if Lmax > 0:
        for b, length in enumerate(lengths_list):
            if length == 0:
                assert torch.all(actual[b] == -float("inf"))


@pytest.mark.api("functions.pack_seq")
@pytest.mark.parametrize("pad_value", [-100.0, -10.0, 0.0, 10.0, 100.0, -float("inf")])
@pytest.mark.accuracy
def test_pack_seq_custom_pad(accuracy_backend, pad_value):
    implementation, _, device = accuracy_backend
    lengths_list = [10, 6]
    x = torch.randn(sum(lengths_list), 8, 16, device=device, dtype=torch.float16)
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.pack_seq(x, lengths, pad_value=pad_value, implementation=implementation)
    expected = F.pack_seq(x, lengths, pad_value=pad_value, implementation="torch")

    assert actual.shape == (2, 10, 8, 16)
    assert_close(actual, expected, rtol=0, atol=0)
    assert torch.all(actual[1, 6:] == pad_value)


@pytest.mark.api("functions.pack_seq")
@pytest.mark.accuracy
def test_pack_seq_uint8(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [4, 6]
    # Keep valid bytes in [1, 255] so none can collide with the 0 pad.
    x = torch.randint(1, 256, (10, 16), device=device, dtype=torch.uint8)
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.pack_seq(x, lengths, pad_value=0, implementation=implementation)
    expected = F.pack_seq(x, lengths, pad_value=0, implementation="torch")

    assert actual.dtype == torch.uint8
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.pack_seq")
@pytest.mark.accuracy
def test_pack_seq_strided_input(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [3, 5, 2]
    base = torch.randn(sum(lengths_list), 32, device=device, dtype=torch.float16)
    x = base[:, ::2]
    assert not x.is_contiguous()
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.pack_seq(x, lengths, implementation=implementation)
    expected = F.pack_seq(x, lengths, implementation="torch")

    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.pack_seq")
@pytest.mark.accuracy
def test_pack_seq_non_contiguous_lengths(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [3, 0, 4, 2]
    storage = torch.empty(2 * len(lengths_list), device=device, dtype=torch.int32)
    storage[::2] = torch.tensor(lengths_list, device=device)
    lengths = storage[::2]
    assert not lengths.is_contiguous()
    x = torch.randn(sum(lengths_list), 16, device=device, dtype=torch.float16)

    actual = F.pack_seq(x, lengths, implementation=implementation)
    expected = F.pack_seq(x, lengths, implementation="torch")

    assert actual.shape == (4, 4, 16)
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.pack_seq")
@pytest.mark.accuracy
def test_pack_seq_empty_3d(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [0, 0]
    x = torch.randn(0, 4, 16, device=device, dtype=torch.float16)
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.pack_seq(x, lengths, implementation=implementation)
    expected = F.pack_seq(x, lengths, implementation="torch")

    assert actual.shape == (2, 0, 4, 16)
    assert actual.numel() == 0
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.pack_seq")
@pytest.mark.bitwise
def test_pack_seq_bitwise(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [7, 5, 3, 9]
    x = torch.randn(sum(lengths_list), 16, device=device, dtype=torch.bfloat16)
    lengths = torch.tensor(lengths_list, device=device)
    assert_repeatable(partial(F.pack_seq, implementation=implementation), (x, lengths), backward=False)


@pytest.mark.reference
@pytest.mark.api("functions.pack_seq")
@pytest.mark.parametrize(
    "lengths_list,message",
    [
        ([[3, 3]], "1-D"),
        ([3, 3], "lengths.sum()"),
        ([], "at least one entry"),
        ([-1, 4], "non-negative"),
    ],
)
def test_pack_seq_rejects_bad_lengths(lengths_list, message):
    x = torch.randn(10, 4)
    # Explicit int64 so the empty case exercises the size check, not the dtype check.
    lengths = torch.tensor(lengths_list, dtype=torch.int64)
    with pytest.raises(ValueError, match=message):
        F.pack_seq(x, lengths, implementation="torch")


@pytest.mark.reference
@pytest.mark.api("functions.pack_seq")
def test_pack_seq_rejects_float_lengths():
    x = torch.randn(10, 4)
    lengths = torch.tensor([3.0, 3.0])
    with pytest.raises(ValueError, match="int32 or int64"):
        F.pack_seq(x, lengths, implementation="torch")


@pytest.mark.reference
@pytest.mark.api("functions.pack_seq")
def test_pack_seq_rejects_1d_input():
    x = torch.randn(10)
    lengths = torch.tensor([3, 3])
    with pytest.raises(ValueError, match="at least 2-D"):
        F.pack_seq(x, lengths, implementation="torch")


@pytest.mark.reference
@pytest.mark.api("functions.pack_seq")
@pytest.mark.parametrize("pad_value", [-1.0, 0.0, 256])
def test_pack_seq_rejects_bad_uint8_pad(pad_value):
    x = torch.randint(0, 255, (10, 4), dtype=torch.uint8)
    lengths = torch.tensor([5, 5])
    with pytest.raises(ValueError, match="uint8"):
        F.pack_seq(x, lengths, pad_value=pad_value, implementation="torch")


@pytest.mark.reference
@pytest.mark.api("functions.pack_seq")
def test_pack_seq_rejects_autograd():
    x = torch.randn(10, 4, requires_grad=True)
    lengths = torch.tensor([3, 3])
    with pytest.raises(RuntimeError, match="autograd"):
        F.pack_seq(x, lengths, implementation="torch")
