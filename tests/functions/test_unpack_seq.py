from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from tests._checks import assert_repeatable

from .._checks import assert_close

# pack_seq lives in its own PR, so roundtrip tests only run once both are merged.
pack_seq = getattr(F, "pack_seq", None)
requires_pack_seq = pytest.mark.skipif(
    pack_seq is None,
    reason="pack_seq is not available in this branch",
)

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


LENGTH_PATTERNS = [
    [7, 5, 3, 9],
    [1, 1, 1, 1],
    [10, 10, 10, 10],
    [1, 10, 2, 9],
    [8],
]

# Zero-length sequences and the all-empty group (N == 0, Lmax == 0).
ZERO_LENGTH_PATTERNS = [
    [3, 0, 4],  # zero-length sequence in the middle
    [0, 5, 0],  # zero-length sequences at both ends
    [0, 0, 0],  # every sequence empty: N == 0
    [0],  # a single empty sequence: Lmax == 0
]


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("lengths_list", LENGTH_PATTERNS)
@pytest.mark.accuracy
@requires_pack_seq
def test_pack_unpack_roundtrip(accuracy_backend, dtype, lengths_list):
    implementation, _, device = accuracy_backend
    x = torch.randn(sum(lengths_list), 4, 16, device=device, dtype=dtype)
    lengths = torch.tensor(lengths_list, device=device)

    packed = pack_seq(x, lengths, implementation=implementation)
    out = F.unpack_seq(packed, lengths, implementation=implementation)

    assert out.shape == x.shape
    assert_close(out, x, rtol=0, atol=0)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.parametrize("lengths_list", LENGTH_PATTERNS)
@pytest.mark.accuracy
@requires_pack_seq
def test_pack_unpack_roundtrip_2d(accuracy_backend, lengths_list):
    implementation, _, device = accuracy_backend
    x = torch.randn(sum(lengths_list), 16, device=device, dtype=torch.float16)
    lengths = torch.tensor(lengths_list, device=device)

    packed = pack_seq(x, lengths, implementation=implementation)
    out = F.unpack_seq(packed, lengths, implementation=implementation)

    assert out.shape == x.shape
    assert_close(out, x, rtol=0, atol=0)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.parametrize("lengths_list", LENGTH_PATTERNS)
@pytest.mark.accuracy
@requires_pack_seq
def test_pack_unpack_roundtrip_index_encoded(accuracy_backend, lengths_list):
    implementation, _, device = accuracy_backend
    N, D = sum(lengths_list), 8
    # Row i is filled with i so any misplaced token is visible in the diff.
    x = torch.arange(N, device=device, dtype=torch.float32)[:, None].expand(N, D).contiguous()
    lengths = torch.tensor(lengths_list, device=device)

    packed = pack_seq(x, lengths, implementation=implementation)
    out = F.unpack_seq(packed, lengths, implementation=implementation)

    assert torch.equal(out, x)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.accuracy
@requires_pack_seq
def test_pack_unpack_roundtrip_index_encoded_zero_length(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [3, 0, 4, 0, 2]
    N, D = sum(lengths_list), 8
    # Row i is filled with i so a shared prefix-sum bug on the empty sequences
    # cannot cancel out between pack and unpack.
    x = torch.arange(N, device=device, dtype=torch.float32)[:, None].expand(N, D).contiguous()
    lengths = torch.tensor(lengths_list, device=device)

    packed = pack_seq(x, lengths, implementation=implementation)
    out = F.unpack_seq(packed, lengths, implementation=implementation)

    assert torch.equal(out, x)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.accuracy
@requires_pack_seq
def test_unpack_pack_roundtrip(accuracy_backend, dtype):
    implementation, _, device = accuracy_backend
    lengths_list = [7, 5, 3, 9]
    B, Lmax, D = len(lengths_list), max(lengths_list), 16
    packed = torch.randn(B, Lmax, D, device=device, dtype=dtype)
    lengths = torch.tensor(lengths_list, device=device)

    out = pack_seq(
        F.unpack_seq(packed, lengths, implementation=implementation),
        lengths,
        pad_value=0,
        implementation=implementation,
    )

    assert out.shape == packed.shape
    for b, length in enumerate(lengths_list):
        assert_close(out[b, :length], packed[b, :length], rtol=0, atol=0)
        if length < Lmax:
            assert torch.all(out[b, length:] == 0)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.accuracy
@requires_pack_seq
def test_pack_unpack_roundtrip_uint8(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [7, 5, 3, 9]
    # Keep valid bytes in [1, 255] so none can collide with the 0 pad.
    x = torch.randint(1, 256, (sum(lengths_list), 16), device=device, dtype=torch.uint8)
    lengths = torch.tensor(lengths_list, device=device)

    packed = pack_seq(x, lengths, pad_value=0, implementation=implementation)
    out = F.unpack_seq(packed, lengths, implementation=implementation)

    assert torch.equal(out, x)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.accuracy
@requires_pack_seq
def test_pack_unpack_roundtrip_strided(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [7, 5, 3, 9]
    base = torch.randn(sum(lengths_list), 32, device=device, dtype=torch.float16)
    x = base[:, ::2]
    assert not x.is_contiguous()
    lengths = torch.tensor(lengths_list, device=device)

    packed = pack_seq(x, lengths, implementation=implementation)
    out = F.unpack_seq(packed, lengths, implementation=implementation)

    assert_close(out, x, rtol=0, atol=0)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("lengths_list", ZERO_LENGTH_PATTERNS)
@pytest.mark.accuracy
def test_unpack_seq_zero_length(accuracy_backend, lengths_list, dtype):
    implementation, _, device = accuracy_backend
    B, Lmax, D = len(lengths_list), max(lengths_list), 16
    packed = torch.randn(B, Lmax, D, device=device, dtype=dtype)
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.unpack_seq(packed, lengths, implementation=implementation)
    expected = F.unpack_seq(packed, lengths, implementation="torch")

    assert actual.shape == (sum(lengths_list), D)
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.accuracy
def test_unpack_seq_skips_zero_length_sequences(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [3, 0, 4]
    B, Lmax, D = len(lengths_list), max(lengths_list), 8
    # Row i is filled with i so a token from the empty sequence is visible.
    packed = torch.arange(B * Lmax * D, device=device, dtype=torch.float32).reshape(B, Lmax, D)
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.unpack_seq(packed, lengths, implementation=implementation)
    expected = torch.cat([packed[0, :3], packed[2, :4]])

    assert actual.shape == (7, D)
    assert torch.equal(actual, expected)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.parametrize("lengths_list", ZERO_LENGTH_PATTERNS)
@pytest.mark.accuracy
@requires_pack_seq
def test_pack_unpack_roundtrip_zero_length(accuracy_backend, lengths_list):
    implementation, _, device = accuracy_backend
    x = torch.randn(sum(lengths_list), 16, device=device, dtype=torch.float16)
    lengths = torch.tensor(lengths_list, device=device)

    packed = pack_seq(x, lengths, implementation=implementation)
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
@pytest.mark.accuracy
def test_unpack_seq_non_contiguous_lengths(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [3, 0, 4, 2]
    storage = torch.empty(2 * len(lengths_list), device=device, dtype=torch.int32)
    storage[::2] = torch.tensor(lengths_list, device=device)
    lengths = storage[::2]
    assert not lengths.is_contiguous()
    packed = torch.randn(4, 4, 16, device=device, dtype=torch.float16)

    actual = F.unpack_seq(packed, lengths, implementation=implementation)
    expected = F.unpack_seq(packed, lengths, implementation="torch")

    assert actual.shape == (9, 16)
    assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.unpack_seq")
@pytest.mark.accuracy
def test_unpack_seq_empty_4d(accuracy_backend):
    implementation, _, device = accuracy_backend
    lengths_list = [0, 0]
    packed = torch.randn(2, 0, 4, 16, device=device, dtype=torch.float16)
    lengths = torch.tensor(lengths_list, device=device)

    actual = F.unpack_seq(packed, lengths, implementation=implementation)
    expected = F.unpack_seq(packed, lengths, implementation="torch")

    assert actual.shape == (0, 4, 16)
    assert actual.numel() == 0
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
    # Explicit int64 so the empty case exercises the size check, not the dtype check.
    lengths = torch.tensor(lengths_list, dtype=torch.int64)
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
