"""Packed ABI equality against generic stripes and an independent range oracle."""

import random

import pytest
import torch

from mojo_opset.utils.flex_attention_mask import create_flex_block_mask
from mojo_opset.utils.flex_attention_mask import try_create_video_block_mask

FIELDS = (
    "kv_num_blocks",
    "kv_indices",
    "full_kv_num_blocks",
    "full_kv_indices",
    "q_num_blocks",
    "q_indices",
    "full_q_num_blocks",
    "full_q_indices",
    "packed_partial_mask",
    "partial_mask_offsets",
    "partial_block_table",
)


def ranges(videos):
    q, k, cursor = [], [], 0
    for frames in videos:
        start = cursor
        for length in frames:
            end = cursor + length
            q.append((cursor, end))
            k.append((start, end))
            cursor = end
    return torch.tensor(q, dtype=torch.int32), torch.tensor(k, dtype=torch.int32), cursor


def dense_oracle(q, k, total):
    mask = torch.zeros((total, total), dtype=torch.bool)
    for (qs, qe), (ks, ke) in zip(q.tolist(), k.tolist()):
        mask[qs:qe, ks:ke] = True
    return mask


def unpack(mask):
    total = mask.seq_lengths[0]
    qs, ks = mask.BLOCK_SIZE
    table = mask.partial_block_table
    dense = torch.zeros((table.shape[0] * qs, table.shape[1] * ks), dtype=torch.bool)
    for row in range(table.shape[0]):
        for col in range(table.shape[1]):
            if (mask.full_kv_indices[0, 0, row, : mask.full_kv_num_blocks[0, 0, row]] == col).any():
                tile = True
            elif table[row, col] >= 0:
                tile = mask.packed_partial_mask[table[row, col]]
            else:
                tile = False
            dense[row * qs : (row + 1) * qs, col * ks : (col + 1) * ks] = tile
    assert not dense[total:, :].any() and not dense[:, total:].any()
    return dense[:total, :total]


@pytest.mark.parametrize(
    "videos,block_size",
    [
        ([[128]], 128),
        ([[256, 128]], 128),
        ([[1, 3, 0, 7], [2, 1]], 4),
        ([[1, 3, 0, 7], [2, 1]], (4, 8)),
        ([[129, 127], [257, 0, 3]], 128),
        ([[1], [1], [1]], 4),
        ([[0, 0, 19], [0, 5]], (4, 8)),
    ],
)
def test_exact_packed_abi(videos, block_size):
    q, k, total = ranges(videos)
    oracle = dense_oracle(q, k, total)
    expected = create_flex_block_mask(
        lambda b, h, qi, ki: oracle[qi, ki],
        Q_LEN=total,
        KV_LEN=total,
        device="cpu",
        BLOCK_SIZE=block_size,
        stripe_q_blocks=1,
    )
    actual = try_create_video_block_mask(q, k, total, "cpu", BLOCK_SIZE=block_size, tiles_per_chunk=2)
    assert actual.seq_lengths == expected.seq_lengths
    assert actual.BLOCK_SIZE == expected.BLOCK_SIZE
    for field in FIELDS:
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0, msg=field)
    assert torch.equal(unpack(actual), oracle)


def test_random_ragged_ranges():
    rng = random.Random(20261024)
    for _ in range(24):
        videos = [[rng.randrange(20) for _ in range(rng.randrange(1, 6))] for _ in range(rng.randrange(1, 5))]
        q, k, total = ranges(videos)
        if total:
            actual = try_create_video_block_mask(q, k, total, "cpu", BLOCK_SIZE=(8, 4), tiles_per_chunk=3)
            assert torch.equal(unpack(actual), dense_oracle(q, k, total))


def test_unsupported_layouts_and_host_hints(monkeypatch):
    for q, k, total in (
        ([[0, 3], [4, 7]], [[0, 3], [0, 7]], 7),
        ([[0, 4], [3, 7]], [[0, 4], [0, 7]], 7),
        ([[0, 3], [3, 7]], [[0, 3], [1, 7]], 7),
        ([[0, 3]], [[0, 2]], 3),
        ([[0, 3]], [[0, 3]], 4),
        ([[0, 3]], [[0, 3]], 2),
        ([[0, 3], [3, 5], [5, 7]], [[0, 3], [3, 5], [0, 7]], 7),
        ([[0, 0]], [[0, 0]], 0),
    ):
        assert try_create_video_block_mask(torch.tensor(q), torch.tensor(k), total, "cpu") is None

    float_q = torch.tensor([[0.0, 2.5]])
    assert try_create_video_block_mask(float_q, float_q, 3, "cpu") is None

    q_hint, k_hint, total_hint = ranges([[7, 3], [2, 9]])
    q_hint._mojo_host_ranges = tuple(map(tuple, q_hint.tolist()))
    k_hint._mojo_host_ranges = tuple(map(tuple, k_hint.tolist()))

    def unexpected(*args, **kwargs):
        raise AssertionError("host hints must avoid tensor scalar/range reads")

    monkeypatch.setattr(torch.Tensor, "item", unexpected)
    monkeypatch.setattr(torch.Tensor, "tolist", unexpected)
    result = try_create_video_block_mask(q_hint, k_hint, total_hint, "cpu", BLOCK_SIZE=4)
    assert result.seq_lengths == (total_hint, total_hint)
