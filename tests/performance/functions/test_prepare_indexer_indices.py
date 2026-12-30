"""prepare_indexer_indices performance cases (production shapes; with and without lengths_output)."""

import pytest
import torch

from mojo_opset import functions


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.parametrize(
    "num_tokens,top_k,compress_ratio",
    [
        (1, 2048, 2),
        (32, 2048, 2),
        (64, 2048, 2),
        (256, 2048, 2),
        (512, 2048, 2),
        (2048, 2048, 2),
        (4096, 2048, 2),
        (8192, 2048, 2),
        (2048, 2048, 1),
        (256, 128, 2),
    ],
)
def test_prepare_indexer_indices(benchmark, perf_environment, num_tokens, top_k, compress_ratio):
    _, device, _, implementation = perf_environment

    def factory():
        selected = torch.randint(-1, top_k * compress_ratio, (num_tokens, top_k), dtype=torch.int32, device=device)
        positions = torch.full((num_tokens,), top_k * compress_ratio - 1, dtype=torch.int64, device=device)
        lengths = torch.empty(num_tokens, 1, dtype=torch.int32, device=device)
        return lambda: functions.prepare_indexer_indices(
            selected, positions, compress_ratio, lengths_output=lengths, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="prepare_indexer_indices",
        num_tokens=num_tokens,
        top_k=top_k,
        compress_ratio=compress_ratio,
        dtype="int32",
        phase="forward",
    )


@pytest.mark.api("functions.prepare_indexer_indices")
@pytest.mark.parametrize("num_tokens,top_k,compress_ratio", [(256, 2048, 2)])
def test_prepare_indexer_indices_output_only(benchmark, perf_environment, num_tokens, top_k, compress_ratio):
    """No lengths_output: the output buffer doubles as the lengths sink with writes disabled."""
    _, device, _, implementation = perf_environment

    def factory():
        selected = torch.randint(-1, top_k * compress_ratio, (num_tokens, top_k), dtype=torch.int32, device=device)
        positions = torch.full((num_tokens,), top_k * compress_ratio - 1, dtype=torch.int64, device=device)
        output = torch.empty(num_tokens, top_k, dtype=torch.int32, device=device)
        return lambda: functions.prepare_indexer_indices(
            selected, positions, compress_ratio, output, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="prepare_indexer_indices",
        num_tokens=num_tokens,
        top_k=top_k,
        compress_ratio=compress_ratio,
        dtype="int32",
        phase="forward",
    )
