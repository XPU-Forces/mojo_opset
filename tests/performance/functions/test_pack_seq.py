import pytest
import torch

from mojo_opset import functions

# (B, lengths, D)
PACK_WORKLOADS = [
    (256, [8] * 256, 2048),
    (512, [8] * 512, 4096),
    (1024, [8] * 1024, 8192),
    (2048, [4] * 2048, 4096),
]


@pytest.mark.api("functions.pack_seq")
@pytest.mark.parametrize("B,lengths_list,D", PACK_WORKLOADS)
def test_pack_seq(benchmark, perf_environment, B, lengths_list, D):
    _, device, _, implementation = perf_environment

    def factory():
        x = torch.randn(sum(lengths_list), D, device=device, dtype=torch.bfloat16)
        lengths = torch.tensor(lengths_list, device=device)
        return lambda: functions.pack_seq(x, lengths, implementation=implementation)

    benchmark(factory=factory, op="pack_seq", shape=[B, max(lengths_list), D], dtype="bfloat16")
