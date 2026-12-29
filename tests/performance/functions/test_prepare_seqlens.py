"""Kernel-time benchmarks for prepare_lens / cu_seqlens from a padded mask."""

import pytest
import torch

from mojo_opset import functions

LENS_CASES = [
    (1, 1024),
    (32, 4096),
    (256, 8192),
    (512, 8192),
    (1024, 16384),
    (2048, 4096),
]

CU_CASES = [
    (1, 1024),
    (32, 4096),
    (256, 8192),
    (512, 8192),
    (1024, 16384),
    (2048, 4096),
]


@pytest.mark.api("functions.prepare_lens_from_mask")
@pytest.mark.parametrize("B,T", LENS_CASES)
def test_prepare_lens_from_mask_perf(benchmark, perf_environment, B, T):
    _, device, _, implementation = perf_environment
    mask = torch.rand(B, T, device=device) > 0.5

    def factory():
        return lambda: functions.prepare_lens_from_mask(mask, implementation=implementation)

    benchmark(factory=factory, op="prepare_lens_from_mask", shape=[B, T], dtype="bool")


@pytest.mark.api("functions.prepare_cu_seqlens_from_mask")
@pytest.mark.parametrize("B,T", CU_CASES)
def test_prepare_cu_seqlens_from_mask_perf(benchmark, perf_environment, B, T):
    _, device, _, implementation = perf_environment
    mask = torch.rand(B, T, device=device) > 0.5

    def factory():
        return lambda: functions.prepare_cu_seqlens_from_mask(mask, implementation=implementation)

    benchmark(factory=factory, op="prepare_cu_seqlens_from_mask", shape=[B, T], dtype="bool")
