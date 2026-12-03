from functools import partial

import pytest
import torch

from mojo_opset import functions
from mojo_opset import modules
from tests._checks import assert_close
from tests._checks import assert_dual_close
from tests._checks import check_dual_reference

ROTARY_CASES = [
    (batch, dim, mode)
    for batch in (1, 6)
    for dim in (32, 48, 64, 88, 96, 128)
    for mode in ("padding_prefill", "varlen_prefill", "decode")
]


VISION_GRIDS = [((4, 4),), ((8, 6),), ((8, 8), (4, 6))]


def make_rotary_case(case, device):
    batch, dim, mode = case
    tokens, max_length = 2048, 32768
    options = {}
    if mode == "padding_prefill":
        x = torch.randn(batch, tokens, 256, device=device)
    elif mode == "decode":
        x = torch.randn(batch, 256, device=device)
        options["position_ids"] = torch.randint(max_length, (batch,), device=device, dtype=torch.int32)
    else:
        lengths = torch.randint((tokens + 1) // 2, tokens + 1, (batch,), device=device, dtype=torch.int32)
        options["cu_q_lens"] = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
        options["total_seq_lens"] = (
            torch.randint(0, max_length - tokens, (batch,), device=device, dtype=torch.int32) + lengths
        )
        x = torch.randn(int(lengths.sum()), 256, device=device)
    return x, options


def _rotary(dim, device, implementation, cached=True):
    table = modules.RoPECosSin(
        10000.0, dim, init_max_length=32768 if cached else None, implementation=implementation, device=device
    )
    return partial(
        functions.rope_cos_sin, inv_freq=table.inv_freq, cos=table.cos, sin=table.sin, implementation=implementation
    )


def _rotary_fp64(dim, cached=True):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    if cached:
        freqs = torch.outer(torch.arange(32768, dtype=torch.float64), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
    else:
        cos, sin = None, None
    return partial(functions.rope_cos_sin, inv_freq=inv_freq, cos=cos, sin=sin, implementation="torch")


@pytest.mark.api("functions.rope_cos_sin")
@pytest.mark.parametrize("case", ROTARY_CASES)
@pytest.mark.accuracy
def test_rope_cos_sin_accuracy(accuracy_backend, case):
    implementation, _, device = accuracy_backend
    x, options = make_rotary_case(case, device)
    actual = _rotary(case[1], device, implementation)(x, **options)
    baseline = _rotary(case[1], "cpu", "torch")(x.cpu(), **{k: v.cpu() for k, v in options.items()})
    golden = _rotary_fp64(case[1])(x.cpu().double(), **{k: v.cpu() for k, v in options.items()})
    dynamic_cpu = _rotary(case[1], "cpu", "torch", cached=False)(x.cpu(), **{k: v.cpu() for k, v in options.items()})
    assert_dual_close(actual, baseline, golden, torch.float32)
    assert_close(baseline, dynamic_cpu, rtol=1e-5, atol=1e-5)


@pytest.mark.api("functions.vision_rope_cos_sin_2d")
@pytest.mark.parametrize("grid", VISION_GRIDS)
@pytest.mark.accuracy
def test_vision_rope_cos_sin_2d_accuracy(accuracy_backend, grid):
    implementation, _, device = accuracy_backend
    grid_hw = torch.tensor(grid, device=device, dtype=torch.int32)
    table = modules.VisionRoPECosSin2D(rope_dim=64, adapooling_factor=2, device=device, implementation=implementation)
    inv_freq_fp64 = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float64) / 32))
    check_dual_reference(
        lambda inv, *, implementation: functions.vision_rope_cos_sin_2d(
            inv, grid_hw, 64, 2, implementation=implementation
        ),
        (table.inv_freq,),
        implementation=implementation,
        backward=False,
        golden_fn=lambda _: functions.vision_rope_cos_sin_2d(inv_freq_fp64, grid_hw.cpu(), 64, 2, implementation="torch"),
    )
