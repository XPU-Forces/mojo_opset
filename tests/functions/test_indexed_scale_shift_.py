from functools import partial

import pytest
import torch

from mojo_opset import functions
from tests._checks import assert_dual_close


MODEL_CASES = [
    pytest.param(16448, 128, (696, 15752), id="t2va-672x384-209-frames"),
    pytest.param(37888, 128, (414, 37474), id="t2va-1344x768-124-frames"),
    pytest.param(63360, 128, (696, 62664), id="t2va-1344x768-209-frames"),
    pytest.param(65344, 128, (2016, 696, 62632), id="fl2va-1344x768-209-frames"),
    pytest.param(16336, 128, (2016, 696, 13624), id="fl2va-ulysses-rank-0"),
    pytest.param(16336, 0, (0, 0, 16336), id="fl2va-ulysses-rank-3"),
]


def make_model_inputs(rows, text_rows, counts, device):
    # Reproduce the seed, packed tables and local index runs of the H3 workload.
    hidden = 5376
    generator = torch.Generator().manual_seed(0)
    x = torch.randn((rows, hidden), generator=generator, dtype=torch.bfloat16).to(device)
    tables = torch.randn((len(counts), 2 * hidden), generator=generator, dtype=torch.bfloat16)
    shift, scale = tables.mul_(0.3).to(device).split(hidden, dim=-1)
    runs = [(len(counts) - 1, text_rows)]
    runs.extend((index, count) for index, count in enumerate(counts[:-1]))
    runs.append((len(counts) - 1, counts[-1] - text_rows))
    indices = torch.tensor([index for index, count in runs for _ in range(count)], dtype=torch.int64, device=device)
    return x, shift, scale, indices


def _check_accuracy(inputs, implementation):
    x, shift, scale, indices = inputs
    original = x.cpu()
    if original is x:
        original = x.clone()
    shift_cpu, scale_cpu, indices_cpu = (tensor.cpu() for tensor in (shift, scale, indices))
    actual = functions.indexed_scale_shift_(*inputs, implementation=implementation)
    assert actual is x

    # Build both CPU references a block at a time, then apply the three
    # Tier 1 metrics to the complete case.
    golden_dtype = torch.float64 if x.dtype == torch.float32 else torch.float32
    baseline = torch.empty(x.shape, dtype=x.dtype)
    golden = torch.empty(x.shape, dtype=golden_dtype)
    for start in range(0, x.shape[0], 4096):
        block = slice(start, start + 4096)
        baseline[block].copy_(original[block])
        functions.indexed_scale_shift_(
            baseline[block], shift_cpu, scale_cpu, indices_cpu[block], implementation="torch"
        )
        x_high = original[block].to(golden_dtype)
        shift_high = shift_cpu.to(golden_dtype)[indices_cpu[block]]
        scale_high = scale_cpu.to(golden_dtype)[indices_cpu[block]]
        golden[block] = x_high * (1.0 + scale_high) + shift_high
    assert_dual_close(actual, baseline, golden, x.dtype, tier=1)


@pytest.mark.api("functions.indexed_scale_shift_")
@pytest.mark.accuracy
@pytest.mark.parametrize("rows,text_rows,counts", MODEL_CASES)
def test_indexed_scale_shift_model_accuracy(accuracy_backend, rows, text_rows, counts):
    implementation, _, device = accuracy_backend
    _check_accuracy(make_model_inputs(rows, text_rows, counts, device), implementation)


@pytest.mark.api("functions.indexed_scale_shift_")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "rows,hidden,conditions,padding,index_stride,dtype,table_dtype",
    [
        pytest.param(69888, 16, 7, 0, 1, torch.bfloat16, torch.bfloat16, id="large-narrow"),
        pytest.param(65535, 16, 7, 0, 1, torch.bfloat16, torch.bfloat16, id="before-grid-boundary"),
        pytest.param(65536, 16, 7, 0, 1, torch.bfloat16, torch.bfloat16, id="at-grid-boundary"),
        pytest.param(0, 16, 1, 0, 1, torch.bfloat16, torch.float32, id="empty-rows"),
        pytest.param(5, 0, 1, 0, 1, torch.bfloat16, torch.float32, id="empty-hidden"),
        pytest.param(1, 1, 1, 0, 1, torch.bfloat16, torch.float32, id="smallest"),
        pytest.param(145, 128, 1, 0, 1, torch.bfloat16, torch.bfloat16, id="repeated-index"),
        pytest.param(33, 1000, 12, 0, 1, torch.bfloat16, torch.float32, id="wide-index-span"),
        pytest.param(17, 257, 3, 31, 2, torch.bfloat16, torch.bfloat16, id="strided-local-gather"),
        pytest.param(63, 1025, 12, 31, 2, torch.float16, torch.float16, id="fp16-wide-index-span"),
        pytest.param(31, 257, 3, 7, 2, torch.float16, torch.float32, id="fp16-fp32-tables"),
        pytest.param(17, 135, 3, 5, 1, torch.float32, torch.float32, id="fp32"),
    ],
)
def test_indexed_scale_shift_edge_accuracy(
    accuracy_backend, rows, hidden, conditions, padding, index_stride, dtype, table_dtype
):
    implementation, _, device = accuracy_backend
    generator = torch.Generator().manual_seed(2026)
    x_storage = (torch.randn((rows, hidden + padding), generator=generator) * 2 + 0.7).to(device, dtype)
    shift = (torch.randn((conditions, hidden + padding), generator=generator) * 0.8 + 0.4).to(device, table_dtype)
    scale = (torch.randn((conditions, hidden + padding), generator=generator) * 0.2 - 0.1).to(device, table_dtype)
    indices = torch.zeros((rows, index_stride), dtype=torch.int64)
    indices[:, 0] = torch.arange(rows) % conditions
    indices = indices.to(device)[:, 0]
    x = x_storage[:, :hidden]
    bias, gain = shift[:, :hidden], scale[:, :hidden]
    padding_before = x_storage[:, hidden:].clone()
    readonly = tuple(tensor.clone() for tensor in (shift, scale, indices))
    _check_accuracy((x, bias, gain, indices), implementation)
    torch.testing.assert_close(x_storage[:, hidden:], padding_before, rtol=0, atol=0)
    for actual, expected in zip((shift, scale, indices), readonly, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.api("functions.indexed_scale_shift_")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_indexed_scale_shift_fullgraph(accuracy_backend, backend):
    implementation, _, device = accuracy_backend
    call = partial(functions.indexed_scale_shift_, implementation=implementation)
    initial = torch.full((3, 7), 2, dtype=torch.bfloat16, device=device)[:, :5]
    shift = torch.full((2, 5), 3, dtype=torch.float32, device=device)
    scale = torch.full_like(shift, 0.5)
    indices = torch.tensor([0, 1, 0], dtype=torch.int64, device=device)
    call(initial.clone(), shift, scale, indices)
    x = initial.clone(memory_format=torch.contiguous_format)
    actual = torch.compile(call, backend=backend, fullgraph=True)(x, shift, scale, indices)
    assert actual is x
    torch.testing.assert_close(x, torch.full_like(x, 6), rtol=0, atol=0)


@pytest.mark.reference
def test_indexed_scale_shift_metadata():
    call = partial(functions.indexed_scale_shift_, implementation="torch")
    x = torch.zeros(2, 5, dtype=torch.bfloat16)
    table = torch.zeros(3, 5)
    indices = torch.zeros(2, dtype=torch.int64)
    with pytest.raises(ValueError, match="int64"):
        call(x, table, table, indices.int())
    with pytest.raises(ValueError, match="nonoverlapping"):
        call(x[:1].expand_as(x), table, table, indices)
    with pytest.raises(ValueError, match="unit column stride"):
        call(torch.zeros(2, 10, dtype=x.dtype)[:, ::2], table, table, indices)
