"""A5 tiled selection, original indices and small-axis tie breaking."""

import pytest
import torch

from mojo_opset import functions


def _device(backend):
    impl, target, device = backend
    if impl != "tla" or not target.startswith("npu.a5"):
        pytest.skip("requires A5 TLA")
    return device


@pytest.mark.api("functions.topk_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize("n,k", [(33, 32), (640, 8), (641, 16), (1024, 32), (155136, 20)])
def test_topk_tla_fp32(accuracy_backend, n, k):
    device = _device(accuracy_backend)
    x = torch.randint(-5, 6, (16, n)).float()
    x[0].fill_(-float("inf"))
    x[1, ::2] = float("inf")
    x[2, ::2] = -0.0
    x[2, 1::2] = 0.0
    v, i = functions.topk_infer(x.to(device), k, sorted=True, indices_type=torch.int64, implementation="tla")
    vals, ids = x.sort(descending=True, stable=True)
    assert torch.equal(v.cpu(), vals[:, :k])
    assert torch.equal(x.gather(1, i.cpu()), v.cpu())
    assert (i.cpu().sort().values.diff(dim=-1) > 0).all()
    if n <= 1024:
        assert torch.equal(i.cpu(), ids[:, :k])
    assert i.stride(0) % 4 == 0 and v.stride(0) % 8 == 0


@pytest.mark.api("functions.topk_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize("k,order,values", [(513, True, True), (4096, False, True), (512, False, False)])
def test_topk_tla_bf16(accuracy_backend, k, order, values):
    x = torch.randn((4, 32768), dtype=torch.bfloat16)
    x[0].zero_()
    v, i = functions.topk_infer(
        x.to(_device(accuracy_backend)), k, sorted_index=order, return_value=values, implementation="tla"
    )
    idx = i.cpu().long()
    selected = x.gather(1, idx)
    assert torch.equal(selected.sort(descending=True).values, x.topk(k).values)
    assert (idx.sort().values.diff(dim=-1) > 0).all()
    assert i.stride(0) % 8 == 0
    if order:
        assert (idx.diff(dim=-1) > 0).all()
    if values:
        assert torch.equal(v.cpu(), selected) and v.stride(0) % 16 == 0
    else:
        assert v is None


@pytest.mark.api("functions.topk_infer")
def test_topk_tla_compile(accuracy_backend):
    from mojo_opset import preload
    from tests._compile import compile_fullgraph

    device = _device(accuracy_backend)
    x = torch.randn(8, 640, dtype=torch.bfloat16, device=device)
    preload("topk_infer", implementation="tla")

    def fn(x):
        return functions.topk_infer(x, 8, return_value=False, implementation="tla")[1]

    try:
        torch.testing.assert_close(compile_fullgraph(fn)(x), fn(x), atol=0, rtol=0)
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.topk_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize("n,k", [(155136, 20), (155136, 100), (155648, 32)])
def test_topk_tla_filter_repair(accuracy_backend, n, k):
    device = _device(accuracy_backend)
    # Multiple waves share per-program flags. Trigger a repair in either wave
    # while keeping other rows in the same program on the filtered path.
    x = torch.randn(113, n, generator=torch.Generator().manual_seed(73))
    x[0].fill_(-float("inf"))
    x[57].fill_(1)
    x[58, n // 2 :] = float("inf")
    x[112] = torch.arange(n)
    # Overflow one lane even when the total would fit in the candidate buffer.
    x[59, 65536:69632:64] = 1000
    expected = x.topk(k).values
    on_device = x.to(device)
    for _ in range(2):
        v, i = functions.topk_infer(on_device, k, sorted=True, indices_type=torch.int64, implementation="tla")
        idx = i.cpu()
        assert torch.equal(v.cpu(), expected)
        assert torch.equal(x.gather(1, idx), expected)
        assert (idx.sort().values.diff(dim=-1) > 0).all()
        assert i.stride(0) % 4 == 0 and v.stride(0) % 8 == 0
        # A second invocation must recompute flags even with reused allocations.
        on_device = on_device.flip(0)
        x = x.flip(0)
        expected = expected.flip(0)


@pytest.mark.api("functions.topk_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize("n,k", [(8192, 512), (65536, 1024), (131072, 512), (16384, 4096)])
def test_topk_tla_bf16_cutoff(accuracy_backend, n, k):
    device = _device(accuracy_backend)
    x = torch.randint(-3, 4, (8, n), generator=torch.Generator().manual_seed(37)).bfloat16()
    x[0].fill_(-float("inf"))
    x[1, ::2] = -0.0
    x[1, 1::2] = 0.0
    x[2, -k:] = float("inf")
    x[3, : k - 1] = 10
    v, i = functions.topk_infer(x.to(device), k, implementation="tla")
    idx = i.cpu().long()
    assert (idx.sort().values.diff(dim=-1) > 0).all()
    assert torch.equal(v.cpu(), x.gather(1, idx))
    assert torch.equal(v.cpu().float().sort(descending=True).values, x.float().topk(k).values)


@pytest.mark.api("functions.topk_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize("rows", [4, 5, 7, 11, 4096, 4097, 8192])
def test_topk_tla_partial_batch(accuracy_backend, rows):
    device = _device(accuracy_backend)
    x = torch.randint(-3, 4, (rows, 640), generator=torch.Generator().manual_seed(19)).float()
    x[-1, ::2] = -0.0
    x[-1, 1::2] = 0.0
    x[-2].fill_(-float("inf"))
    v, i = functions.topk_infer(x.to(device), 8, sorted=True, indices_type=torch.int64, implementation="tla")
    ids = x.argsort(descending=True, stable=True)[:, :8]
    assert torch.equal(i.cpu(), ids)
    assert torch.equal(v.cpu().view(torch.int32), x.gather(1, ids).view(torch.int32))
