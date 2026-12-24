"""950PR TLA TopK, including short tails and exact recovery after filter overflow."""

import pytest
import torch

from mojo_opset import functions

pytestmark = [pytest.mark.accuracy, pytest.mark.api("functions.topk_infer")]


@pytest.mark.parametrize(
    "rows,n,k",
    [
        (8, 640, 8),
        (64, 8192, 512),
        (8, 131072, 512),
        (8, 65536, 1024),
        (4, 65536, 513),
        (4, 32768, 4096),
        (1, 1048576, 512),
    ],
)
def test_topk_tla_bf16(accuracy_backend, rows, n, k):
    device = _device(accuracy_backend)
    x = torch.randn(rows, n, dtype=torch.bfloat16)
    ordered = k == 513
    v, i = functions.topk_infer(x.to(device), k, sorted_index=ordered, return_value=rows > 1, implementation="tla")
    idx = i.cpu().long()
    selected = x.gather(1, idx)
    assert torch.equal(selected.sort(descending=True).values, x.topk(k).values)
    assert (idx.sort().values.diff(dim=-1) > 0).all()
    assert not ordered or (idx.diff(dim=-1) > 0).all()
    if rows > 1:
        assert torch.equal(v.cpu(), selected)
    else:
        assert v is None


def _device(backend):
    impl, target, device = backend
    if impl != "tla" or not target.startswith("npu.a5"):
        pytest.skip("requires A5 TLA")
    return device


@pytest.mark.parametrize(
    "rows,n,k",
    [
        (5, 640, 8),
        (4097, 640, 8),
        (17, 33, 32),
        (8, 155136, 512),
        (120, 155136, 20),
        (57, 155136, 100),
        (56, 155648, 32),
    ],
)
def test_topk_tla_fp32(accuracy_backend, rows, n, k):
    device = _device(accuracy_backend)
    x = torch.randn(rows, n)
    x[0].fill_(-float("inf"))
    if n > 1024:
        x[1, 65536:69632:64] = 1000  # Overflow one candidate lane.
    else:
        x[1].zero_()
        x[1, ::2] = -0.0
    v, i = functions.topk_infer(x.to(device), k, sorted=True, indices_type=torch.int64, implementation="tla")
    idx = i.cpu()
    assert torch.equal(v.cpu(), x.topk(k).values)
    assert torch.equal(v.cpu().view(torch.int32), x.gather(1, idx).view(torch.int32))
    assert (idx.sort().values.diff(dim=-1) > 0).all()
    if n <= 1024:
        assert torch.equal(idx, x.argsort(descending=True, stable=True)[:, :k])
