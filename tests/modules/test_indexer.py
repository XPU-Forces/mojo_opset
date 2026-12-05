import pytest
import torch

from mojo_opset import modules
from tests._checks import check_dual_reference

INDEXER_SHAPES = [
    (8, 1024, 1024, 64, 64),
    (128, 256, 256, 64, 128),
    (24, 1024, 1024, 128, 128),
    (24, 1, 16384, 128, 128),
]


def make_indexer_case(shape, dtype, device):
    batch, q_len, k_len, heads, dim = shape
    return (
        torch.randn(batch, q_len, heads, dim, device=device, dtype=dtype),
        torch.randn(batch, q_len, heads, device=device, dtype=torch.float32),
        torch.randn(batch, k_len, dim, device=device, dtype=dtype),
        torch.randn(batch, k_len, device=device, dtype=torch.float32),
    )


def _lightning_fp64(query, query_scale, key, key_scale=None):
    b, m, h, _ = query.shape
    n = key.shape[1]
    qs = query_scale.to(torch.float64)
    ks = torch.ones((b, n), dtype=torch.float64) if key_scale is None else key_scale.to(torch.float64).expand(b, n)
    out = torch.zeros((b, m, n), dtype=torch.float64)
    for bi in range(b):
        for m0 in range(0, m, 256):
            m1 = min(m0 + 256, m)
            dot = torch.matmul(query[bi, m0:m1].to(torch.float64), key[bi].to(torch.float64).T).relu_()
            dot.mul_(qs[bi, m0:m1].unsqueeze(-1))
            out[bi, m0:m1] = dot.sum(dim=1).mul_(ks[bi])
    return out


@pytest.mark.api("modules.LightningIndexer", ops=["lightning_indexer"])
@pytest.mark.parametrize("shape", INDEXER_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.accuracy
def test_lightning_indexer_accuracy(accuracy_backend, shape, dtype):
    implementation, _, device = accuracy_backend
    inputs = make_indexer_case(shape, dtype, device)
    check_dual_reference(
        lambda *xs, implementation: modules.LightningIndexer(implementation=implementation)(*xs),
        inputs,
        implementation=implementation,
        backward=False,
        golden_fn=_lightning_fp64 if dtype == torch.float32 else None,
    )
