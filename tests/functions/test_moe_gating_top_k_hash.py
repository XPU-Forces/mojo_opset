import pytest
import torch

from mojo_opset import functions
from tests._checks import assert_close


def _case(rows, experts, k, vocab, dtype, device):
    x = torch.randn(rows, experts, device=device, dtype=dtype)
    input_ids = torch.randint(0, vocab, (rows,), device=device)
    tid2eid = torch.randint(0, experts, (vocab, k), device=device, dtype=torch.int32)
    return x, input_ids, tid2eid


@pytest.mark.api("functions.moe_gating_top_k_hash")
@pytest.mark.parametrize("rows", [1, 32])
@pytest.mark.parametrize("norm_type", [0, 1, 2])
@pytest.mark.parametrize("out_flag", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.accuracy
def test_moe_gating_top_k_hash_accuracy(accuracy_backend, rows, norm_type, out_flag, dtype):
    implementation, _, device = accuracy_backend
    experts, k, vocab = 256, 6, 64
    x, input_ids, tid2eid = _case(rows, experts, k, vocab, dtype, device)
    actual = functions.moe_gating_top_k_hash(
        x, k, input_ids, tid2eid, routed_scaling_factor=1.5, norm_type=norm_type,
        out_flag=out_flag, implementation=implementation,
    )
    expected = functions.moe_gating_top_k_hash(
        x, k, input_ids, tid2eid, routed_scaling_factor=1.5, norm_type=norm_type,
        out_flag=out_flag, implementation="torch",
    )
    assert_close(actual[0], expected[0], dtype)
    assert_close(actual[1], expected[1], rtol=0, atol=0)
    if out_flag:
        assert_close(actual[2], expected[2], torch.float32)
    else:
        assert actual[2] is None and expected[2] is None
