import pytest
import torch

from mojo_opset import functions
from mojo_opset import modules
from mojo_opset.kernels.torch.convolution import causal_conv1d_update_state_infer_fwd
from tests._checks import assert_close
from tests._checks import assert_dual_close


@pytest.mark.api("modules.CausalConv1dUpdateStateInfer", ops=["causal_conv1d_update_state_infer"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.accuracy
def test_causal_conv1d_update_state_infer_accuracy(accuracy_backend, dtype):
    implementation, _, device = accuracy_backend
    x = torch.randn(2, 64, 3, device=device, dtype=dtype)
    state = torch.randn(2, 64, 4, device=device, dtype=dtype)
    reference_state = state.cpu().clone()
    golden_dt = torch.float64 if dtype == torch.float32 else torch.float32
    golden_state = state.cpu().to(golden_dt).clone()
    weight = torch.randn(64, 4, device=device, dtype=dtype)
    actual = modules.CausalConv1dUpdateStateInfer(implementation=implementation)(x, state, weight)
    baseline = functions.causal_conv1d_update_state_infer(
        x.cpu(), reference_state, weight.cpu(), implementation="torch"
    )
    golden = causal_conv1d_update_state_infer_fwd(
        x.cpu().to(golden_dt), golden_state, weight.cpu().to(golden_dt), None, None
    )
    assert_dual_close(actual, baseline, golden, dtype, allow_fp32_golden=(golden_dt == torch.float32))
    assert_close(state, reference_state.to(state.device), rtol=0, atol=0)
