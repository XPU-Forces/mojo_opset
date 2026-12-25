"""Single-token paged KDA, including the mutable state pool."""

import pytest
import torch

from mojo_opset import functions
from tests._checks import _cpu_copy
from tests._checks import assert_bitwise_equal
from tests._checks import assert_dual_close
from tests._checks import comparison_dtype
from tests._checks import resolve_golden_dtype
from tests._fused_recurrent_kda import CASES
from tests._fused_recurrent_kda import make_inputs


@pytest.mark.api("functions.fused_recurrent_kda_infer")
@pytest.mark.accuracy
@pytest.mark.bitwise
@pytest.mark.parametrize("case", CASES, ids=[f"D{i}" for i in range(1, 7)])
def test_fused_recurrent_vllm_decode(accuracy_backend, case):
    implementation, _, device = accuracy_backend
    inputs = make_inputs(case, device)
    pool = inputs["initial_state"]
    slots = inputs["ssm_state_indices"].cpu().long()
    unused = torch.ones(pool.size(0), dtype=torch.bool)
    unused[slots] = False
    dtype = comparison_dtype(inputs.values())

    def execute(kwargs, impl):
        output, state = functions.fused_recurrent_kda_infer(**kwargs, implementation=impl)
        assert state is kwargs["initial_state"]
        return output.cpu(), state.cpu()

    def candidate():
        return execute(dict(inputs, initial_state=pool.clone()), implementation)

    output, state = candidate()
    assert_bitwise_equal(state[unused], pool.cpu()[unused], phase="untouched slots")
    baseline = execute(_cpu_copy(inputs), "torch")
    golden = execute(_cpu_copy(inputs, golden_dtype=resolve_golden_dtype(dtype)), "torch")
    assert_dual_close(output, baseline[0], golden[0], dtype, name="output")
    assert_dual_close(state[slots], baseline[1][slots], golden[1][slots], dtype, name="updated slots")
    assert_bitwise_equal(candidate(), (output, state), phase="repeat")
    with torch.autocast(device_type=pool.device.type, dtype=dtype):
        amp = candidate()
    assert_bitwise_equal(amp, (output, state), phase="autocast")
