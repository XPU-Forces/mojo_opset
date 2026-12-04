import pytest

from mojo_opset import functions as F
from tests.functions.test_mhc_coefficients import PERF_CASES
from tests.functions.test_mhc_coefficients import case_name
from tests.functions.test_mhc_coefficients import make_inputs


@pytest.mark.api("functions.mhc_coefficients")
@pytest.mark.parametrize("case", PERF_CASES, ids=case_name)
def test_mhc_coefficients(benchmark, perf_environment, case):
    _, device, _, implementation = perf_environment
    shape, dtype, _, rms_norm_eps, _ = case

    def factory():
        inputs = tuple(tensor.to(device) for tensor in make_inputs(case))
        return lambda: F.mhc_coefficients(*inputs, rms_norm_eps, implementation=implementation)

    benchmark(
        factory=factory,
        op="mhc_coefficients",
        shape=list(shape),
        dtype=str(dtype).removeprefix("torch."),
        rms_norm_eps=rms_norm_eps,
        phase="forward",
    )
