import hashlib
import inspect

import pytest

from mojo_opset import functions as F
from tests.functions.test_mhc_coefficients import PERF_CASES
from tests.functions.test_mhc_coefficients import case_name
from tests.functions.test_mhc_coefficients import make_inputs

# The benchmark harness hashes this file, while make_inputs lives in the shared test module.
_INPUT_GENERATOR_SHA256 = hashlib.sha256(inspect.getsource(make_inputs).encode()).hexdigest()


@pytest.mark.api("functions.mhc_coefficients")
@pytest.mark.parametrize("case", PERF_CASES, ids=case_name)
def test_mhc_coefficients(benchmark, perf_environment, case):
    _, device, _, implementation = perf_environment
    shape, dtype, seed, rms_norm_eps, wide_range = case

    def factory():
        inputs = tuple(tensor.to(device) for tensor in make_inputs(case))
        return lambda: F.mhc_coefficients(*inputs, rms_norm_eps, implementation=implementation)

    benchmark(
        factory=factory,
        op="mhc_coefficients",
        shape=list(shape),
        dtype=str(dtype).removeprefix("torch."),
        seed=seed,
        wide_range=wide_range,
        input_generator_sha256=_INPUT_GENERATOR_SHA256,
        rms_norm_eps=rms_norm_eps,
        phase="forward",
    )
