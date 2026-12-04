from functools import partial

import pytest

from mojo_opset import functions
from tests.functions.test_indexed_scale_shift_ import MODEL_CASES
from tests.functions.test_indexed_scale_shift_ import make_model_inputs
from tests.performance._workload import StatefulWorkload


@pytest.mark.api("functions.indexed_scale_shift_")
@pytest.mark.parametrize("rows,text_rows,counts", MODEL_CASES)
def test_indexed_scale_shift(benchmark, perf_environment, rows, text_rows, counts):
    _, device, _, implementation = perf_environment

    def factory():
        pristine, shift, scale, indices = make_model_inputs(rows, text_rows, counts, device)
        x = pristine.clone()
        return StatefulWorkload(
            partial(functions.indexed_scale_shift_, x, shift, scale, indices, implementation=implementation),
            partial(x.copy_, pristine),
        )

    benchmark(
        factory=factory, op="indexed_scale_shift_", rows=rows, hidden=5376,
        condition_counts=counts, dtype="bfloat16", phase="forward",
    )
