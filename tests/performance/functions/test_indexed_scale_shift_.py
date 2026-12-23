import pytest
import torch

from mojo_opset import functions
from tests.functions.test_indexed_scale_shift_ import MODEL_CASES
from tests.functions.test_indexed_scale_shift_ import make_model_inputs


SCALE_RANGE = (-0.5, -0.1)


@pytest.mark.api("functions.indexed_scale_shift_")
@pytest.mark.parametrize("rows,text_rows,counts", MODEL_CASES)
def test_indexed_scale_shift(benchmark, perf_environment, rows, text_rows, counts):
    _, device, _, implementation = perf_environment

    def factory():
        x, shift, scale, indices = make_model_inputs(rows, text_rows, counts, device)
        # Keep repeated in-place updates bounded (0.5 <= 1 + scale <= 0.9).
        # Copy into the packed view to preserve its row stride.
        generator = torch.Generator().manual_seed(42)
        scale.copy_(torch.empty(scale.shape).uniform_(*SCALE_RANGE, generator=generator))
        return lambda: functions.indexed_scale_shift_(x, shift, scale, indices, implementation=implementation)

    benchmark(
        factory=factory,
        op="indexed_scale_shift_",
        shape=(rows, 5376),
        text_rows=text_rows,
        condition_counts=counts,
        scale_range=SCALE_RANGE,
        dtype="bfloat16",
        phase="forward",
    )
