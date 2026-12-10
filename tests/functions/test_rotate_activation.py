import pytest
import torch

from mojo_opset import functions
from tests._checks import assert_dual_close

ROTATE_SHAPES = [
    (batch, tokens, heads, dim)
    for batch in (2, 8, 32)
    for tokens in (1, 2048)
    for heads in (1, 32)
    for dim in (128, 1024)
]


def _rotation(implementation):
    if implementation not in (None, "torch"):
        pytest.skip("RotateActivation has only the explicit Torch reference provider")
    return lambda x: functions.rotate_activation(x, implementation=implementation)


def _reference(x):
    dim = x.shape[-1]
    matrix = x.new_ones((1, 1))
    for _ in range(dim.bit_length() - 1):
        matrix = torch.cat((torch.cat((matrix, matrix), 1), torch.cat((matrix, -matrix), 1)), 0)
    return torch.nn.functional.linear(x, matrix) * dim**-0.5


@pytest.mark.api("functions.rotate_activation")
@pytest.mark.parametrize("shape", ROTATE_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.accuracy
def test_rotate_activation_accuracy(accuracy_backend, shape, dtype):
    implementation, _, device = accuracy_backend
    function = _rotation(implementation)
    x = torch.randn(shape, device=device, dtype=dtype)
    actual = function(x)
    g_dt = torch.float64 if dtype == torch.float32 else torch.float32
    baseline = functions.rotate_activation(x.cpu(), implementation="torch")
    golden = _reference(x.cpu().to(g_dt))
    assert_dual_close(actual, baseline, golden, dtype, allow_fp32_golden=(g_dt == torch.float32))
