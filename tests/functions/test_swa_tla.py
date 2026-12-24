"""TLA SWA provider tests using the public autograd entry point."""

from functools import partial

import pytest
import torch

from mojo_opset import functions
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference


def _case(backend, lengths):
    implementation, target, device = backend
    if implementation != "tla" or not target.startswith("npu.a5"):
        pytest.skip("requires an A5 TLA runtime")
    q, k, v = (
        torch.randn(sum(lengths), h, 128, dtype=torch.bfloat16, device=device, requires_grad=True) for h in (4, 2, 2)
    )
    cu = torch.tensor([0, *lengths], device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return q, k, v, cu, cu.clone()


@pytest.mark.api("functions.swa")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "lengths,window,interleave",
    [
        ([128], 31, True),
        ([127, 127, 127], 7, False),
        ([1024], 1023, False),
        ([1153, 1153], 1023, True),
        ([256, 256], 1023, False),
        ([129, 257], 81, True),
        ([1, 3, 127], 0, False),
    ],
)
def test_swa_tla_accuracy(accuracy_backend, lengths, window, interleave):
    inputs = _case(accuracy_backend, lengths)
    call = partial(functions.swa, local_window_size=window, global_window_size=4, gqa_interleave=interleave)
    check_dual_reference(call, inputs, implementation="tla", tier=2)


@pytest.mark.api("functions.swa")
@pytest.mark.bitwise
@pytest.mark.parametrize("interleave", [False, True])
@pytest.mark.parametrize("radius", [255, 1023])
def test_swa_tla_bitwise(accuracy_backend, interleave, radius):
    inputs = _case(accuracy_backend, [513, 513])
    call = partial(
        functions.swa, local_window_size=radius, global_window_size=4, gqa_interleave=interleave, implementation="tla"
    )
    assert_repeatable(call, inputs)


@pytest.mark.api("functions.swa")
def test_swa_tla_compile(accuracy_backend):
    from mojo_opset import preload
    from tests._compile import compile_fullgraph

    inputs = _case(accuracy_backend, [127, 129])
    q, k, v, cu, _ = inputs
    preload("swa", implementation="tla")

    def run(q, k, v, cu):
        return functions.swa(q, k, v, cu, cu, local_window_size=63, global_window_size=4, implementation="tla")

    try:
        expected = run(q, k, v, cu)
        actual = compile_fullgraph(run)(q, k, v, cu)
        grad = torch.randn_like(expected)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (q, k, v), grad),
            torch.autograd.grad(expected, (q, k, v), grad),
            rtol=0,
            atol=0,
        )
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.swa")
def test_swa_tla_metadata(accuracy_backend):
    q, k, v, cq, ck = _case(accuracy_backend, [128, 128])
    run = partial(functions.swa, local_window_size=31, global_window_size=4, implementation="tla")
    out = run(q, k, v, cq, ck)
    ck[1] = 1
    with pytest.raises(NotImplementedError, match="matching"):
        run(q, k, v, cq, ck)
    with pytest.raises(RuntimeError, match="modified"):
        out.sum().backward()
    with pytest.raises(ValueError, match="start at zero"):
        run(q, k, v, cq[1:], cq[1:])
    with pytest.raises(ValueError, match="int32"):
        run(q, k, v, cq.long(), cq.long())
    with pytest.raises(ValueError, match="contiguous"):
        run(q[:, :2], k, v, cq, cq)
    # Empty sequences, including completely empty batches, have no query rows.
    padded = torch.tensor([0, 128, 128, 256], device=cq.device, dtype=cq.dtype)
    torch.testing.assert_close(run(q, k, v, padded, padded), out, rtol=0, atol=0)
    empty = torch.zeros_like(cq)
    x = tuple(t[:0] for t in (q, k, v))
    out = run(*x, empty, empty)
    assert out.shape == x[0].shape
    assert all(grad.numel() == 0 for grad in torch.autograd.grad(out, x, out))
