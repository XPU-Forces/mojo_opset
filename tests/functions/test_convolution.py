from functools import partial

import pytest
import torch

from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd

from mojo_opset import functions
from mojo_opset import functions as F
from mojo_opset import preload
from mojo_opset.kernels.torch.convolution import causal_conv1d_update_state_infer_fwd
from tests._checks import assert_dual_close
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference
from tests._compile import compile_fullgraph

from .._checks import assert_close
from .._checks import clone_with_grad

CONVOLUTION_CASES = [
    # batch, tokens, channels, width, activation, bias, residual, dtype, sequences
    (2, 64, 1024, 3, "swish", True, True, torch.float16, None),
    (2, 128, 8192, 4, "swish", False, True, torch.float16, None),
    (2, 64, 8192, 3, "swish", True, False, torch.float16, None),
    (2, 128, 4096, 4, "swish", False, False, torch.float16, None),
    (2, 64, 8192, 3, None, True, False, torch.float16, None),
    (3, 1446, 8192, 4, None, False, False, torch.float16, None),
    (1, 500, 1024, 3, "silu", True, False, torch.float16, 4),
    (1, 1024, 256, 4, "silu", False, False, torch.float16, 3),
    (1, 500, 1024, 3, None, True, False, torch.float16, 4),
    (1, 1024, 1024, 4, None, False, False, torch.float16, 4),
    (1, 8192, 8192, 4, None, False, False, torch.float32, 5),
    (1, 7666, 8192, 4, None, False, False, torch.float32, 3),
    (1, 12291, 8192, 4, None, False, False, torch.bfloat16, 5),
    (1, 12291, 8192, 4, "silu", False, False, torch.bfloat16, 5),
    (1, 11357, 8192, 4, None, False, False, torch.bfloat16, 6),
    (1, 10287, 8192, 4, "silu", False, False, torch.bfloat16, 9),
    (2, 31, 64, 4, "silu", True, False, torch.bfloat16, None),
]


def make_convolution_case(case, device):
    batch, tokens, channels, width, activation, bias, residual, dtype, sequences = case
    generator = torch.Generator().manual_seed(41 if sequences else 42)
    cu = None
    if sequences:
        middle = torch.arange(16, tokens)[torch.randperm(tokens - 16, generator=generator)[: sequences - 1]]
        cu = torch.cat((torch.tensor([0]), middle, torch.tensor([tokens]))).sort().values.to(device)
    generate = torch.randn if (tokens, channels) == (31, 64) else torch.rand
    x = generate(batch, tokens, channels, generator=generator).to(device=device, dtype=dtype).requires_grad_()
    weight = generate(channels, width, generator=generator).to(device=device, dtype=dtype).requires_grad_()
    inputs = [x, weight]
    if bias:
        inputs.append(generate(channels, generator=generator).to(device=device, dtype=dtype).requires_grad_())
    if residual:
        inputs.append(x.detach().clone().requires_grad_())
    upstream = generate(batch, tokens, channels, generator=generator).to(device=device, dtype=dtype)
    return tuple(inputs), dict(activation=activation, cu_seqlens=cu), upstream


UPDATE_LENGTHS = [(1, 4, 4), (2, 3, 4), (17, 8, 3), (257, 4, 4), (3, 0, 1)]
UPDATE_SHAPES = [
    (1, 12291, 8192, 4, "swish"),
    (1, 5000, 2048, 4, "swish"),
    (2, 64, 128, 3, "swish"),
    (2, 128, 128, 4, "swish"),
    (2, 64, 128, 3, None),
    (3, 1446, 256, 4, None),
    (1, 32, 32, 4, None),
]


@pytest.mark.api("functions.causal_conv1d_update_state_infer")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("length,state_length,width", UPDATE_LENGTHS)
@pytest.mark.parametrize("activation", [None, "swish"])
@pytest.mark.accuracy
def test_causal_conv1d_update_state_accuracy(accuracy_backend, dtype, length, state_length, width, activation):
    implementation, _, device = accuracy_backend
    x = torch.randn(2, 17, length, device=device, dtype=dtype)
    state = torch.randn(2, 17, state_length, device=device, dtype=dtype)
    weight = torch.randn(17, width, device=device, dtype=dtype)
    bias = torch.randn(17, device=device, dtype=dtype)
    reference_state = state.cpu().clone()
    golden_dt = torch.float64 if dtype == torch.float32 else torch.float32
    golden_state = state.cpu().to(golden_dt).clone()
    ptr = state.data_ptr()
    for current in (x, x[..., :1]):
        actual = F.causal_conv1d_update_state_infer(
            current, state, weight, bias, activation, implementation=implementation
        )
        baseline = F.causal_conv1d_update_state_infer(
            current.cpu(), reference_state, weight.cpu(), bias.cpu(), activation, implementation="torch"
        )
        golden = causal_conv1d_update_state_infer_fwd(
            current.cpu().to(golden_dt),
            golden_state,
            weight.cpu().to(golden_dt),
            bias.cpu().to(golden_dt),
            activation,
        )
        assert_dual_close(actual, baseline, golden, dtype, allow_fp32_golden=(golden_dt == torch.float32))
        assert_close(state, reference_state.to(state.device), rtol=0, atol=0)
        assert state.data_ptr() == ptr


@pytest.mark.api("functions.causal_conv1d_update_state_infer")
@pytest.mark.parametrize("b,t,d,w,activation", UPDATE_SHAPES)
@pytest.mark.accuracy
def test_causal_conv1d_update_state_shapes(accuracy_backend, b, t, d, w, activation):
    implementation, _, device = accuracy_backend
    x = torch.randn(b, d, t, device=device, dtype=torch.float16)
    state = torch.randn(b, d, w, device=device, dtype=x.dtype)
    reference_state = state.cpu().clone()
    golden_state = state.cpu().float().clone()
    weight = torch.randn(d, w, device=device, dtype=x.dtype)
    actual = F.causal_conv1d_update_state_infer(x, state, weight, activation=activation, implementation=implementation)
    baseline = F.causal_conv1d_update_state_infer(
        x.cpu(), reference_state, weight.cpu(), activation=activation, implementation="torch"
    )
    golden = F.causal_conv1d_update_state_infer(
        x.cpu().float(), golden_state, weight.cpu().float(), activation=activation, implementation="torch"
    )
    assert_dual_close(actual, baseline, golden, x.dtype, allow_fp32_golden=True)
    assert_close(state, reference_state.to(state.device), rtol=0, atol=0)


@pytest.mark.api("functions.causal_conv1d")
@pytest.mark.parametrize("state", [False, True])
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.accuracy
def test_causal_conv1d_options(accuracy_backend, state, varlen, activation):
    _, _, device = accuracy_backend
    x = torch.randn(1 if varlen else 2, 17, 64, device=device)
    w = torch.randn(64, 4, device=device)
    bias = torch.randn(64, device=device)
    residual = torch.randn_like(x)
    h = torch.randn(2, 64, 3, device=device)
    cu = torch.tensor([0, 2, 17], device=device, dtype=torch.int32) if varlen else None

    def run(x, w, bias, residual, h, **selection):
        return F.causal_conv1d(
            x,
            w,
            bias,
            residual=residual,
            initial_state=h,
            output_final_state=state,
            activation=activation,
            cu_seqlens=cu,
            **selection,
        )

    check_dual_reference(run, (x, w, bias, residual, h), implementation=accuracy_backend[0])


@pytest.mark.api("functions.causal_conv1d")
@pytest.mark.accuracy
def test_causal_conv1d_streaming(accuracy_backend):
    implementation, target, device = accuracy_backend
    x = torch.randn(1, 8, 64, device=device, requires_grad=True)
    w = torch.randn(64, 4, device=device, requires_grad=True)
    options = dict(implementation=implementation)
    full, _ = F.causal_conv1d(x, w, **options)
    first, state = F.causal_conv1d(x[:, :2], w, output_final_state=True, **options)
    last, _ = F.causal_conv1d(x[:, 2:], w, initial_state=state, **options)
    assert_close(torch.cat((first, last), 1), full, rtol=1.3e-6, atol=1e-5)
    _, final = F.causal_conv1d(x, w, output_final_state=True, **options)
    grad = torch.autograd.grad(final.sum(), x)[0]
    expected = torch.zeros_like(x)
    expected[:, -3:] = 1
    assert_close(grad, expected, rtol=1.3e-6, atol=1e-5)


@pytest.mark.api("functions.causal_conv1d")
@pytest.mark.accuracy
def test_causal_conv1d_strided_inputs(accuracy_backend):
    device = accuracy_backend[2]
    x = torch.randn(2, 64, 17, device=device).transpose(1, 2)
    weight = torch.randn(4, 64, device=device).transpose(0, 1)
    check_dual_reference(
        F.causal_conv1d, (x, weight), implementation=accuracy_backend[0], activation="silu", output_final_state=True
    )


@pytest.mark.api("functions.causal_conv1d")
@pytest.mark.parametrize("case", CONVOLUTION_CASES)
@pytest.mark.accuracy
def test_causal_conv1d_accuracy(accuracy_backend, case):
    implementation, target, device = accuracy_backend
    reference_inputs, options, _ = make_convolution_case(case, device)

    def run(*inputs, implementation):
        x, weight, *optional = inputs
        bias = optional.pop(0) if case[5] else None
        residual = optional.pop(0) if case[6] else None
        return F.causal_conv1d(x, weight, bias, residual=residual, implementation=implementation, **options)[0]

    check_dual_reference(run, reference_inputs, implementation=implementation)


@pytest.mark.api("functions.causal_conv1d")
@pytest.mark.parametrize("case", CONVOLUTION_CASES)
@pytest.mark.bitwise
def test_causal_conv1d_bitwise(accuracy_backend, case):
    implementation, _, device = accuracy_backend
    inputs, options, upstream = make_convolution_case(case, device)
    del upstream

    def run(x, weight, *optional):
        bias = optional[0] if case[5] else None
        residual = optional[int(case[5])] if case[6] else None
        return F.causal_conv1d(x, weight, bias, residual=residual, implementation=implementation, **options)

    assert_repeatable(run, inputs)


@pytest.mark.api("functions.causal_conv1d")
def test_causal_conv1d_compiles_forward_backward_leaves(accuracy_backend):
    op = "causal_conv1d"
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu."):
        pytest.skip("NPU Triton leaf decomposition contract")
    preload(op, implementation=implementation, target=target)
    nodes = {"forward": [], "backward": []}

    def compiler(phase):
        def capture(graph, inputs):
            nodes[phase].extend(str(node.target) for node in graph.graph.nodes if node.op == "call_function")
            return make_boxed_func(graph.forward)

        return capture

    backend = aot_autograd(fw_compiler=compiler("forward"), bw_compiler=compiler("backward"))
    inputs = tuple(
        torch.randn(shape, device=device, requires_grad=True) for shape in ((2, 17, 64), (64, 4), (2, 64, 3))
    )

    def run(x, weight, state):
        return F.causal_conv1d(
            x,
            weight,
            initial_state=state,
            output_final_state=True,
            activation="silu",
            implementation=implementation,
        )

    expected_forward = {"causal_conv1d_forward", "causal_conv1d_state"}
    expected_backward = {
        "causal_conv1d_forward",
        "silu_bwd",
        "causal_conv1d_backward",
        "causal_conv1d_state_backward",
    }
    eager_inputs = tuple(t.detach().clone().requires_grad_() for t in inputs)
    try:
        compiled = compile_fullgraph(run, backend=backend)
        output, expected = compiled(*inputs), run(*eager_inputs)
        upstream = tuple(torch.randn_like(t) for t in output)
        assert_close(output, expected)
        actual_grads = torch.autograd.grad(output, inputs, upstream)
        expected_grads = torch.autograd.grad(expected, eager_inputs, upstream)
        assert_close(actual_grads, expected_grads)
        for phase, leaves in (("forward", expected_forward), ("backward", expected_backward)):
            names = {name.split(".")[-2] for name in nodes[phase] if name.startswith("mojo_")}
            assert leaves <= names, nodes[phase]
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.causal_conv1d_update_state_infer")
def test_causal_conv1d_update_state_infer_compile_matches_eager(accuracy_backend):
    implementation, _, device = accuracy_backend
    preload("causal_conv1d_update_state_infer", implementation=implementation)
    x = torch.randn(2, 64, 3, device=device)
    w = torch.randn(64, 4, device=device)
    state = torch.randn(2, 64, 5, device=device)
    eager_state = state.clone()

    def run(x, w, state):
        return functions.causal_conv1d_update_state_infer(x, state, w, implementation=implementation)

    try:
        compiled = compile_fullgraph(run)
        for _ in range(2):
            assert_close(compiled(x, w, state), run(x, w, eager_state))
            assert_close(state, eager_state, rtol=0, atol=0)
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.causal_conv1d")
@pytest.mark.accuracy
@pytest.mark.parametrize("lengths", [(1,), (3,), (7,), (1, 3, 7)])
@pytest.mark.parametrize("with_history", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_final_state_history(accuracy_backend, lengths, with_history, dtype):
    implementation, _, device = accuracy_backend
    channels, width = 17, 4
    x = torch.randn(1, sum(lengths), channels, device=device, dtype=dtype)
    weight = torch.randn(channels, width, device=device, dtype=dtype)
    history = torch.randn(len(lengths), channels, width - 1, device=device, dtype=dtype)
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    cu = torch.tensor(offsets, device=device, dtype=torch.int32) if len(lengths) > 1 else None
    _, final = F.causal_conv1d(
        x,
        weight,
        initial_state=history if with_history else None,
        output_final_state=True,
        cu_seqlens=cu,
        implementation=implementation,
    )
    expected = []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        prefix = history[i] if with_history else torch.zeros_like(history[i])
        expected.append(torch.cat((prefix, x[0, start:end].T), dim=-1)[:, -(width - 1) :])
    torch.testing.assert_close(final, torch.stack(expected), rtol=0, atol=0)


INFER_CASES = [
    # tokens, channels, width, activation, bias, residual
    (64, 128, 4, None, False, False),
    (31, 17, 3, "silu", True, True),
    (500, 64, 3, "swish", True, False),
    (1446, 256, 4, None, False, True),
]


@pytest.mark.api("functions.causal_conv1d_fwd")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("state,varlen", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("tokens,channels,width,activation,bias,residual", INFER_CASES)
def test_causal_conv1d_fwd_accuracy(
    accuracy_backend, dtype, state, varlen, tokens, channels, width, activation, bias, residual
):
    implementation, _, device = accuracy_backend
    generator = torch.Generator().manual_seed(43)
    batches = 1 if varlen else 2
    # The first two packed sequences are shorter than every width above.
    cu_seqlens = torch.tensor([0, 2, 5, tokens], device=device, dtype=torch.int32) if varlen else None

    def tensor(*shape):
        return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)

    options = dict(
        bias=tensor(channels) if bias else None,
        residual=tensor(batches, tokens, channels) if residual else None,
        initial_state=tensor(batches if cu_seqlens is None else cu_seqlens.numel() - 1, channels, width) if state else None,
        activation=activation,
        cu_seqlens=cu_seqlens,
    )
    x, weight = tensor(batches, tokens, channels), tensor(channels, width)
    # Forward-only op: outputs carry no gradient to check.
    check_dual_reference(F.causal_conv1d_fwd, (x, weight), implementation=implementation, backward=False, **options)


@pytest.mark.api("functions.causal_conv1d_fwd")
@pytest.mark.accuracy
def test_causal_conv1d_fwd_strided_input(accuracy_backend):
    implementation, _, device = accuracy_backend
    x = torch.randn(2, 64, 17, device=device).transpose(1, 2)
    weight = torch.randn(64, 4, device=device)
    actual = F.causal_conv1d_fwd(x, weight, activation="silu", implementation=implementation)
    assert actual.is_contiguous()
    check_dual_reference(F.causal_conv1d_fwd, (x, weight), implementation=implementation, activation="silu", backward=False)


@pytest.mark.api("functions.causal_conv1d_fwd")
@pytest.mark.accuracy
def test_causal_conv1d_fwd_initial_state(accuracy_backend):
    implementation, _, device = accuracy_backend
    x = torch.randn(2, 16, 64, device=device)
    weight = torch.randn(64, 4, device=device)
    full = F.causal_conv1d_fwd(x, weight, implementation=implementation)

    # Slots 1..width-1 hold the width-1 tokens before the second chunk; slot 0 is padding.
    width = weight.shape[1]
    state = torch.nn.functional.pad(x[:, 6 - (width - 1) : 6].transpose(1, 2), (1, 0))
    state[:, :, 0] = 1e4
    split = torch.cat(
        (
            F.causal_conv1d_fwd(x[:, :6], weight, implementation=implementation),
            F.causal_conv1d_fwd(x[:, 6:], weight, initial_state=state, implementation=implementation),
        ),
        dim=1,
    )
    assert_close(split, full)


@pytest.mark.api("functions.causal_conv1d_fwd")
def test_causal_conv1d_fwd_compile_matches_eager(accuracy_backend):
    implementation, _, device = accuracy_backend
    preload("causal_conv1d_fwd", implementation=implementation)
    x = torch.randn(2, 17, 64, device=device)
    inputs = (x, torch.randn(64, 4, device=device), torch.randn(64, device=device), torch.randn_like(x), torch.randn(2, 64, 4, device=device))

    def run(x, weight, bias, residual, state):
        return functions.causal_conv1d_fwd(
            x, weight, bias, residual=residual, initial_state=state, activation="silu", implementation=implementation
        )

    try:
        assert_close(compile_fullgraph(run)(*inputs), run(*inputs), rtol=0, atol=0)
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.causal_conv1d_fwd")
def test_causal_conv1d_fwd_rejects_invalid_inputs(accuracy_backend):
    device = accuracy_backend[2]
    x = torch.randn(2, 8, 16, device=device)
    weight = torch.randn(16, 4, device=device)
    cu = torch.tensor([0, 3, 8], device=device, dtype=torch.int32)
    invalid = [
        (x, weight[:8], {}),
        (x, weight, dict(activation="relu")),
        (x, weight, dict(bias=torch.randn(8, device=device))),
        (x, weight, dict(residual=x[:, :4])),
        (x, weight, dict(initial_state=torch.randn(2, 16, 3, device=device))),
        (x, weight, dict(cu_seqlens=cu)),
        (x[:1], weight, dict(cu_seqlens=cu, initial_state=torch.randn(3, 16, 4, device=device))),
    ]
    for call_x, call_weight, options in invalid:
        with pytest.raises(ValueError):
            F.causal_conv1d_fwd(call_x, call_weight, **options)
    with pytest.raises(RuntimeError):
        F.causal_conv1d_fwd(x.requires_grad_(), weight)
