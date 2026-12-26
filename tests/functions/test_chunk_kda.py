# Copyright © 2026 Huawei Technologies Co., Ltd.
# Based on flash-linear-attention: https://github.com/fla-org/flash-linear-attention
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li (MIT)
"""Cases and input order from Ascend/triton-ascend-kernels @ 4a23a7c3, tests/attention/test_kda_{chunk,perf}.py."""

import math

from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

from mojo_opset import functions
from tests._checks import _cpu_copy
from tests._checks import assert_bitwise_equal
from tests._checks import assert_dual_close
from tests._checks import comparison_dtype
from tests._checks import resolve_golden_dtype


@dataclass(frozen=True)
class Case:
    id: int
    shape: tuple[int, int, int, int]  # B, T, H=HV, K=V
    dtype: torch.dtype
    lower_bound: float | None = None
    cu_seqlens: tuple[int, ...] | None = None


# Upstream order. 26/27 and 35/36 test initialization or L2Norm separately.
_FORWARD = (
    Case(1, (1, 512, 32, 128), torch.bfloat16),
    Case(2, (1, 512, 64, 128), torch.bfloat16),
    Case(3, (2, 256, 32, 128), torch.float16),
    Case(4, (1, 512, 32, 128), torch.bfloat16, -5.0),
    Case(5, (1, 512, 64, 128), torch.float16, -5.0),
    Case(6, (1, 256, 32, 128), torch.bfloat16, -3.0),
    Case(7, (1, 256, 64, 128), torch.bfloat16, -1.0),
)
_MEGATRON_TRAINING = (
    Case(8, (1, 256, 32, 128), torch.bfloat16),
    Case(9, (1, 256, 64, 128), torch.bfloat16),
    Case(10, (2, 128, 32, 128), torch.float16),
    Case(11, (1, 256, 32, 128), torch.bfloat16, -5.0),
    Case(12, (1, 256, 64, 128), torch.float16, -5.0),
    Case(13, (1, 128, 32, 128), torch.bfloat16, -3.0),
    Case(14, (1, 128, 64, 128), torch.bfloat16, -1.0),
    Case(15, (1, 8192, 32, 128), torch.bfloat16, -5.0),
    Case(16, (1, 8192, 32, 128), torch.bfloat16),
    Case(17, (1, 256, 32, 128), torch.bfloat16, None, (0, 128, 256)),
    Case(18, (1, 256, 64, 128), torch.bfloat16, None, (0, 64, 192, 256)),
    Case(19, (1, 384, 32, 128), torch.float16, None, (0, 15, 100, 200, 384)),
    Case(20, (1, 512, 32, 128), torch.bfloat16, -5.0, (0, 128, 256, 512)),
    Case(21, (1, 256, 64, 128), torch.float16, -5.0, (0, 128, 256)),
    Case(22, (1, 256, 32, 128), torch.bfloat16, -3.0, (0, 128, 256)),
    Case(23, (1, 8192, 32, 128), torch.bfloat16, -5.0, (0, 2048, 4096, 8192)),
    Case(24, (1, 8192, 32, 128), torch.bfloat16, None, (0, 2048, 4096, 8192)),
    Case(25, (1, 626, 2, 128), torch.bfloat16, None, (0, 477, *range(478, 627))),
)
_REALISTIC_AND_DETERMINISM = (
    Case(28, (1, 2048, 32, 128), torch.bfloat16),
    Case(29, (1, 4096, 32, 128), torch.bfloat16),
    Case(30, (1, 2048, 64, 128), torch.bfloat16),
    Case(31, (2, 1024, 32, 128), torch.bfloat16),
    Case(32, (1, 8192, 32, 128), torch.bfloat16),
    Case(33, (1, 256, 32, 128), torch.bfloat16),
    Case(34, (1, 256, 64, 128), torch.bfloat16),
)
PERF_CASES = (
    Case(37, (1, 8192, 32, 128), torch.bfloat16, -5.0, (0, 2048, 4096, 8192)),
    Case(38, (1, 8192, 32, 128), torch.bfloat16, None, (0, 2048, 4096, 8192)),
    Case(39, (1, 8192, 96, 128), torch.bfloat16, -5.0, (0, 2048, 4096, 8192)),
    Case(40, (1, 4607, 32, 128), torch.bfloat16, -5.0, (0, 2048, 4096, *range(4097, 4608))),
    Case(41, (1, 4607, 32, 128), torch.bfloat16, None, (0, 2048, 4096, *range(4097, 4608))),
    Case(42, (1, 4607, 96, 128), torch.bfloat16, -5.0, (0, 1024, 2048, *range(4097, 4608))),
    Case(43, (1, 1023, 96, 128), torch.bfloat16, -5.0, (0, 300, 700, *range(900, 1024))),
    Case(44, (2, 2048, 8, 128), torch.float16, -5.0),
    Case(45, (2, 2048, 8, 128), torch.float16),
    Case(46, (10, 1024, 4, 64), torch.float16, -5.0),
    Case(47, (15, 1000, 3, 64), torch.float16, -5.0),
    Case(48, (1, 4096, 32, 128), torch.bfloat16, -5.0),
    Case(49, (3, 4096, 96, 128), torch.bfloat16, -5.0),
)
CASES = _FORWARD + _MEGATRON_TRAINING + _REALISTIC_AND_DETERMINISM + PERF_CASES
TRAINING_CASES = _MEGATRON_TRAINING + PERF_CASES


def make_inputs(case, device, *, backward=False):
    """Return operator arguments and the original output/state cotangents."""
    torch.manual_seed(42)
    batch, tokens, heads, dim = case.shape
    dtype = case.dtype
    perf = case in PERF_CASES
    cu = torch.tensor(case.cu_seqlens, dtype=torch.long, device=device) if case.cu_seqlens else None
    q = torch.randn(case.shape, dtype=dtype, device=device)
    k = torch.randn(case.shape, dtype=torch.float32 if perf else dtype, device=device)
    k = F.normalize(k, p=2, dim=-1).to(dtype)
    v = torch.randn(case.shape, dtype=dtype, device=device)
    g = torch.randn(case.shape, dtype=dtype, device=device)
    state = do = dht = None
    if perf:
        # Preserve both random draws and the external sigmoid before the fused
        # sigmoid. Fixed-length tests draw a state for dHt but pass no h0.
        a_log = torch.randn(1, 1, heads, 1, dtype=torch.float32, device=device).uniform_(1, 16).log()
        bias = torch.randn(heads * dim, dtype=torch.float32, device=device)
        mask = torch.rand_like(g) > 0
        g = g * mask + (~mask) * (-1000)
        beta = torch.rand(batch, tokens, heads, dtype=dtype, device=device).sigmoid()
        count = len(case.cu_seqlens) - 1 if cu is not None else batch
        if backward or cu is not None:
            h0 = torch.randn(count, heads, dim, dim, dtype=torch.float32, device=device)
            if cu is not None:
                state = h0
            if backward:
                do, dht = torch.randn_like(v), torch.rand_like(h0)
    else:
        beta = torch.randn(batch, tokens, heads, dtype=torch.float32, device=device).sigmoid()
        a_log = torch.empty(heads, dtype=torch.float32, device=device).uniform_(1, 16).log()
        dt = torch.rand(heads * dim, device=device, dtype=torch.float32)
        dt = torch.exp(dt * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        bias = dt + torch.log(-torch.expm1(-dt))
        if backward:
            do = torch.randn(case.shape, dtype=dtype, device=device)

    # Gradients are checked at chunk_kda's public boundary, after external Q/K normalization.
    args = dict(
        q=F.normalize(q, p=2, dim=-1),
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=a_log,
        dt_bias=bias,
        initial_state=state,
        output_final_state=perf,
        use_gate_in_kernel=True,
        use_qk_l2norm_in_kernel=perf,
        use_beta_sigmoid_in_kernel=perf,
        safe_gate=case.lower_bound is not None,
        lower_bound=case.lower_bound,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu.cpu() if cu is not None else None,
        transpose_state_layout=perf and cu is None,
        disable_recompute=False,
        chunk_size=64,
    )
    for tensor in args.values():
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
            tensor.requires_grad_(backward)
    return args, do, dht


_CASES = [
    pytest.param(case, backward, id=f"{op}-P{case.id}", marks=pytest.mark.api(f"functions.{op}"))
    for op, backward, cases in (("chunk_kda_infer", False, CASES), ("chunk_kda", True, TRAINING_CASES))
    for case in cases
]


def _run(inputs, implementation, *, autocast=False):
    kwargs, do, dht = inputs
    q = kwargs["q"]
    op = functions.chunk_kda_infer if do is None else functions.chunk_kda
    torch.manual_seed(42)
    with torch.set_grad_enabled(do is not None), torch.autocast(q.device.type, dtype=q.dtype, enabled=autocast):
        out, state = op(**kwargs, implementation=implementation)

    assert (state is not None) == kwargs["output_final_state"]
    result = {"out": out.detach()}
    if state is not None:
        result["final_state"] = state.detach()
    if do is not None:
        # Retain upstream dO and dHt rather than generating new cotangents.
        targets = {k: v for k, v in kwargs.items() if torch.is_tensor(v) and v.requires_grad}
        outputs, grads = ((out,), (do,)) if state is None else ((out, state), (do, dht))
        derivatives = torch.autograd.grad(outputs, tuple(targets.values()), grads)
        result.update({f"d{name}": grad for name, grad in zip(targets, derivatives, strict=True)})
    return result


def _reference(inputs, golden_dtype):
    kwargs, do, dht = inputs
    args = _cpu_copy(kwargs, golden_dtype=golden_dtype, requires_grad=do is not None)
    upstream = _cpu_copy((do, dht), golden_dtype=golden_dtype)
    return _run((args, *upstream), "torch")


@pytest.mark.accuracy
@pytest.mark.parametrize("case,backward", _CASES)
def test_chunk_kda_accuracy(accuracy_backend, case, backward):
    implementation, _, device = accuracy_backend
    inputs = make_inputs(case, device, backward=backward)
    dtype = comparison_dtype(inputs[0].values())
    actual = _run(inputs, implementation)
    # Finish one VJP before constructing the next graph. A packed case can
    # have 513 initial states, each containing 96 matrices of size 128 x 128.
    baseline = _reference(inputs, None)
    golden = _reference(inputs, resolve_golden_dtype(dtype))
    assert actual.keys() == baseline.keys() == golden.keys()
    for name, value in actual.items():
        assert_dual_close(value, baseline[name], golden[name], dtype, name=name)


@pytest.mark.bitwise
@pytest.mark.parametrize("case,backward", _CASES)
@pytest.mark.parametrize("autocast", [False, True], ids=["repeat", "autocast"])
def test_chunk_kda_bitwise(accuracy_backend, case, backward, autocast):
    implementation, _, device = accuracy_backend
    inputs = make_inputs(case, device, backward=backward)
    expected = _cpu_copy(_run(inputs, implementation))
    actual = _run(inputs, implementation, autocast=autocast)
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        assert_bitwise_equal(value, expected[name], phase=name)
