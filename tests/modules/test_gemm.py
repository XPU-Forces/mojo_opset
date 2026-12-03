from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import modules as M
from tests._checks import assert_close
from tests._checks import assert_dual_close
from tests._compile import compile_fullgraph


def make_quant_batch(case, device):
    b, m, k, n, transposed, scale_dtype = case
    return (
        torch.randint(-128, 128, (b, m, k), dtype=torch.int8, device=device),
        torch.randint(-128, 128, (b, n, k) if transposed else (b, k, n), dtype=torch.int8, device=device),
        torch.randn(b, m, dtype=torch.float32, device=device) / 127,
        torch.randn(n, device=device).to(scale_dtype) / 127,
    )


def batch_case(case, device, impl):
    x, w, s1, s2 = make_quant_batch(case, device)
    call = M.QuantBatchGemmReduceSum(w, case[4], implementation=impl)
    ref = lambda a, b, c: F.quant_batch_gemm_reduce_sum(a, w, b, c, trans_weight=case[4], implementation="torch")
    return (call, ref, (x, s1, s2))


def make_group(case, dtype, device):
    groups, rows, k, n, transposed, counts = case
    if counts is None:
        values = torch.randint(1, max(2, 2 * rows // groups), (groups,))
        values = (values / values.sum() * rows).to(torch.int32)
        values[-1] += rows - int(values.sum())
    else:
        values = torch.tensor(counts, dtype=torch.int32)
    x = torch.randn(rows, k, dtype=dtype, device=device)
    weight = torch.randn((groups, n, k) if transposed else (groups, k, n), dtype=dtype, device=device)
    return x, weight, values.to(device)


def group_case(case, dtype, device, impl):
    if impl in ("torch_npu", "native") and dtype == torch.float32:
        pytest.skip("torch_npu/native grouped matmul supports FP16/BF16")
    x, weight, counts = make_group(case, dtype, device)
    call = M.GroupGemm(weight, case[4], implementation=impl)
    ref = partial(F.group_gemm, weight=weight, trans_weight=case[4], implementation="torch")
    return (lambda a, b: call(a, b), lambda a, b: ref(a, group_list=b), (x, counts))


def _make_int8_gemm_data(m, k, n, trans_weight):
    """Create quantised input/weight pairs with corresponding scales.

    Returns weight in (N, K) layout when trans_weight=True, (K, N) otherwise.
    All tensors are contiguous.
    """
    x_fp = torch.randn(m, k)
    x_scale = (x_fp.abs().amax(dim=-1) / 127).clamp(min=1e-12)
    x_i8 = torch.clamp(torch.round(x_fp / x_scale.unsqueeze(-1)), -128, 127).to(torch.int8)
    w_fp_nk = torch.randn(n, k)
    w_scale = (w_fp_nk.abs().amax(dim=-1) / 127).clamp(min=1e-12).to(torch.bfloat16)
    w_i8_nk = torch.clamp(torch.round(w_fp_nk / w_scale.unsqueeze(-1)), -128, 127).to(torch.int8)
    if trans_weight:
        w_i8 = w_i8_nk
    else:
        w_i8 = w_i8_nk.t().contiguous()
    return (x_i8, w_i8, x_scale, w_scale)


def move_tensors(values, device):
    return tuple(value.to(device) if isinstance(value, torch.Tensor) else value for value in values)


def quant_case(case, dtype, transposed, device, impl):
    x, w, xs, ws = move_tensors(_make_int8_gemm_data(*case, transposed), device)
    call = M.QuantGemm(case[1], case[2], dtype, transposed, implementation=impl, device=device)
    call.load_state_dict({"weight": w, "weight_scale": ws})
    ref = lambda a, scale: F.quant_gemm(
        a, w, scale, ws, output_dtype=dtype, trans_weight=transposed, implementation="torch"
    )
    return (call, ref, (x, xs))


def skip_batch(impl, device):
    if device == "npu" and impl != "torch":
        pytest.skip("Inherited master exclusion: CANN 8.2 quantized batch reduction issue")


GROUP_GEMM_CASES = [
    (8, 8 * 128, 4096, 4096, False, None),
    (4, 4 * 1024, 2048, 1024, False, None),
    (6, 6 * 512, 1024, 2048, True, None),
    (1, 256, 128, 64, False, [256]),
    (4, 192, 64, 96, False, [16, 64, 32, 80]),
    (4, 256, 128, 96, True, [48, 80, 64, 64]),
    (2, 192, 128, 96, False, [64, 128]),
    (2, 192, 128, 96, True, [64, 128]),
    (1, 3, 4, 6, False, [3]),
    (1, 5, 4, 6, False, [5]),
    (1, 10, 4, 6, False, [10]),
]


GROUP_GEMM_TYPED_CASES = [(case, dtype) for case in GROUP_GEMM_CASES for dtype in (torch.float16, torch.bfloat16)] + [
    ((1, 16, 32, 64, False, [16]), torch.float32),
    ((1, 8, 16, 32, False, [8]), torch.float32),
]


QUANT_BATCH_CASES = [
    (4, 7, 128, 256, False, torch.bfloat16),
    (1, 16, 64, 128, False, torch.bfloat16),
    (2, 9, 256, 512, False, torch.bfloat16),
    (4, 31, 128, 256, True, torch.bfloat16),
    (8, 1, 128, 128, False, torch.float16),
]


QUANT_GEMM_CASES = [(1, 4096, 4096), (32, 4096, 11008), (128, 2048, 4096), (64, 4096, 4096)]


@pytest.mark.api("modules.GroupGemm", ops=["group_gemm"])
@pytest.mark.accuracy
@pytest.mark.parametrize("case,dtype", GROUP_GEMM_TYPED_CASES)
def test_group_gemm_accuracy(accuracy_backend, case, dtype):
    impl, _, device = accuracy_backend
    if impl in ("torch_npu", "native") and dtype == torch.float32:
        pytest.skip("torch_npu/native grouped matmul supports FP16/BF16")
    x, weight, counts = make_group(case, dtype, device)
    g_dt = torch.float64 if dtype == torch.float32 else torch.float32
    actual = M.GroupGemm(weight, case[4], implementation=impl)(x, counts)
    baseline = F.group_gemm(x.cpu(), weight.cpu(), counts.cpu(), trans_weight=case[4], implementation="torch")
    golden = F.group_gemm(
        x.cpu().to(g_dt), weight.cpu().to(g_dt), counts.cpu(), trans_weight=case[4], implementation="torch"
    )
    assert_dual_close(actual, baseline, golden, dtype, allow_fp32_golden=(g_dt == torch.float32))


@pytest.mark.api("modules.QuantGemm", ops=["quant_gemm"])
@pytest.mark.accuracy
@pytest.mark.parametrize("case", QUANT_GEMM_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("transposed", [False, True])
def test_quant_gemm_accuracy(accuracy_backend, case, dtype, transposed):
    impl, _, device = accuracy_backend
    x, w, xs, ws = move_tensors(_make_int8_gemm_data(*case, transposed), device)
    call = M.QuantGemm(case[1], case[2], dtype, transposed, implementation=impl, device=device)
    call.load_state_dict({"weight": w, "weight_scale": ws})
    actual = call(x, xs)
    baseline = F.quant_gemm(
        x.cpu(), w.cpu(), xs.cpu(), ws.cpu(), output_dtype=dtype, trans_weight=transposed, implementation="torch"
    )
    golden = F.quant_gemm(
        x.cpu(), w.cpu(), xs.cpu().float(), ws.cpu().float(),
        output_dtype=torch.float32, trans_weight=transposed, implementation="torch",
    )
    assert_dual_close(actual, baseline, golden, dtype, allow_fp32_golden=True)


@pytest.mark.api("modules.QuantBatchGemmReduceSum", ops=["quant_batch_gemm_reduce_sum"])
@pytest.mark.accuracy
@pytest.mark.parametrize("case", QUANT_BATCH_CASES)
def test_quant_batch_gemm_reduce_sum_accuracy(accuracy_backend, case):
    impl, _, device = accuracy_backend
    skip_batch(impl, device)
    x, w, s1, s2 = make_quant_batch(case, device)
    actual = M.QuantBatchGemmReduceSum(w, case[4], implementation=impl)(x, s1, s2)
    baseline = F.quant_batch_gemm_reduce_sum(
        x.cpu(), w.cpu(), s1.cpu(), s2.cpu(), trans_weight=case[4], implementation="torch"
    )
    w_cpu = w.cpu().transpose(1, 2).contiguous() if case[4] else w.cpu()
    golden = (
        torch.bmm(x.cpu().float(), w_cpu.float()) * s1.cpu().float()[:, :, None] * s2.cpu().float()[None, None, :]
    ).sum(dim=0)
    assert_dual_close(actual, baseline, golden, torch.bfloat16, allow_fp32_golden=True)


@pytest.mark.api("modules.QuantGemm", ops=["quant_gemm"])
def test_quant_gemm_registers_weight_buffers(accuracy_backend):
    from mojo_opset.modules import QuantGemm

    _, _, device = accuracy_backend
    op = QuantGemm(16, 8, device=device)
    assert set(op.state_dict()) == {"weight", "weight_scale"}
    assert op.weight.dtype == torch.int8 and op.weight_scale.dtype == torch.bfloat16
    assert op.weight.shape == (16, 8) and op.weight_scale.shape == (8,)


@pytest.mark.api("modules.QuantGemm", ops=["quant_gemm"])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_quant_gemm_invalidates_weight_cache(accuracy_backend, monkeypatch, transposed, compiled):
    import importlib

    impl, target, device = accuracy_backend
    if target not in ("npu.a2", "npu.a5") or impl != "triton":
        pytest.skip("Prepared-weight reuse is specific to A2/A5 Triton")
    kernel = importlib.import_module(f"mojo_opset.kernels.npu_{target.split('.')[1]}_triton.int8_gemm")
    prepare = kernel._prepare_quant_weight.prepare
    preparations = []

    def counted_prepare(weight, transposed=False):
        preparations.append(1)
        return prepare(weight, transposed=transposed)

    monkeypatch.setattr(kernel._prepare_quant_weight, "prepare", counted_prepare)
    # Both orientations require an allocation, including non-block-aligned sizes.
    x, w, xs, ws = move_tensors(_make_int8_gemm_data(4, 513, 257, transposed), device)
    module = M.QuantGemm(513, 257, torch.bfloat16, transposed, implementation=impl, device=device)
    module.load_state_dict({"weight": w, "weight_scale": ws})
    module(x, xs)  # Resolve dispatch and prepare before tracing.
    call = compile_fullgraph(module) if compiled else module

    def check(expected_preparations):
        expected = F.quant_gemm(
            x,
            module.weight,
            xs,
            module.weight_scale,
            output_dtype=torch.bfloat16,
            trans_weight=transposed,
            implementation="torch",
        )
        for _ in range(2):
            assert_close(call(x, xs), expected, torch.bfloat16, rtol=1e-2, atol=1e-2)
        assert len(preparations) == expected_preparations

    try:
        check(1)
        module.weight.copy_(torch.ones_like(module.weight))
        check(2)
        module.load_state_dict({"weight": torch.full_like(w, 2), "weight_scale": ws})
        check(3)
        module.weight = torch.full_like(w, -1)
        check(4)
        assert set(module.state_dict()) == {"weight", "weight_scale"}
    finally:
        if compiled:
            torch._dynamo.reset()
