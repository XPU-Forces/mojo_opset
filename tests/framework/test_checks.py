"""Accuracy tolerances, fixture provider selection and bitwise repeatability checks."""

import pytest
import torch

from tests._checks import BIAS_FLOOR_RATIO
from tests._checks import DUAL_TIERS
from tests._checks import RMSE_FLOOR_RATIO
from tests._checks import TOLERANCES
from tests._checks import assert_bitwise_equal
from tests._checks import assert_close
from tests._checks import assert_dual_close
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference
from tests._checks import comparison_dtype
from tests._checks import resolve_golden_dtype
from tests._fixtures import check_implementation
from tests._fixtures import check_swa_case


@pytest.mark.parametrize(
    "op,implementation,target,skipped",
    [
        ("gelu", "native", "npu.a2", True),
        ("varlen_fa_infer", "native", "npu.a2", False),
        ("varlen_fa_infer", None, "npu.a2", False),
        ("varlen_fa_infer", None, "npu.a5.950pr", True),
        ("native_swa_infer", None, "npu.a2", True),
        ("native_swa_infer", None, "npu.a5.950pr", False),
        ("native_swa_infer", "native", "npu.a5.950dt", False),
        ("gelu", "torch", "npu.a2", False),
        ("apply_penalties_temperature", "native", "npu.a2", True),
        ("store_lowrank", "native", "npu.a5.950pr", True),
    ],
)
def test_implementation_selection(monkeypatch, op, implementation, target, skipped):
    from mojo_opset.functions import _dispatch

    def unexpected_load(*args):
        raise AssertionError("Test selection must not import kernel wrappers")

    monkeypatch.setattr(_dispatch, "_load_kernel_binding", unexpected_load)
    if skipped:
        with pytest.raises(pytest.skip.Exception, match="[Nn]o provider"):
            check_implementation({op}, implementation, target)
    else:
        check_implementation({op}, implementation, target)
    assert _dispatch._load_kernel_binding is unexpected_load


def test_selection_config_errors_and_composite_requirements(monkeypatch):
    from mojo_opset.config import _config

    for selection in ({}, {"gelu": "native"}, {"gelu": "unknown"}):
        monkeypatch.setattr(_config, "_CONFIG", {"npu.a2": selection})
        with pytest.raises(LookupError):
            check_implementation({"gelu"}, None, "npu.a2")
    with pytest.raises(AssertionError, match="op IDs"):
        check_implementation({"typo"}, "native", "npu.a2")
    with pytest.raises(pytest.skip.Exception, match="gelu"):
        check_implementation({"varlen_fa_infer", "gelu"}, "native", "npu.a2")


@pytest.mark.parametrize(
    "implementation,target,dtype,dim,skipped",
    [
        ("native", "npu.a5.950pr", torch.bfloat16, 128, False),
        ("native", "npu.a5.950pr", torch.bfloat16, 256, False),
        ("native", "npu.a5.950dt", torch.float32, 128, True),
        ("native", "npu.a5.950pr", torch.bfloat16, 96, True),
        ("triton", "npu.a5.950pr", torch.float32, 96, False),
    ],
)
def test_a5_native_swa_case_selection(implementation, target, dtype, dim, skipped):
    backend = (implementation, target, "npu")
    if skipped:
        with pytest.raises(pytest.skip.Exception, match=r"BF16 head_dim in \(128, 256\)"):
            check_swa_case(backend, dtype=dtype, dim=dim)
    else:
        assert check_swa_case(backend, dtype=dtype, dim=dim) == implementation


@pytest.mark.parametrize("container", [tuple, list, dict])
def test_result_tree(container):
    def result(value):
        leaves = (torch.empty(0, 8, dtype=torch.int32), torch.tensor([value]))
        return dict(enumerate(leaves)) if container is dict else container(leaves)

    assert_close(result(0.0), result(0.0), rtol=0, atol=0)
    with pytest.raises(AssertionError, match=r"tensor\[1\]"):
        assert_close(result(0.0), result(1.0), rtol=0, atol=0)




def test_precision_tolerances_and_overrides():
    assert TOLERANCES[torch.float32] == (1e-4, 1e-4)
    assert TOLERANCES[torch.bfloat16] == (1e-2, 1e-2)
    assert TOLERANCES[torch.float16] == (1e-3, 1e-3)

    for dtype, delta in ((torch.float32, 2e-4), (torch.bfloat16, 3e-2), (torch.float16, 3e-3)):
        with pytest.raises(AssertionError):
            assert_close(torch.tensor([delta]), torch.zeros(1), dtype)

    actual, expected = torch.tensor([0.003]), torch.zeros(1)
    assert_close(actual, expected, torch.float32, rtol=1e-4, atol=5e-3)
    with pytest.raises(AssertionError):
        assert_close(actual, expected, torch.float32)
    assert TOLERANCES[torch.float32] == (1e-4, 1e-4)

    assert_close(torch.tensor([0.03]), torch.zeros(1), torch.bfloat16, atol=4e-2)
    assert_close(torch.tensor([1.015]), torch.ones(1), torch.float32, rtol=2e-2)
    with pytest.raises(AssertionError):
        assert_close(torch.tensor([0.015]), torch.zeros(1), torch.float32, rtol=2e-2)
    with pytest.raises(AssertionError, match="allowed=0.005"):
        assert_close(torch.tensor([0.006]), torch.zeros(1), torch.float32, rtol=1e-4, atol=5e-3)

    assert comparison_dtype((torch.ones(1), torch.ones(1, dtype=torch.bfloat16))) == torch.bfloat16
    assert comparison_dtype((torch.ones(1), torch.ones(1, dtype=torch.int64))) == torch.float32
    with pytest.raises(ValueError, match="floating-point"):
        comparison_dtype((torch.ones(1, dtype=torch.int64),))


def test_nonfinite_dtype_and_failure_diagnostics():
    with pytest.raises(AssertionError):
        assert_close(torch.tensor([float("nan")]), torch.tensor([float("nan")]), torch.float32)
    with pytest.raises(AssertionError):
        assert_close(torch.ones(1), torch.ones(1, dtype=torch.bfloat16), torch.bfloat16)
    assert_close(
        torch.tensor([float("inf"), -float("inf")]),
        torch.tensor([float("inf"), -float("inf")]),
        torch.float32,
    )
    for value in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(AssertionError, match="actual="):
            assert_close(torch.tensor(value), torch.tensor(0.0), torch.float32)

    with pytest.raises(AssertionError) as error:
        assert_close(torch.tensor([[1.0, 2.0, 3.0]]), torch.zeros(1, 3), torch.float32, name="grad_h", max_print=2)
    message = str(error.value)
    assert "grad_h(0, 0): actual=1.0, reference=0.0" in message
    assert "abs_error=1, allowed=0.0001" in message
    assert "grad_h(0, 1):" in message and "grad_h(0, 2):" not in message
    assert "Mismatched elements: 3 / 3" in message

    with pytest.raises(AssertionError, match="shape") as meta_error:
        assert_close(torch.ones(2), torch.ones(3), torch.float32, name="output")
    assert "actual=" not in str(meta_error.value)

    for max_print in (0, 1, 5):
        assert_close(torch.ones(1), torch.ones(1), torch.float32, max_print=max_print)
        with pytest.raises(AssertionError):
            assert_close(torch.ones(1), torch.zeros(1), torch.float32, max_print=max_print)


def test_bitwise_equality_contracts():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        with pytest.raises(AssertionError, match="bytes differ"):
            assert_bitwise_equal(torch.tensor([0.0], dtype=dtype), torch.tensor([-0.0], dtype=dtype))

    value = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
    assert_bitwise_equal(value, value.clone())
    other = torch.tensor([0x7FC00002], dtype=torch.int32).view(torch.float32)
    with pytest.raises(AssertionError, match="bytes differ"):
        assert_bitwise_equal(value, other)

    tree = {"result": (torch.tensor(1.0), torch.empty(0), torch.arange(12).reshape(3, 4).T), "state": None}
    expected = {"result": tuple(t.clone() for t in tree["result"]), "state": None}
    assert_bitwise_equal(tree, expected)

    for bad in (torch.ones(2), torch.ones(1, dtype=torch.float64)):
        with pytest.raises(AssertionError, match="shape/dtype"):
            assert_bitwise_equal(torch.ones(1), bad)
    with pytest.raises(AssertionError, match="structures"):
        assert_bitwise_equal((torch.ones(1),), [torch.ones(1)])


def test_repeatability_forward_backward_and_parameter_contracts():
    buffer = torch.zeros(2)
    with pytest.raises(AssertionError, match="forward.*bytes differ"):
        assert_repeatable(lambda: buffer.add_(1), (), backward=False)

    calls = []

    class ChangingBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            calls.append(grad.clone())
            return grad * len(calls)

    x = torch.ones(4, requires_grad=True)
    with pytest.raises(AssertionError, match="backward.*bytes differ"):
        assert_repeatable(ChangingBackward.apply, (x,))
    assert len(calls) == 2
    assert_bitwise_equal(calls[0], calls[1])
    assert x.grad is None

    module = torch.nn.Linear(4, 3)
    inp = torch.ones(2, 4, requires_grad=True)
    assert_repeatable(module, (inp,), parameters=tuple(module.parameters()))
    assert inp.grad is None and all(p.grad is None for p in module.parameters())

    with pytest.raises(ValueError, match="gradient targets"):
        assert_repeatable(lambda t: t + 1, (torch.ones(2),))


def test_dual_reference_tiers_and_elementwise_floor():
    assert DUAL_TIERS[1] == {"peak_floor": 1.8, "max_factor": 2.5, "rmse_factor": 2.0, "bias_factor": 5.0}
    assert DUAL_TIERS[2] == {"peak_floor": 2.5, "max_factor": 4.5, "rmse_factor": 3.5, "bias_factor": 5.0}
    assert RMSE_FLOOR_RATIO == 0.20
    assert BIAS_FLOOR_RATIO == 0.05

    with pytest.raises(ValueError, match="tier must be 1 or 2"):
        assert_dual_close(
            torch.ones(1, dtype=torch.bfloat16),
            torch.ones(1, dtype=torch.bfloat16),
            torch.ones(1, dtype=torch.float32),
            tier=3,
        )

    # Even when CPU baseline lands exactly on a BF16 grid point (0 error),
    # 1-ULP candidate differences within Tier 1 peak_floor must pass, including N=1.
    golden = torch.ones(1, dtype=torch.float64)
    baseline = torch.ones(1, dtype=torch.bfloat16)
    actual_ok = torch.tensor([1.0078125], dtype=torch.bfloat16)
    assert_dual_close(actual_ok, baseline, golden)

    actual_bad = torch.tensor([1.046875], dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="pointwise_mismatches"):
        assert_dual_close(actual_bad, baseline, golden)


def test_dual_reference_tier1_vs_tier2_and_rmse_bias_guards():
    golden = torch.linspace(-2.0, 2.0, 256, dtype=torch.float64)
    baseline = golden.to(torch.bfloat16)
    # Simulate a large-K reduction where CPU baseline has one 4x-budget tail outlier (0.04 at 0.0)
    # while bulk quantization RMSE remains small.
    baseline_with_tail = baseline.clone()
    baseline_with_tail[128] = (golden[128] + 0.04).to(torch.bfloat16)

    # Candidate hits a comparable tail outlier at a DIFFERENT index (different reduction tree): passes Tier 1.
    actual_tree_shifted = baseline.clone()
    actual_tree_shifted[64] = (golden[64] - 0.05).to(torch.bfloat16)
    assert_dual_close(actual_tree_shifted, baseline_with_tail, golden, tier=1)

    # Simulate tiled online-softmax / recurrent variance (3.5x baseline peak, 2.8x baseline RMSE):
    # fails Tier 1, passes Tier 2, and any degradation beyond Tier 2 fails hard.
    gen = torch.Generator(device="cpu").manual_seed(42)
    recurrent_noise = torch.randn(256, generator=gen, dtype=torch.float64) * 0.0055
    actual_tier2_ok = (golden + recurrent_noise).to(torch.bfloat16)
    actual_tier2_ok[32] = (golden[32] + 0.14).to(torch.bfloat16)
    with pytest.raises(AssertionError, match="tier=1 failed"):
        assert_dual_close(actual_tier2_ok, baseline_with_tail, golden, tier=1)
    assert_dual_close(actual_tier2_ok, baseline_with_tail, golden, tier=2)

    actual_tier2_fail = actual_tier2_ok.clone()
    actual_tier2_fail[32] = (golden[32] + 0.50).to(torch.bfloat16)
    with pytest.raises(AssertionError, match="tier=2 failed"):
        assert_dual_close(actual_tier2_fail, baseline_with_tail, golden, tier=2)

    # Candidate stays inside the relaxed pointwise bound everywhere, but degrades bulk elements:
    # caught by the global RMSE bound.
    actual_bulk_degraded = (golden + torch.where(torch.arange(256) % 2 == 0, 0.035, -0.035)).to(torch.bfloat16)
    with pytest.raises(AssertionError, match="rmse="):
        assert_dual_close(actual_bulk_degraded, baseline_with_tail, golden, tier=1)

    # Systematic one-sided truncation bias (+1.5e-5 on FP32) passes pointwise and RMSE,
    # and is caught by default signed mean-bias checking in Tier 1 / Tier 2!
    g_f32 = torch.linspace(0.5, 1.5, 4096, dtype=torch.float64)
    baseline_f32 = g_f32.to(torch.float32)
    actual_biased = (g_f32 + 1.5e-5).to(torch.float32)
    with pytest.raises(AssertionError, match="mean_bias="):
        assert_dual_close(actual_biased, baseline_f32, g_f32, tier=1)
    assert_dual_close(actual_biased, baseline_f32, g_f32, tier=1, bias_factor=None)


def test_dual_reference_metadata_and_special_values():
    # Pure FP32 budgets require FP64 golden, whereas low-precision BF16/FP16 budgets accept FP32 or FP64 golden
    # while still rejecting un-promoted low-precision goldens.
    with pytest.raises(AssertionError, match="float64"):
        assert_dual_close(torch.ones(2), torch.ones(2), torch.ones(2, dtype=torch.float32))
    assert_dual_close(
        torch.ones(2, dtype=torch.bfloat16),
        torch.ones(2, dtype=torch.bfloat16),
        torch.ones(2, dtype=torch.float32),
    )
    with pytest.raises(AssertionError, match="float32"):
        assert_dual_close(
            torch.ones(2, dtype=torch.bfloat16),
            torch.ones(2, dtype=torch.bfloat16),
            torch.ones(2, dtype=torch.bfloat16),
        )

    # Empty tensors and integer auxiliary leaves pass cleanly in nested containers.
    assert_dual_close(
        {"out": torch.empty(0, 4, dtype=torch.bfloat16), "idx": torch.tensor([1, 2], dtype=torch.int32), "opt": None},
        {"out": torch.empty(0, 4, dtype=torch.bfloat16), "idx": torch.tensor([1, 2], dtype=torch.int32), "opt": None},
        {"out": torch.empty(0, 4, dtype=torch.float64), "idx": torch.tensor([1, 2], dtype=torch.int32), "opt": None},
    )

    # Legitimate FP16 overflow (golden = 1e5 > 65504 -> +inf in both actual and baseline) passes,
    # whereas spurious candidate overflow when golden is finite in FP16 fails.
    golden_overflow = torch.tensor([1e5, -1e5, 1.0], dtype=torch.float64)
    fp16_ref = golden_overflow.to(torch.float16)
    assert_dual_close(fp16_ref.clone(), fp16_ref, golden_overflow)
    spurious_inf = fp16_ref.clone()
    spurious_inf[2] = float("inf")
    with pytest.raises(AssertionError, match="nonfinite_mismatches"):
        assert_dual_close(spurious_inf, fp16_ref, golden_overflow)

    # NaN on any side always fails.
    with pytest.raises(AssertionError, match="nonfinite_mismatches"):
        assert_dual_close(
            torch.tensor([float("nan")], dtype=torch.float32),
            torch.tensor([float("nan")], dtype=torch.float32),
            torch.tensor([float("nan")], dtype=torch.float64),
        )


@pytest.mark.parametrize("mismatch", [None, "output", "gradient", "non_diff_input"])
def test_check_dual_reference_forward_and_backward(mismatch):
    def op(x, weight, indices, *, scale=1.0, implementation="torch"):
        compute = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        selected = x.index_select(0, indices)
        y = torch.nn.functional.silu(selected.to(compute)) * weight.to(compute) * scale
        if implementation == "candidate":
            if mismatch == "output":
                y = y + 0.08
            elif mismatch == "gradient":
                y = y + 0.08 * (selected.to(compute) - selected.to(compute).detach())
        return y.to(x.dtype), indices

    torch.manual_seed(7)
    x = torch.randn(8, 16, dtype=torch.bfloat16)
    weight = torch.randn(16, dtype=torch.float32)
    indices = torch.tensor([0, 3, 5, 7], dtype=torch.long)
    inputs = (x, weight, indices)

    if mismatch in (None, "non_diff_input"):
        check_dual_reference(op, inputs, implementation="candidate", backward=mismatch is None, scale=0.5)
    else:
        pattern = r"output\[0\]" if mismatch == "output" else r"grad\[0\]"
        with pytest.raises(AssertionError, match=pattern):
            check_dual_reference(op, inputs, implementation="candidate", scale=0.5)
    assert not x.requires_grad and x.grad is None
    assert not weight.requires_grad and weight.grad is None


def test_auto_golden_dtype_and_float32_torch_references():
    assert resolve_golden_dtype(torch.bfloat16, "auto") == torch.float32
    assert resolve_golden_dtype(torch.float16, "auto") == torch.float32
    assert resolve_golden_dtype(torch.float8_e4m3fn, "auto") == torch.float32
    assert resolve_golden_dtype(torch.float8_e5m2, "auto") == torch.float32
    assert resolve_golden_dtype(torch.float32, "auto") == torch.float64
    assert resolve_golden_dtype(torch.float64, "auto") == torch.float64
    assert resolve_golden_dtype(torch.bfloat16, "float64") == torch.float64
    assert resolve_golden_dtype(torch.float32, torch.float32) == torch.float32

    from mojo_opset import functions as F

    gen = torch.Generator(device="cpu").manual_seed(123)
    q = torch.randn((2, 4, 8, 16), generator=gen, dtype=torch.bfloat16)
    k = torch.randn((2, 4, 8, 16), generator=gen, dtype=torch.bfloat16)
    cos = torch.randn((2, 8, 16), generator=gen, dtype=torch.bfloat16)
    sin = torch.randn((2, 8, 16), generator=gen, dtype=torch.bfloat16)
    check_dual_reference(
        F.rope,
        (q, k, cos, sin),
        implementation="torch",
        unsqueeze_dim=1,
    )

    s1 = torch.randn((6, 16), generator=gen, dtype=torch.bfloat16)
    s2 = torch.randn((6, 16), generator=gen, dtype=torch.bfloat16)
    check_dual_reference(
        F.swiglu,
        (s1, s2),
        implementation="torch",
    )

    # Pure FP32 inputs automatically promote to CPU FP64 golden.
    x_f32 = torch.randn((4, 16), generator=gen, dtype=torch.float32)
    w_f32 = torch.randn((16,), generator=gen, dtype=torch.float32)
    check_dual_reference(
        F.rms_norm,
        (x_f32, w_f32),
        implementation="torch",
        eps=1e-5,
    )


def test_relocate_callable_closures_partials_and_custom_containers():
    from functools import partial
    from types import SimpleNamespace

    captured_scale = torch.tensor([0.5, 1.5], dtype=torch.bfloat16)
    captured_mask_holder = SimpleNamespace(
        kv_num_blocks=torch.tensor([[[1]]], dtype=torch.int32),
        kv_indices=torch.tensor([[[[0]]]], dtype=torch.int32),
        dense_mask=torch.ones((1, 1, 4, 4), dtype=torch.bool),
    )

    def wrapped_op(x, bias, *, implementation="torch"):
        mask = captured_mask_holder.dense_mask[0, 0, : x.shape[0], : x.shape[0]]
        assert captured_scale.device == x.device
        assert mask.device == x.device
        if implementation == "torch" and x.dtype == torch.float64:
            assert captured_scale.dtype == torch.float64
            assert bias.dtype == torch.float64
        out = (mask.to(x.dtype) @ x) * captured_scale.to(x.dtype) + bias
        return out

    x = torch.randn((4, 2), dtype=torch.float32)
    bound = partial(wrapped_op, bias=torch.tensor([0.25, -0.25], dtype=torch.float32))
    check_dual_reference(bound, (x,), implementation="torch")
    assert captured_scale.dtype == torch.bfloat16


def test_dual_reference_cpu_cache_hit_and_invalidation(tmp_path, monkeypatch):
    monkeypatch.setenv("MOJO_DUAL_REF_CACHE_DIR", str(tmp_path))
    call_log = tmp_path / "calls.log"

    def op(x, *, implementation="torch"):
        return x * 2.0 + 0.5

    def counted_baseline(x):
        with open(str(call_log), "a") as f:
            f.write("b\n")
        return x * 2.0 + 0.5

    def counted_golden(x):
        with open(str(call_log), "a") as f:
            f.write("g\n")
        return x * 2.0 + 0.5

    # Capture str path rather than PosixPath so closures remain deterministically hashable.
    call_log = str(call_log)
    gen = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn((4, 8), generator=gen, dtype=torch.bfloat16)

    # First call populates cache; second identical call must reuse cached CPU baseline/golden.
    check_dual_reference(op, (x,), implementation="torch", baseline_fn=counted_baseline, golden_fn=counted_golden)
    assert open(call_log).read().splitlines() == ["b", "g"]
    assert len(list(tmp_path.glob("*.pt"))) == 1

    check_dual_reference(op, (x.clone(),), implementation="torch", baseline_fn=counted_baseline, golden_fn=counted_golden)
    assert open(call_log).read().splitlines() == ["b", "g"]

    # Changing a single element must miss the cache and recompute CPU references.
    x_mod = x.clone()
    x_mod[0, 0] = x_mod[0, 0] + 0.25
    check_dual_reference(op, (x_mod,), implementation="torch", baseline_fn=counted_baseline, golden_fn=counted_golden)
    assert open(call_log).read().splitlines() == ["b", "g", "b", "g"]
    assert len(list(tmp_path.glob("*.pt"))) == 2


def test_review_regressions_precision_and_cache(tmp_path, monkeypatch):
    from mojo_opset import functions as F
    from tests._dual_cache import cache_path_for

    # 1. FlashAttention FP16 finite inputs must not overflow intermediate PV to inf.
    q = torch.zeros(2, 1, 16, dtype=torch.float16)
    k = torch.zeros(2, 1, 16, dtype=torch.float16)
    v = torch.full((2, 1, 16), 40000.0, dtype=torch.float16)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    assert torch.equal(F.flash_attention(q, k, v, cu_q_lens=cu, cu_k_lens=cu, max_q_len=2, max_k_len=2, implementation="torch"), v)
    assert torch.equal(F.flash_attention_infer(q, k, v, cu_q_lens=cu, cu_k_lens=cu, max_q_len=2, max_k_len=2, implementation="torch"), v)

    # 2. assert_close preserves FP64 precision instead of truncating to FP32.
    x = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
    for a_val, b_val in ((1.0, 1.00000001), (1e40, 2e40)):
        with pytest.raises(AssertionError):
            assert_close(torch.tensor(a_val, dtype=torch.float64), torch.tensor(b_val, dtype=torch.float64), rtol=0.0, atol=0.0)

    # 4. Dual RMSE promotes to FP64 before squaring so large-magnitude errors do not overflow FP32.
    base_v = torch.tensor([1e24, -1e24] * 16, dtype=torch.bfloat16)
    cand_v = torch.nextafter(base_v, torch.full_like(base_v, float("inf")))
    with pytest.raises(AssertionError, match=r"rmse="):
        assert_dual_close(cand_v, base_v, base_v.float(), torch.bfloat16)

    # 5. Cache handles 0-D scalar tensors and distinguishes functions by defaults/code.
    monkeypatch.setenv("MOJO_DUAL_REF_CACHE_DIR", str(tmp_path))
    check_dual_reference(lambda t, **_kw: t + 1.0, (torch.tensor(1.0),), implementation=None, reference=lambda t: t + 1.0, backward=False)
    def make_ref(scale):
        def f(t, s=scale):
            return t * s
        return f
    p1 = cache_path_for(run_baseline=make_ref(1.0), run_golden=make_ref(1.0), baseline_inputs=(x,), baseline_kwargs={},
                        target_golden_dtype=torch.float32, backward=False, gradient_scale=1.0, upstream_seed=0)
    p2 = cache_path_for(run_baseline=make_ref(2.0), run_golden=make_ref(2.0), baseline_inputs=(x,), baseline_kwargs={},
                        target_golden_dtype=torch.float32, backward=False, gradient_scale=1.0, upstream_seed=0)
    assert p1 is not None and p2 is not None and p1 != p2

    # 5. apply_penalties_temperature preserves FP64 golden precision.
    logits64 = torch.tensor([[1.0, 1.0 + 1e-9]], dtype=torch.float64)
    pen_out = F.apply_penalties_temperature(logits64, [None], [0.0], [0.0], [1.0], temps=[1.0], implementation="torch")
    assert abs((pen_out[0, 1] - pen_out[0, 0]).item() - 1e-9) < 1e-15


def test_native_build_changes_select_only_native_backends():
    from tests._runner import _load_selection_rules, select_test_paths_for_changes

    rules = _load_selection_rules()
    for path in ("native/CMakeLists.txt", "native/cmake/npu.cmake", "native/build.sh"):
        for target in ("npu.a2", "npu.a5.950pr"):
            selected = select_test_paths_for_changes([path], target=target, implementation="native", rules=rules)
            assert selected == ["tests/functions", "tests/modules"], (path, target)
            for implementation in ("triton", "torch_npu", "unic"):
                selected = select_test_paths_for_changes([path], target=target, implementation=implementation, rules=rules)
                assert selected is None, (path, target, implementation)


def test_runner_sharding_selection_and_ref_device(monkeypatch):
    import types
    from tests._runner import GroupedShard, build_parser, select_test_paths

    # 1. GroupedShard splits oversized parametrized functions across cards.
    class DummyItem:
        def __init__(self, idx):
            self.parent = types.SimpleNamespace(nodeid="tests/functions/test_big.py")
            self.originalname = "test_big"
            self.name = f"test_big[{idx}]"

    items = [DummyItem(i) for i in range(25)]
    counts = []
    for rank in range(4):
        shard = GroupedShard(rank, 4)
        cfg = types.SimpleNamespace(hook=types.SimpleNamespace(pytest_deselected=lambda items: None))
        cur = list(items)
        shard.pytest_collection_modifyitems(cfg, cur)
        counts.append(len(cur))
    assert sum(counts) == 25 and max(counts) <= 9

    # 2. select_test_paths is table-driven: unmapped paths are ignored, common full-run
    #    triggers run the suite, and empty selections skip the job.
    from tests._runner import select_test_paths_for_changes

    assert select_test_paths(None) == ["tests/functions", "tests/modules"]
    assert select_test_paths_for_changes(["tests/functions/test_gemm.py"], target="npu.a2", implementation="triton") == [
        "tests/functions/test_gemm.py"
    ]
    # Unmapped paths are ignored (logged) instead of failing closed.
    assert select_test_paths_for_changes(
        ["native/src/npu_a2/unmapped_flash_bwd.cpp", "tests/functions/test_gemm.py"],
        target="npu.a2",
        implementation="native",
    ) == ["tests/functions/test_gemm.py"]
    assert select_test_paths_for_changes(["docs/guide.md"], target="npu.a2", implementation="triton") is None
    # Shared config and registration files must not pull in unrelated operator tests.
    for arch in ("a2", "a5"):
        assert select_test_paths_for_changes(
            [
                "mojo_opset/functions/__init__.py",
                "mojo_opset/kernels/torch/__init__.py",
                f"mojo_opset/config/npu_{arch}.yaml",
                f"mojo_opset/kernels/npu_{arch}_triton/__init__.py",
                f"mojo_opset/kernels/npu_{arch}_triton/gelu.py",
            ],
            target=f"npu.{arch}",
            implementation="triton",
        ) == ["tests/functions/test_gelu.py", "tests/modules/test_activation.py"]
    # Shared native headers and the common full-run triggers must run the full suite.
    assert select_test_paths_for_changes(
        ["native/src/npu_a2/common/torch_utils.h", "tests/functions/test_gemm.py"],
        target="npu.a2",
        implementation="native",
    ) == ["tests/functions", "tests/modules"]
    for infra in ("tests/_runner.py", "pyproject.toml", "tests/conftest.py"):
        assert select_test_paths_for_changes([infra], target="npu.a2", implementation="triton") == [
            "tests/functions", "tests/modules"
        ]
    # Wildcard job keys in common rules match concrete targets and implementations.
    assert select_test_paths_for_changes(
        ["x.py"],
        target="npu.a2",
        implementation="triton",
        rules=[{"paths": ["x.py"], "jobs": {"910b/*": "full"}}],
    ) == ["tests/functions", "tests/modules"]
    assert select_test_paths_for_changes(
        ["x.py"],
        target="npu.a2",
        implementation="triton",
        rules=[{"paths": ["x.py"], "jobs": {"950/*": "full"}}],
    ) is None
    # Jobs the change does not map onto skip instead of running the full suite.
    assert select_test_paths_for_changes(
        ["mojo_opset/kernels/npu_a5_triton/gelu.py"], target="npu.a2", implementation="triton"
    ) is None
    assert select_test_paths_for_changes(
        ["tests/ci/test_selection_public.yaml"], target="npu.a2", implementation="triton"
    ) is None
    # Stale rules selecting deleted files fail closed.
    assert select_test_paths_for_changes(
        ["mojo_opset/functions/gelu.py"],
        target="npu.a2",
        implementation="triton",
        rules=[{"paths": ["mojo_opset/functions/gelu.py"], "jobs": {"910b/triton": ["tests/functions/gone.py"]}}],
    ) == ["tests/functions", "tests/modules"]
    args = build_parser().parse_args(["--target", "npu.a5.950pr", "--devices", "0,1", "--ref-device", "device"])
    assert args.target == "npu.a5.950pr" and args.devices == "0,1" and args.ref_device == "device"

    # 3. MOJO_REF_DEVICE=device runs same-device single-reference forward+backward check.
    called = []

    def op(x, implementation=None):
        called.append((implementation, x.dtype))
        return x * 2.0 + 1.0

    monkeypatch.setenv("MOJO_REF_DEVICE", "device")
    check_dual_reference(op, (torch.randn(8, dtype=torch.bfloat16),), implementation="triton")
    assert called == [("triton", torch.bfloat16), ("torch", torch.bfloat16)]
