"""Accuracy tests for ``functions.fused_moe_gate`` (Kimi-K3 MoE gate).

The operator is the whole gate: ``linear`` -> ``sigmoid`` -> bias-corrected
top-k -> unbiased gather -> renormalize -> scale -> cast back to the input
dtype/shape.

Coverage groups:

* parity with the device ``torch`` provider (dtype x shape x renormalize),
* token tails, non-power-of-two expert widths and non-contiguous layouts,
* the A2 three-route path and the A5 wide-expert-axis guards,
* Tier 1 dual reference (CPU same-precision baseline + higher-precision golden),
* pinned router contracts, the fp64 reference-only path, and rejected inputs.
"""

import pytest
import torch

from mojo_opset import functions as F

from .._checks import assert_close
from .._checks import check_dual_reference

KIMI_HIDDEN = 7168
KIMI_EXPERTS = 896
KIMI_TOPK = 16

SHAPES = [
    (1, KIMI_HIDDEN),
    (8, KIMI_HIDDEN),
    (128, KIMI_HIDDEN),
    (1024, KIMI_HIDDEN),
    (4096, KIMI_HIDDEN),
]

# Tails around the router tile heights and the Cube tile rows, plus the
# chunked-path threshold.
TOKEN_TAILS = [
    0, 1, 15, 16, 17, 33, 63, 64, 65, 127, 128, 129,
    1023, 1024, 1025, 4095, 4096, 4097, 8191, 8192, 8193,
]

NON_POT_EXPERTS = [(33, 900), (33, 1000), (128, 1025), (128, 2047)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _run(hidden, weight, bias, *, implementation=None, top_k=KIMI_TOPK, **kwargs):
    return F.fused_moe_gate(
        hidden, weight, bias, top_k, implementation=implementation, **kwargs
    )


def _run_weights(hidden, weight, bias, *, implementation=None, top_k=KIMI_TOPK, **kwargs):
    """Weights only: discrete indices are compared device-side, not to the CPU."""
    return _run(hidden, weight, bias, implementation=implementation, top_k=top_k, **kwargs)[1]


def _make_inputs(shape, device, dtype=torch.float32, num_experts=KIMI_EXPERTS, seed=0):
    torch.manual_seed(seed)
    hidden = torch.randn(shape, device=device, dtype=dtype)
    weight = torch.randn(num_experts, shape[-1], device=device, dtype=dtype)
    bias = torch.randn(num_experts, device=device, dtype=torch.float32)
    return hidden, weight, bias


def _as_sets(weight, index):
    """Order is not part of the contract: align weights by sorted index."""
    order = torch.argsort(index, dim=-1)
    return torch.gather(index, -1, order), torch.gather(weight, -1, order)


def _assert_equivalent(actual, expected, dtype, *, hidden=None, weight=None, bias=None):
    actual_index, actual_weight = actual
    expected_index, expected_weight = expected
    assert actual_index.dtype == expected_index.dtype == torch.int64
    assert actual_weight.dtype == expected_weight.dtype == dtype
    assert actual_index.shape == expected_index.shape
    assert actual_weight.shape == expected_weight.shape

    top_k = actual_index.shape[-1]
    a_index, a_weight = _as_sets(actual_weight, actual_index)
    e_index, e_weight = _as_sets(expected_weight, expected_index)
    a_index = a_index.reshape(-1, top_k)
    a_weight = a_weight.reshape(-1, top_k)
    e_index = e_index.reshape(-1, top_k)
    e_weight = e_weight.reshape(-1, top_k)
    actual_2d = actual_index.reshape(-1, top_k)
    expected_2d = expected_index.reshape(-1, top_k)
    same_rows = torch.eq(a_index, e_index).all(-1)
    if not same_rows.all():
        # Equal ranking scores are a legitimate tie: the reference ``topk`` and
        # the A2 two-stage route may order them differently.  Recompute the
        # reference score for the few differing rows only.
        bad_rows = (~same_rows).nonzero().flatten()
        if hidden is None:
            raise AssertionError("selected expert sets differ")
        rows_f = hidden.reshape(-1, hidden.shape[-1])[bad_rows].float()
        choice = torch.sigmoid(torch.nn.functional.linear(rows_f, weight.float()))
        choice = choice + bias.float()
        for pos, row in enumerate(bad_rows.tolist()):
            only_a = sorted(set(actual_2d[row].tolist()) - set(expected_2d[row].tolist()))
            only_e = sorted(set(expected_2d[row].tolist()) - set(actual_2d[row].tolist()))
            assert len(only_a) == len(only_e) and only_a, (
                f"selected expert sets differ at row {row}"
            )
            vals_a = choice[pos, only_a]
            vals_e = choice[pos, only_e]
            assert torch.allclose(vals_a, vals_e, rtol=1e-6, atol=1e-6), (
                f"selected expert sets differ at row {row} on non-tied scores: "
                f"{vals_a.tolist()} vs {vals_e.tolist()}"
            )
    if a_index.numel() and a_index.shape[-1] > 1:
        assert not torch.any(a_index[..., 1:] == a_index[..., :-1]), "duplicate expert"
    # Tied rows are valid under either ordering, so only the untied rows have a
    # positional weight contract.
    assert_close(a_weight[same_rows], e_weight[same_rows], a_weight.dtype)


def _check_against_torch(accuracy_backend, hidden, weight, bias, dtype, **kwargs):
    """Run the candidate and the device torch provider on the same inputs."""
    implementation, _, _ = accuracy_backend
    expected = _run(hidden, weight, bias, implementation="torch", **kwargs)
    actual = _run(hidden, weight, bias, implementation=implementation, **kwargs)
    _assert_equivalent(actual, expected, dtype, hidden=hidden, weight=weight, bias=bias)
    return actual


def _check_dual_weights(accuracy_backend, hidden, weight, bias):
    implementation, _, _ = accuracy_backend
    check_dual_reference(
        _run_weights,
        (hidden, weight, bias),
        implementation=implementation,
        backward=False,
        tier=1,
    )


# ---------------------------------------------------------------------------
# Parity with the device torch provider
# ---------------------------------------------------------------------------
@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.accuracy
def test_fused_moe_gate(accuracy_backend, shape, dtype, renormalize):
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs(shape, device, dtype=dtype)
    _check_against_torch(
        accuracy_backend, hidden, weight, bias, dtype, renormalize=renormalize
    )


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("top_k", [1, 8, KIMI_TOPK])
@pytest.mark.accuracy
def test_fused_moe_gate_topk_and_scale(accuracy_backend, top_k):
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs((33, KIMI_HIDDEN), device, seed=1)
    _check_against_torch(
        accuracy_backend,
        hidden,
        weight,
        bias,
        torch.float32,
        top_k=top_k,
        routed_scaling_factor=2.5,
    )


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("top_k", [1, KIMI_TOPK])
@pytest.mark.parametrize("scale", [0.0, 1e-3, 1.0, 2.5, 1e3])
@pytest.mark.accuracy
def test_fused_moe_gate_scaling_extremes(accuracy_backend, top_k, scale):
    """Zero/tiny/large scaling factors and top_k=1 (no renorm) are exact."""
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs((33, KIMI_HIDDEN), device, seed=6)
    _check_against_torch(
        accuracy_backend,
        hidden,
        weight,
        bias,
        torch.float32,
        top_k=top_k,
        routed_scaling_factor=scale,
    )


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("num_tokens", [257, 1024])
@pytest.mark.accuracy
def test_fused_moe_gate_non_pot_top_k(accuracy_backend, num_tokens):
    """A non-power-of-two top_k exercises the padded slot columns on both routes."""
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs((num_tokens, KIMI_HIDDEN), device, seed=13)
    _check_against_torch(accuracy_backend, hidden, weight, bias, torch.float32, top_k=6)


# ---------------------------------------------------------------------------
# Token tails, expert widths, layouts and shapes
# ---------------------------------------------------------------------------
@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("num_tokens", TOKEN_TAILS)
@pytest.mark.accuracy
def test_fused_moe_gate_token_tails(accuracy_backend, num_tokens):
    """Decode tails, Cube/router tile boundaries and empty batches."""
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs((num_tokens, KIMI_HIDDEN), device, seed=2)
    _check_against_torch(accuracy_backend, hidden, weight, bias, torch.float32)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("num_tokens,num_experts", NON_POT_EXPERTS)
@pytest.mark.accuracy
def test_fused_moe_gate_non_power_of_two_experts(accuracy_backend, num_tokens, num_experts):
    """Non-power-of-two expert counts are padded to a power of two and masked."""
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs(
        (num_tokens, KIMI_HIDDEN), device, num_experts=num_experts, seed=3
    )
    _check_against_torch(accuracy_backend, hidden, weight, bias, torch.float32)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.accuracy
def test_fused_moe_gate_wide_expert_axis(accuracy_backend):
    """A5 supports padded axes up to 8192 and rejects the UB-overflow range."""
    implementation, target, device = accuracy_backend
    if "a5" not in target:
        pytest.skip("A5 expert-axis row-tile limit")

    hidden, weight, bias = _make_inputs((8, 64), device, num_experts=6144, seed=16)
    actual = _check_against_torch(
        accuracy_backend, hidden, weight, bias, torch.float32
    )
    assert actual[0].shape == (8, KIMI_TOPK)

    hidden, weight, bias = _make_inputs((64, 64), device, num_experts=8192, seed=17)
    with pytest.raises(ValueError, match="only up to 32 token rows"):
        _run(hidden, weight, bias, implementation=implementation)

    hidden, weight, bias = _make_inputs((8, 64), device, num_experts=12288, seed=18)
    with pytest.raises(ValueError, match="at most 8192 padded experts"):
        _run(hidden, weight, bias, implementation=implementation)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("num_tokens", [8, 128, 1024])
@pytest.mark.parametrize("layout", ["transposed", "strided-bias", "permuted-3d", "transposed-weight"])
@pytest.mark.accuracy
def test_fused_moe_gate_non_contiguous_inputs(accuracy_backend, num_tokens, layout):
    """The wrapper normalises dense-permuted activations and strided bias/weight."""
    _, _, device = accuracy_backend
    torch.manual_seed(4)
    weight = torch.randn(KIMI_EXPERTS, KIMI_HIDDEN, device=device)
    bias = torch.randn(KIMI_EXPERTS, device=device)
    if layout == "transposed":
        hidden = torch.randn(KIMI_HIDDEN, num_tokens, device=device).t()
    elif layout == "strided-bias":
        hidden = torch.randn(num_tokens, KIMI_HIDDEN, device=device)
        bias = torch.randn(2 * KIMI_EXPERTS, device=device)[::2]
    elif layout == "permuted-3d":
        hidden = torch.randn(num_tokens, 2, KIMI_HIDDEN, device=device).permute(1, 0, 2)
    else:
        hidden = torch.randn(num_tokens, KIMI_HIDDEN, device=device)
        weight = torch.randn(KIMI_HIDDEN, KIMI_EXPERTS, device=device).t()

    assert not hidden.is_contiguous() or not bias.is_contiguous() or not weight.is_contiguous()
    actual = _check_against_torch(
        accuracy_backend, hidden, weight, bias, torch.float32
    )
    assert actual[0].shape == (*hidden.shape[:-1], KIMI_TOPK)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize(
    "shape", [(KIMI_HIDDEN,), (2, 64, KIMI_HIDDEN), (2, 3, 5, KIMI_HIDDEN), (2, 0, KIMI_HIDDEN)]
)
@pytest.mark.accuracy
def test_fused_moe_gate_multidim_output_shape(accuracy_backend, shape):
    """Only the hidden axis is replaced; every leading dim is preserved."""
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs(shape, device, seed=5)
    actual = _check_against_torch(accuracy_backend, hidden, weight, bias, torch.float32)
    assert actual[0].shape == actual[1].shape == (*shape[:-1], KIMI_TOPK)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("num_tokens", [12288, 20000])
@pytest.mark.accuracy
def test_fused_moe_gate_large_batch_repeatable(accuracy_backend, num_tokens):
    """Large prefill batches match the reference on repeated calls.

    The gate keeps no per-shape state, so a second call on the same buffers
    must reproduce both the selected experts and the weights. The weight is
    scaled as in the model so the logits are O(1): raw ``randn`` logits saturate
    hundreds of experts to ``sigmoid == 1.0`` and create exact fp32 ties at the
    top-k boundary, where the A2 two-stage route and the reference ``topk``
    legitimately order equally-ranked experts differently.
    """
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs((num_tokens, KIMI_HIDDEN), device, dtype=torch.bfloat16, seed=14)
    weight = (weight * KIMI_HIDDEN**-0.5).to(torch.bfloat16)
    _check_against_torch(accuracy_backend, hidden, weight, bias, torch.bfloat16)
    _check_against_torch(accuracy_backend, hidden, weight, bias, torch.bfloat16)


# ---------------------------------------------------------------------------
# Dual reference
# ---------------------------------------------------------------------------
_DUAL_CASES = [
    (32, torch.float32),
    (64, torch.bfloat16),
    (64, torch.float16),
    (128, torch.float32),
]


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("num_tokens,dtype", _DUAL_CASES)
@pytest.mark.accuracy
def test_fused_moe_gate_dual_reference(accuracy_backend, num_tokens, dtype):
    """Tier 1: CPU same-precision baseline plus a higher-precision CPU golden.

    Only the continuous weights are compared; near-tie expert ordering can
    differ between the CPU reference and the NPU kernel and stays in the
    device-side set comparison.
    """
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs(
        (num_tokens, KIMI_HIDDEN), device, dtype=dtype, seed=7
    )
    _check_dual_weights(accuracy_backend, hidden, weight, bias)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("distribution", ["shifted-scales", "magnitude-spread", "saturated"])
@pytest.mark.accuracy
def test_fused_moe_gate_dual_reference_distributions(accuracy_backend, distribution):
    """Non-zero means, expert-wise magnitude spread and sigmoid saturation.

    The gate weight is rescaled so the logits are O(1) (unsaturated) or
    O(4) (mostly saturated), the regime where the bias correction decides the
    winner and where a sloppy second sigmoid would show up.
    """
    _, _, device = accuracy_backend
    torch.manual_seed(8)
    num_tokens, dtype = 128, torch.bfloat16
    hidden = torch.randn(num_tokens, KIMI_HIDDEN, device=device, dtype=dtype)
    bias = torch.rand(KIMI_EXPERTS, device=device)
    if distribution == "shifted-scales":
        weight = torch.randn(KIMI_EXPERTS, KIMI_HIDDEN, device=device)
        weight = (weight * KIMI_HIDDEN**-0.5).to(dtype)
        bias = bias * 2.0 - 0.5
    elif distribution == "magnitude-spread":
        scales = 10.0 ** ((torch.arange(KIMI_EXPERTS, device=device) % 7) - 3)
        weight = torch.randn(KIMI_EXPERTS, KIMI_HIDDEN, device=device)
        weight = (weight * KIMI_HIDDEN**-0.5 * scales[:, None]).to(dtype)
        bias = bias * 1.5 + 0.25
    else:
        weight = torch.randn(KIMI_EXPERTS, KIMI_HIDDEN, device=device)
        weight = (weight * 4.0 * KIMI_HIDDEN**-0.5).to(dtype)
    _check_dual_weights(accuracy_backend, hidden, weight, bias)


# ---------------------------------------------------------------------------
# Pinned contracts
# ---------------------------------------------------------------------------
@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.accuracy
def test_fused_moe_gate_tie_break_contract(accuracy_backend):
    """All-equal experts select the first top_k ids and renormalise to 1/top_k."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu"):
        pytest.skip("Triton tie-break contract")
    hidden = torch.zeros(4, KIMI_HIDDEN, device=device, dtype=torch.float32)
    weight = torch.zeros(KIMI_EXPERTS, KIMI_HIDDEN, device=device, dtype=torch.float32)
    bias = torch.zeros(KIMI_EXPERTS, device=device, dtype=torch.float32)

    index, gate_weight = _run(hidden, weight, bias, implementation=implementation)
    expected_index = torch.arange(KIMI_TOPK, device=device, dtype=torch.int64)
    assert torch.equal(torch.sort(index, -1).values, expected_index.expand(4, KIMI_TOPK))
    assert_close(
        gate_weight,
        torch.full((4, KIMI_TOPK), 1.0 / KIMI_TOPK, device=device),
        torch.float32,
    )


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.accuracy
def test_fused_moe_gate_bias_dominates_selection(accuracy_backend):
    """A huge correction bias wins the first slot but does not inflate the weight."""
    implementation, _, device = accuracy_backend
    hidden = torch.zeros(4, KIMI_HIDDEN, device=device, dtype=torch.float32)
    weight = torch.zeros(KIMI_EXPERTS, KIMI_HIDDEN, device=device, dtype=torch.float32)
    bias = torch.zeros(KIMI_EXPERTS, device=device, dtype=torch.float32)
    bias[100] = 1e4

    index, gate_weight = _run(hidden, weight, bias, implementation=implementation)
    assert torch.all(index[:, 0] == 100)
    assert_close(
        gate_weight,
        torch.full((4, KIMI_TOPK), 1.0 / KIMI_TOPK, device=device),
        torch.float32,
    )


# ---------------------------------------------------------------------------
# Reference-only fp64 and rejected inputs
# ---------------------------------------------------------------------------
@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.accuracy
def test_fused_moe_gate_fp64_reference_only(accuracy_backend):
    """fp64 runs on the ``torch`` reference; the Triton providers reject it."""
    _, _, device = accuracy_backend
    torch.manual_seed(15)
    hidden = torch.randn(8, 64, dtype=torch.float64)
    weight = torch.randn(32, 64, dtype=torch.float64)
    bias = torch.randn(32, dtype=torch.float64)

    index, gate_weight = _run(hidden, weight, bias, implementation="torch", top_k=4)
    assert gate_weight.dtype == torch.float64
    scores = torch.sigmoid(hidden @ weight.t())
    assert torch.equal(
        torch.sort(index, -1).values,
        torch.sort(torch.topk(scores + bias, 4, -1).indices, -1).values,
    )

    hidden = hidden.to(device)
    weight = weight.to(device)
    bias = bias.to(device)
    with pytest.raises(TypeError):
        _run(hidden, weight, bias, implementation="triton", top_k=4)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("top_k", [0, -1, KIMI_EXPERTS + 1, 1024])
@pytest.mark.accuracy
def test_fused_moe_gate_rejects_invalid_top_k(accuracy_backend, top_k):
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs((4, KIMI_HIDDEN), device)
    with pytest.raises(ValueError):
        _run(hidden, weight, bias, implementation="torch", top_k=top_k)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.parametrize("top_k", [16.0, True])
@pytest.mark.accuracy
def test_fused_moe_gate_rejects_non_int_top_k(accuracy_backend, top_k):
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs((4, KIMI_HIDDEN), device)
    with pytest.raises(TypeError):
        _run(hidden, weight, bias, implementation="torch", top_k=top_k)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.accuracy
def test_fused_moe_gate_accepts_top_k_equal_experts(accuracy_backend):
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs((8, 64), device, num_experts=64, seed=10)
    _check_against_torch(accuracy_backend, hidden, weight, bias, torch.float32, top_k=64)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.accuracy
def test_fused_moe_gate_rejects_invalid_shapes_and_dtypes(accuracy_backend):
    _, _, device = accuracy_backend
    hidden, weight, bias = _make_inputs((4, KIMI_HIDDEN), device)

    with pytest.raises(ValueError):
        _run(hidden, weight, bias[:-1], implementation="torch")
    with pytest.raises(ValueError):
        _run(hidden, weight, bias.to(torch.int32), implementation="torch")
    with pytest.raises(ValueError):
        _run(hidden, weight[:, :-1], bias, implementation="torch")
    with pytest.raises(ValueError):
        _run(hidden, weight.to(torch.bfloat16), bias, implementation="torch")
    with pytest.raises(ValueError):
        _run(hidden.unsqueeze(0), weight.unsqueeze(0), bias, implementation="torch")
    with pytest.raises(TypeError):
        _run(hidden.tolist(), weight, bias, implementation="torch")


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.accuracy
def test_fused_moe_gate_rejects_empty_hidden_size(accuracy_backend):
    """A zero-width hidden axis has no logits, so every provider rejects it."""
    _, _, device = accuracy_backend
    hidden = torch.zeros(4, 0, device=device)
    weight = torch.zeros(KIMI_EXPERTS, 0, device=device)
    bias = torch.zeros(KIMI_EXPERTS, device=device)

    for implementation in ("torch", None):
        with pytest.raises(ValueError):
            _run(hidden, weight, bias, implementation=implementation)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.accuracy
def test_fused_moe_gate_rejects_expert_axis_wider_than_ub(accuracy_backend):
    """The A2 router tiles the whole expert axis; too wide must raise, not fail to compile."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or target != "npu.a2":
        pytest.skip("A2 router UB limit")
    hidden, weight, bias = _make_inputs((4, 64), device, num_experts=16384, seed=11)

    with pytest.raises(NotImplementedError):
        _run(hidden, weight, bias, implementation=implementation)


@pytest.mark.api("functions.fused_moe_gate")
@pytest.mark.accuracy
def test_fused_moe_gate_wide_expert_axis_uses_scan_route(accuracy_backend):
    """Above the epilogue UB limit the A2 router falls back to the scan route."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or target != "npu.a2":
        pytest.skip("A2 router UB limit")
    hidden, weight, bias = _make_inputs((1024, 64), device, num_experts=6144, seed=12)
    weight = weight * 64**-0.5

    _check_against_torch(accuracy_backend, hidden, weight, bias, torch.float32)
