"""Accuracy and contract tests for functions.recurrent_gated_delta_rule_decode."""

import inspect

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from tests._checks import assert_close
from tests._checks import check_dual_reference

# Kept from the week4 operator suite: the reference rounding of a 16-bit output
# is 2^-7 (bf16) / 2^-10 (fp16), and the FP32 state was validated at 2^-13.
OUTPUT_TOLERANCES = {
    torch.bfloat16: 2**-7,
    torch.float16: 2**-10,
}
STATE_TOLERANCE = 2**-13

FROZEN_PARAMETERS = (
    "query",
    "key",
    "value",
    "b",
    "a",
    "A_log",
    "dt_bias",
    "initial_state",
)
FROZEN_RETURN = tuple[torch.Tensor, torch.Tensor]


def _case(case_id, dtype, batch, num_k_heads, num_v_heads, head_k_dim, head_v_dim, seed, **kwargs):
    return dict(
        case_id=case_id,
        dtype=dtype,
        batch=batch,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        seed=seed,
        **kwargs,
    )


CASES = [
    _case("bf16-mha-zero-state", torch.bfloat16, 2, 4, 4, 64, 64, 1, zero_state=True),
    _case("bf16-mha-nonzero-state", torch.bfloat16, 2, 4, 4, 64, 64, 2),
    _case("bf16-gqa-repeat4", torch.bfloat16, 2, 2, 8, 64, 64, 3),
    _case("fp16-mha", torch.float16, 2, 4, 4, 64, 64, 4),
    _case("fp16-gqa-repeat2", torch.float16, 4, 4, 8, 64, 128, 5),
    _case("bf16-nonpow2-dk95-dv64", torch.bfloat16, 2, 2, 4, 95, 64, 6),
    _case("fp16-nonpow2-dk64-dv95", torch.float16, 2, 4, 4, 64, 95, 7),
    _case("bf16-noncontiguous-mha", torch.bfloat16, 2, 4, 4, 64, 64, 8, noncontiguous=True),
    _case("fp16-noncontiguous-gqa", torch.float16, 2, 2, 8, 95, 64, 9, noncontiguous=True),
    _case("zero-query-and-key-eps", torch.bfloat16, 2, 2, 8, 64, 64, 10, zero_qk=True),
    _case("softplus-threshold-branches", torch.float16, 2, 4, 4, 64, 64, 11, gate_mode="softplus_threshold"),
    _case("strong-decay", torch.bfloat16, 2, 2, 4, 64, 64, 12, gate_mode="strong_decay"),
    _case("weak-decay", torch.float16, 2, 2, 4, 64, 64, 13, gate_mode="weak_decay"),
    _case("beta-sigmoid-extremes", torch.bfloat16, 2, 2, 8, 64, 64, 14, gate_mode="beta_extremes"),
    _case("bf16-dk128-dv64", torch.bfloat16, 1, 4, 8, 128, 64, 15),
    _case("fp16-nonpow2-both", torch.float16, 2, 2, 2, 95, 31, 16),
    _case("bf16-all-dims-one", torch.bfloat16, 1, 1, 1, 1, 1, 17),
    _case("fp16-all-dims-one", torch.float16, 1, 1, 1, 1, 1, 18),
    _case("bf16-gqa-repeat3", torch.bfloat16, 2, 2, 6, 64, 64, 19),
    _case("fp16-odd-num-v-heads", torch.float16, 2, 1, 3, 64, 64, 20),
]


def _to_device(tensor, device, noncontiguous=False):
    if not noncontiguous:
        return tensor.to(device)
    base = torch.zeros((*tensor.shape[:-1], tensor.shape[-1] * 2), dtype=tensor.dtype, device=device)
    view = base[..., ::2]
    view.copy_(tensor.to(device))
    assert not view.is_contiguous()
    return view


def _make_inputs(case, device):
    gen = torch.Generator().manual_seed(case["seed"])
    dtype = case["dtype"]
    batch = case["batch"]
    hk = case["num_k_heads"]
    hv = case["num_v_heads"]
    dk = case["head_k_dim"]
    dv = case["head_v_dim"]

    def randn(shape):
        # 常规用例严格按社区标准各占 50%：均匀分布 [-5, 5]，或随机
        # mu∈[-5, 5]、sigma∈[0.1, 2] 的正态分布。定向边界值在下方覆盖。
        distribution = "uniform" if case["seed"] % 2 else "normal"
        if distribution == "uniform":
            return torch.rand(shape, generator=gen, dtype=torch.float32) * 10.0 - 5.0
        mu = torch.empty((), dtype=torch.float32).uniform_(-5.0, 5.0, generator=gen)
        sigma = torch.empty((), dtype=torch.float32).uniform_(0.1, 2.0, generator=gen)
        return torch.randn(shape, generator=gen, dtype=torch.float32) * sigma + mu

    query = randn((batch, 1, hk, dk)).to(dtype)
    key = randn((batch, 1, hk, dk)).to(dtype)
    value = randn((batch, 1, hv, dv)).to(dtype)
    beta_input = randn((batch, 1, hv)).to(dtype)
    a = randn((batch, 1, hv)).to(dtype)
    a_log = randn((hv,))
    dt_bias = randn((hv,))
    initial_state = randn((batch, hv, dk, dv))

    if case.get("zero_state"):
        initial_state.zero_()
    if case.get("zero_qk"):
        query[:, :, 0].zero_()
        key[:, :, 0].zero_()

    gate_mode = case.get("gate_mode", "random")
    if gate_mode == "softplus_threshold":
        a.zero_()
        thresholds = torch.tensor([19.99, 20.0, 20.01, -20.0, 0.0])
        dt_bias = thresholds.repeat((hv + thresholds.numel() - 1) // thresholds.numel())[:hv]
    elif gate_mode == "strong_decay":
        a.fill_(1.0)
        a_log.fill_(torch.log(torch.tensor(4.0)))
        dt_bias.zero_()
    elif gate_mode == "weak_decay":
        a.fill_(-4.0)
        a_log.fill_(-8.0)
        dt_bias.zero_()
    elif gate_mode == "beta_extremes":
        beta_pattern = torch.tensor([-8.0, 8.0, 0.0], dtype=dtype)
        beta_input = beta_pattern.repeat((hv + 2) // 3)[:hv].view(1, 1, hv).expand(batch, 1, hv).clone()

    tensors = (query, key, value, beta_input, a, a_log, dt_bias, initial_state)
    return tuple(_to_device(t, device, case.get("noncontiguous", False)) for t in tensors)


@pytest.mark.reference
def test_decode_interface_is_frozen():
    signature = inspect.signature(F.recurrent_gated_delta_rule_decode)
    parameters = tuple(signature.parameters)
    assert parameters == (*FROZEN_PARAMETERS, "implementation")
    implementation = signature.parameters["implementation"]
    assert implementation.kind is inspect.Parameter.KEYWORD_ONLY
    assert implementation.default is None
    assert signature.return_annotation == FROZEN_RETURN


@pytest.mark.api("functions.recurrent_gated_delta_rule_decode")
@pytest.mark.parametrize("case", CASES, ids=[case["case_id"] for case in CASES])
@pytest.mark.accuracy
def test_decode_matches_dual_reference(accuracy_backend, case):
    implementation, _, device = accuracy_backend
    check_dual_reference(
        F.recurrent_gated_delta_rule_decode,
        _make_inputs(case, device),
        implementation=implementation,
        backward=False,
    )


@pytest.mark.api("functions.recurrent_gated_delta_rule_decode")
@pytest.mark.parametrize("case", CASES, ids=[case["case_id"] for case in CASES])
@pytest.mark.accuracy
def test_decode_matches_torch_golden(accuracy_backend, case):
    implementation, _, device = accuracy_backend
    inputs = _make_inputs(case, device)
    state_before = inputs[-1].clone()
    dtype = case["dtype"]

    actual_output, actual_state = F.recurrent_gated_delta_rule_decode(*inputs, implementation=implementation)
    expected_output, expected_state = F.recurrent_gated_delta_rule_decode(*inputs, implementation="torch")

    assert actual_output.shape == expected_output.shape
    assert actual_state.shape == expected_state.shape
    assert actual_output.dtype == dtype
    assert actual_state.dtype == torch.float32
    assert torch.equal(inputs[-1], state_before), "initial_state was modified in place"
    assert_close(
        actual_output,
        expected_output,
        rtol=OUTPUT_TOLERANCES[dtype],
        atol=OUTPUT_TOLERANCES[dtype],
        name="output",
    )
    assert_close(
        actual_state,
        expected_state,
        rtol=STATE_TOLERANCE,
        atol=STATE_TOLERANCE,
        name="final_state",
    )


@pytest.mark.api("functions.recurrent_gated_delta_rule_decode")
@pytest.mark.accuracy
def test_decode_fp16_beta_subnormal_fallback(accuracy_backend):
    """Beta below 2^-14 exercises the device-cast fallback of the RNE rounding."""
    implementation, _, device = accuracy_backend
    if implementation == "torch":
        pytest.skip("the torch reference has no rounding fallback branch")
    dtype = torch.float16
    gen = torch.Generator().manual_seed(21)
    batch, hk, hv, dk, dv = 2, 2, 4, 64, 64
    inputs = (
        torch.randn((batch, 1, hk, dk), generator=gen).to(dtype).to(device),
        torch.randn((batch, 1, hk, dk), generator=gen).to(dtype).to(device),
        torch.randn((batch, 1, hv, dv), generator=gen).to(dtype).to(device),
        torch.tensor([-20.0, -12.0, -10.0, -8.0], dtype=dtype).view(1, 1, hv).expand(batch, 1, hv).clone().to(device),
        torch.zeros((batch, 1, hv), dtype=dtype).to(device),
        torch.zeros((hv,)).to(device),
        torch.zeros((hv,)).to(device),
        (torch.randn((batch, hv, dk, dv), generator=gen) * 0.25).to(device),
    )
    actual_output, actual_state = F.recurrent_gated_delta_rule_decode(*inputs, implementation=implementation)
    expected_output, expected_state = F.recurrent_gated_delta_rule_decode(*inputs, implementation="torch")
    assert_close(
        actual_output,
        expected_output,
        rtol=OUTPUT_TOLERANCES[dtype],
        atol=OUTPUT_TOLERANCES[dtype],
        name="output",
    )
    assert_close(
        actual_state,
        expected_state,
        rtol=STATE_TOLERANCE,
        atol=STATE_TOLERANCE,
        name="final_state",
    )


@pytest.mark.api("functions.recurrent_gated_delta_rule_decode")
def test_decode_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith(("npu.a2", "npu.a5")):
        pytest.skip("NPU Triton fake metadata")
    preload("recurrent_gated_delta_rule_decode", implementation="triton", target=target)
    ops = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    inputs = _make_inputs(CASES[1], device)
    torch.library.opcheck(
        ops.recurrent_gated_delta_rule_decode_fwd.default,
        inputs,
        test_utils=("test_faketensor",),
    )
