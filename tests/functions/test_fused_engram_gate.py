# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Case matrix adapted for Ascend NPU by the mojo_opset contributors.
import pytest
import torch

from mojo_opset import functions
from mojo_opset import preload
from tests._checks import assert_close
from tests._compile import compile_fullgraph

# Original vLLM-ascend engram gate cases (test_engram_gate.py): decode
# tails, the DeepSeek V4.1 profile batch (132 x 5120), strided token rows
# and the small 96-channel config, in rotated (QuaRot) and native bases.
# Generalization adds an empty batch, odd hidden tails, a single stream and
# a wide hc_mult. Rotated cases need hidden_size divisible by 32.
ENGATE_CASES = [
    pytest.param(1, 4, 96, False, True, id="orig-decode-1x96-rotated"),
    pytest.param(132, 4, 5120, False, True, id="orig-profile-132x5120-rotated"),
    pytest.param(432, 4, 5120, True, True, id="orig-strided-432x5120-rotated"),
    pytest.param(7, 4, 96, True, False, id="orig-strided-7x96-native"),
    pytest.param(0, 4, 5120, False, True, id="empty-batch"),
    pytest.param(33, 4, 5137, False, False, id="odd-hidden-33x5137"),
    pytest.param(2, 1, 513, False, False, id="single-stream-2x513"),
    pytest.param(7, 8, 5120, False, True, id="wide-mult-7x8x5120"),
]

# DeepSeek V4.1 Engram scenarios (hc_mult=4, hidden_size=5120): single and
# batched decode, the vLLM profile batch, DSpark verification (256
# sequences x 5 speculative tokens) and chunked prefill, in rotated
# (A3-style QuaRot checkpoint) and native (A5 checkpoint) bases.
DSV41_CASES = [
    pytest.param(1, True, id="v41-decode-1-rotated"),
    pytest.param(64, True, id="v41-decode-64-rotated"),
    pytest.param(132, True, id="v41-profile-decode-132-rotated"),
    pytest.param(256, False, id="v41-decode-256-native"),
    pytest.param(1280, False, id="v41-dspark-verify-1280-native"),
    pytest.param(2048, True, id="v41-chunked-prefill-2048-rotated"),
]


def _inputs(tokens, hc_mult, dim, dtype, strided, device, *, rotation_block=32, seed=17):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    step = 2 if strided else 1
    hidden = torch.randn(tokens * step, hc_mult, dim, generator=generator).to(dtype=dtype, device=device)[::step]
    kv = torch.randn(tokens * step, (hc_mult + 1) * dim, generator=generator).to(dtype=dtype, device=device)[::step]
    q = torch.randn(hc_mult, dim, generator=generator).to(dtype=dtype, device=device)
    k = torch.randn(hc_mult, dim, generator=generator).to(dtype=dtype, device=device)
    mask = (torch.arange(tokens * step) % 3 != 1)[::step].to(device=device)
    # Non-identity orthogonal block makes a wrong-basis gate observable.
    rotation = torch.linalg.qr(torch.randn(rotation_block, rotation_block, generator=generator)).Q.to(device=device)
    return hidden, kv, q, k, mask, rotation


def _inverse_rotate(hidden, rotation):
    return (hidden.float().unflatten(-1, (-1, rotation.shape[0])) @ rotation.T).flatten(-2)


def _vllm_reference(hidden, kv, q, k, mask, original, eps):
    """Unfused FP32 gate formula from vLLM-ascend's test suite."""
    tokens, branches, dim = hidden.shape
    key, value = kv.split([branches * dim, dim], -1)
    key = key.view(tokens, branches, dim).float()
    rstd = torch.rsqrt(original.square().mean(-1) + eps)
    rstd *= torch.rsqrt(key.square().mean(-1) + eps)
    dot = (original * (q.float() * k.float()) * key).sum(-1) * rstd * dim**-0.5
    magnitude = dot.abs().clamp_min(1e-6).sqrt()
    gate = torch.sigmoid(torch.where(torch.signbit(dot), -magnitude, magnitude))
    gate = gate.masked_fill(~mask.unsqueeze(-1), 0)
    return (hidden.float() + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden.dtype)


@pytest.mark.api("functions.fused_engram_gate")
@pytest.mark.accuracy
@pytest.mark.parametrize("tokens,hc_mult,dim,strided,rotated", ENGATE_CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fused_engram_gate_matches_unfused(accuracy_backend, tokens, hc_mult, dim, strided, rotated, dtype):
    """Row tiles, strided tokens and both checkpoint bases match the torch baseline."""
    implementation, _, device = accuracy_backend
    hidden, kv, q, k, mask, rotation = _inputs(tokens, hc_mult, dim, dtype, strided, device)
    kwargs = dict(eps=1e-6, rotation=rotation if rotated else None)
    expected = functions.fused_engram_gate(hidden, kv, q, k, mask, implementation="torch", **kwargs)
    actual = functions.fused_engram_gate(hidden, kv, q, k, mask, implementation=implementation, **kwargs)
    assert actual.shape == hidden.shape and actual.dtype == dtype and actual.is_contiguous()
    assert_close(actual, expected, dtype, name="output")
    if tokens:
        # Masked-out tokens (V4.1 image regions) keep hidden bit-exactly.
        assert_close(actual[~mask], hidden[~mask], rtol=0, atol=0, name="masked_tokens")
    if rotated and mask.any():
        # A gate computed in the wrong (rotated) basis must be observable.
        wrong_basis = _vllm_reference(hidden.cpu(), kv.cpu(), q.cpu(), k.cpu(), mask.cpu(), hidden.float().cpu(), 1e-6)
        assert (actual[mask].float().cpu() - wrong_basis[mask.cpu()].float()).abs().max() > 0.05


@pytest.mark.api("functions.fused_engram_gate")
@pytest.mark.accuracy
@pytest.mark.parametrize("tokens,rotated", DSV41_CASES)
def test_fused_engram_gate_deepseek_v41_scenarios(accuracy_backend, tokens, rotated):
    """DeepSeek V4.1 Engram layers match the baseline and the vLLM formula."""
    implementation, _, device = accuracy_backend
    hidden, kv, q, k, mask, rotation = _inputs(tokens, 4, 5120, torch.bfloat16, False, device)
    kwargs = dict(eps=1e-6, rotation=rotation if rotated else None)
    expected = functions.fused_engram_gate(hidden, kv, q, k, mask, implementation="torch", **kwargs)
    actual = functions.fused_engram_gate(hidden, kv, q, k, mask, implementation=implementation, **kwargs)
    assert_close(actual, expected, torch.bfloat16, name="output")
    # CPU FP32 reference, independent of the device's reduction implementation.
    cpu_inputs = tuple(tensor.cpu() for tensor in (hidden, kv, q, k, mask))
    original = _inverse_rotate(cpu_inputs[0], rotation.cpu()) if rotated else cpu_inputs[0].float()
    reference = _vllm_reference(*cpu_inputs, original, 1e-6)
    assert_close(actual.cpu(), reference, torch.bfloat16, rtol=1e-2, atol=1e-2, name="vllm_formula")
    assert_close(actual[~mask], hidden[~mask], rtol=0, atol=0, name="masked_tokens")
    if rotated and mask.any():
        wrong_basis = _vllm_reference(*cpu_inputs, cpu_inputs[0].float(), 1e-6)
        assert (actual[mask].float().cpu() - wrong_basis[mask.cpu()].float()).abs().max() > 0.05


@pytest.mark.api("functions.fused_engram_gate")
@pytest.mark.accuracy
@pytest.mark.parametrize("layout", ["row-major", "column-major", "strided-slice"])
def test_fused_engram_gate_rotation_layouts_fused_path(accuracy_backend, layout):
    """Rotation storage order must not affect the >=512-token fused path.

    Row-major (checkpoint-style loads), column-major views
    (torch.linalg.qr(...).Q keeps stride (1, block)) and slices of wider
    matrices all read the logical rotation; the kernel loads through the
    tensor's own strides and applies the transpose explicitly, so every
    layout gives h_flat @ R^T. The historical raw row-major load only
    worked for the column-major case (its memory already is R^T).
    """
    implementation, _, device = accuracy_backend
    hidden, kv, q, k, mask, rotation = _inputs(2048, 4, 5120, torch.bfloat16, False, device)
    if layout == "row-major":
        rotation = rotation.contiguous()
        assert rotation.stride() == (32, 1)
    elif layout == "column-major":
        assert rotation.stride() == (1, 32)
    else:  # strided-slice: a (32, 32) view into a wider (32, 96) matrix
        wide = torch.randn(32, 96, dtype=rotation.dtype, device=device)
        wide[:, :32] = rotation
        rotation = wide[:, :32]
        assert rotation.stride() == (96, 1)
    kwargs = dict(eps=1e-6, rotation=rotation)
    expected = functions.fused_engram_gate(hidden, kv, q, k, mask, implementation="torch", **kwargs)
    actual = functions.fused_engram_gate(hidden, kv, q, k, mask, implementation=implementation, **kwargs)
    assert_close(actual, expected, torch.bfloat16, name="output")


@pytest.mark.api("functions.fused_engram_gate")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "dim,rotation_block",
    [(5120, 16), (5120, 64), (513, 27), (513, 19)],
)
def test_fused_engram_gate_generic_rotation_blocks(accuracy_backend, dim, rotation_block):
    """Any square block dividing hidden_size restores the original basis."""
    implementation, _, device = accuracy_backend
    hidden, kv, q, k, mask, rotation = _inputs(33, 4, dim, torch.bfloat16, False, device, rotation_block=rotation_block)
    expected = functions.fused_engram_gate(hidden, kv, q, k, mask, 1e-6, rotation=rotation, implementation="torch")
    actual = functions.fused_engram_gate(hidden, kv, q, k, mask, 1e-6, rotation=rotation, implementation=implementation)
    assert_close(actual, expected, torch.bfloat16, name="output")


@pytest.mark.api("functions.fused_engram_gate")
@pytest.mark.accuracy
def test_fused_engram_gate_all_tokens_masked(accuracy_backend):
    """A fully masked batch (whole V4.1 image region) returns hidden exactly."""
    implementation, _, device = accuracy_backend
    hidden, kv, q, k, mask, rotation = _inputs(33, 4, 5120, torch.bfloat16, False, device)
    mask = torch.zeros_like(mask)
    actual = functions.fused_engram_gate(hidden, kv, q, k, mask, 1e-6, rotation=rotation, implementation=implementation)
    assert_close(actual, hidden, rtol=0, atol=0, name="masked_output")


@pytest.mark.api("functions.fused_engram_gate")
@pytest.mark.accuracy
def test_fused_engram_gate_validates_arguments(accuracy_backend):
    """Reject shapes, dtypes, masks, eps and rotations outside the contract."""
    _, _, device = accuracy_backend
    hidden = torch.randn(4, 4, 96, device=device)
    kv = torch.randn(4, 5 * 96, device=device)
    q = torch.randn(4, 96, device=device)
    k = torch.randn(4, 96, device=device)
    mask = torch.ones(4, dtype=torch.bool, device=device)
    invalid_calls = [
        dict(hidden=hidden[:3], kv=kv, q_weight=q, k_weight=k, token_mask=mask, eps=1e-6),
        dict(hidden=hidden, kv=kv[:, : 4 * 96], q_weight=q, k_weight=k, token_mask=mask, eps=1e-6),
        dict(hidden=hidden, kv=kv, q_weight=q[:, :48], k_weight=k, token_mask=mask, eps=1e-6),
        dict(hidden=hidden, kv=kv, q_weight=q, k_weight=k[:3], token_mask=mask, eps=1e-6),
        dict(hidden=hidden[0], kv=kv, q_weight=q, k_weight=k, token_mask=mask, eps=1e-6),
        dict(hidden=hidden, kv=kv, q_weight=q, k_weight=k, token_mask=mask[:3], eps=1e-6),
        dict(hidden=hidden, kv=kv, q_weight=q, k_weight=k, token_mask=mask.to(torch.int32), eps=1e-6),
        dict(hidden=hidden, kv=kv, q_weight=q, k_weight=k, token_mask=mask, eps=0),
        dict(hidden=hidden, kv=kv, q_weight=q, k_weight=k, token_mask=mask, eps=-1e-6),
        dict(hidden=hidden, kv=kv, q_weight=q, k_weight=k, token_mask=mask, eps=1e-6, rotation=torch.empty(0, 0)),
        dict(
            hidden=hidden,
            kv=kv,
            q_weight=q,
            k_weight=k,
            token_mask=mask,
            eps=1e-6,
            rotation=torch.linalg.qr(torch.randn(7, 7)).Q.to(device),
        ),
        dict(
            hidden=hidden,
            kv=kv,
            q_weight=q,
            k_weight=k,
            token_mask=mask,
            eps=1e-6,
            rotation=torch.linalg.qr(torch.randn(16, 16)).Q.to(device)[:, :8],
        ),
    ]
    for call in invalid_calls:
        with pytest.raises((ValueError, TypeError)):
            functions.fused_engram_gate(implementation="torch", **call)

    grad_input = hidden.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        functions.fused_engram_gate(grad_input, kv, q, k, mask, 1e-6, implementation="torch")


@pytest.mark.api("functions.fused_engram_gate")
@pytest.mark.accuracy
def test_fused_engram_gate_rejects_strided_channels(accuracy_backend):
    """Triton kernels require unit-stride hidden/kv channels, as in vLLM."""
    implementation, _, device = accuracy_backend
    if implementation == "torch":
        pytest.skip("the torch baseline accepts strided channels")
    torch.manual_seed(0)
    hidden = torch.randn(4, 4, 192, dtype=torch.bfloat16, device=device)[..., ::2]
    kv = torch.randn(4, 960, dtype=torch.bfloat16, device=device)[:, ::2]
    q = torch.randn(4, 96, device=device)
    k = torch.randn(4, 96, device=device)
    mask = torch.ones(4, dtype=torch.bool, device=device)
    with pytest.raises(ValueError, match="unit-stride"):
        functions.fused_engram_gate(hidden, kv, q, k, mask, 1e-6, implementation=implementation)


@pytest.mark.api("functions.fused_engram_gate")
@pytest.mark.accuracy
def test_fused_engram_gate_custom_op_supports_compile(accuracy_backend):
    """The registered custom op keeps schema/fake metadata and graph capture."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu"):
        pytest.skip("NPU Triton custom-op compile contract")
    preload("fused_engram_gate", implementation="triton")
    namespace = "mojo_npu_triton_a5" if target.startswith("npu.a5") else "mojo_npu_triton_a2"
    hidden, kv, q, k, mask, rotation = _inputs(2, 4, 5120, torch.bfloat16, False, device)
    op = getattr(torch.ops, namespace).fused_engram_gate_fwd.default
    torch.library.opcheck(op, (hidden, kv, q, k, mask, 1e-6, None), test_utils=("test_schema", "test_faketensor"))
    torch.library.opcheck(op, (hidden, kv, q, k, mask, 1e-6, rotation), test_utils=("test_schema", "test_faketensor"))

    def run(hidden, kv, q, k, mask, rotation):
        return functions.fused_engram_gate(hidden, kv, q, k, mask, 1e-6, rotation=rotation, implementation="triton")

    try:
        eager = run(hidden, kv, q, k, mask, rotation).clone()
        compiled = compile_fullgraph(run)
        actual = compiled(hidden, kv, q, k, mask, rotation)
        assert_close(actual, eager, rtol=0, atol=0)
    finally:
        torch._dynamo.reset()


@pytest.mark.reference
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens,rotated", [(132, True), (7, False)])
def test_fused_engram_gate_torch_baseline_matches_vllm_formula(dtype, tokens, rotated):
    """The torch baseline reproduces vLLM-ascend's unfused gate bit-exactly."""
    hidden, kv, q, k, mask, rotation = _inputs(tokens, 4, 5120, dtype, False, "cpu")
    rotation = rotation if rotated else None
    original = _inverse_rotate(hidden, rotation) if rotated else hidden.float()
    expected = _vllm_reference(hidden, kv, q, k, mask, original, 1e-6)
    actual = functions.fused_engram_gate(hidden, kv, q, k, mask, 1e-6, rotation=rotation, implementation="torch")
    assert_close(actual, expected, rtol=0, atol=0, name="output")
