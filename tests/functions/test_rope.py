from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from tests._checks import assert_close
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference
from tests._checks import check_interleaved_streams
from tests._checks import check_nondefault_stream_lifetime
from tests._checks import check_queued_storage_resize
from tests._checks import check_stream_storage_retirement
from tests._checks import clone_with_grad
from tests._compile import compile_fullgraph

ROPE_CASES = [
    pytest.param(
        batch,
        tokens,
        q_heads,
        k_heads,
        head_first,
        dim,
        rotary_dim,
        id=f"b{batch}-t{tokens}-h{q_heads}-{k_heads}-{'BHTD' if head_first else 'BTHD'}-d{dim}-r{rotary_dim}",
    )
    for batch, tokens in [(1, 124), (6, 555), (2, 512)]
    for q_heads, k_heads, head_first in [
        (32, 8, True),
        (32, 4, False),
        (8, 2, True),
        (16, 1, False),
        (16, 8, True),
        (64, 8, False),
        (64, 4, True),
        (2, 1, False),
    ]
    for dim, rotary_dim in [(128, 128), (88, 88), (128, 48)]
] + [
    # Exercise vector repeat-count and FP32 mask-width boundaries.
    pytest.param(1, 555, 4, 2, False, 128, 16, id="repeat-boundary-r16"),
    pytest.param(1, 7, 4, 2, False, 256, 256, id="mask-boundary-r256"),
    # Real head counts and rotary width; T=1024 is a single-card CI truncation.
    pytest.param(1, 1024, 48, 8, False, 128, 48, id="h48-kv8-t1024-r48"),
    pytest.param(1, 1024, 56, 8, False, 128, 48, id="h56-kv8-t1024-r48"),
    pytest.param(1, 2048, 8, 2, False, 128, 128, id="long-seq-t2048"),
]


def make_rope_case(device, dtype, batch, tokens, q_heads, k_heads, head_first, dim, rotary_dim):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2, device=device).float() / rotary_dim))
    angles = torch.outer(torch.arange(tokens, device=device).float(), inv_freq)
    angles = torch.cat((angles, angles), dim=-1)
    inputs = tuple(
        (
            (
                torch.randn(
                    (batch, heads, tokens, dim) if head_first else (batch, tokens, heads, dim),
                    device=device,
                    dtype=torch.float32,
                )
                * 1.5
                + 0.8
            ).to(dtype)
            if (batch, tokens) == (1, 124)
            else torch.randn(
                (batch, heads, tokens, dim) if head_first else (batch, tokens, heads, dim),
                device=device,
                dtype=dtype,
            )
        ).requires_grad_(True)
        for heads in (q_heads, k_heads)
    )
    return inputs, angles.cos(), angles.sin()


def rope_reference(q, k, cos, sin, unsqueeze_dim):
    def rotate(x):
        prefix = x.shape[-1] - cos.shape[-1]
        values = x[..., prefix:].float()
        first, second = values.chunk(2, dim=-1)
        output = values * cos.float().unsqueeze(unsqueeze_dim)
        output = output + torch.cat((-second, first), dim=-1) * sin.float().unsqueeze(unsqueeze_dim)
        return torch.cat((x[..., :prefix], output.to(x.dtype)), dim=-1)

    return rotate(q), rotate(k)


@pytest.mark.api("functions.rope")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_rope_large_shape_on_device(accuracy_backend, dtype):
    """Guard long-sequence RoPE tiling/indexing boundaries on NPU without CPU overhead."""
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU large-shape device-reference check")
    inputs, cos, sin = make_rope_case(device, dtype, 1, 16384, 32, 8, False, 128, 128)
    cos, sin = cos.to(dtype), sin.to(dtype)
    ref_inputs = clone_with_grad(inputs)
    actual = F.rope(*inputs, cos, sin, unsqueeze_dim=1, implementation=implementation)
    expected = F.rope(*ref_inputs, cos, sin, unsqueeze_dim=1, implementation="torch")
    assert_close(actual, expected, dtype)
    upstream = tuple(torch.randn_like(t) for t in actual)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    expected_grads = torch.autograd.grad(expected, ref_inputs, upstream)
    assert_close(actual_grads, expected_grads, dtype, name="grad")


@pytest.mark.api("functions.rope")
@pytest.mark.bitwise
def test_rope_bitwise(accuracy_backend):
    implementation, _, device = accuracy_backend
    q, k = (torch.randn(1, h, 7, 16, device=device, dtype=torch.bfloat16, requires_grad=True) for h in (4, 2))
    angles = torch.randn(1, 7, 16, device=device)
    assert_repeatable(
        partial(F.rope, unsqueeze_dim=1, implementation=implementation),
        (q, k, angles.cos().bfloat16(), angles.sin().bfloat16()),
    )


@pytest.mark.api("functions.rope")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "case,dtype,cache,q_transposed,k_transposed,table_dtype",
    [
        pytest.param(case.values, dtype, "sinusoidal", False, False, dtype, id=f"{case.id}-{dtype}")
        for case in ROPE_CASES
        for dtype in (torch.float16, torch.bfloat16)
    ]
    + [
        ((1, 7, 4, 2, True, 16, 16), torch.bfloat16, "batched", q, k, torch.bfloat16)
        for q, k in ((False, True), (True, False), (True, True))
    ]
    + [
        ((2, 9, 4, 2, head_first, 88, rotary_dim), torch.bfloat16, "repeated", False, False, table_dtype)
        for head_first in (False, True)
        for rotary_dim in (48, 88)
        for table_dtype in (torch.bfloat16, torch.float32)
    ]
    + [
        ((1, 124, 2, 1, False, 88, 88), dtype, "independent", False, False, dtype)
        for dtype in (torch.float16, torch.bfloat16, torch.float32)
    ],
)
def test_rope_accuracy(accuracy_backend, case, dtype, cache, q_transposed, k_transposed, table_dtype):
    implementation, _, device = accuracy_backend
    batch, tokens, q_heads, k_heads, head_first, dim, rotary_dim = case
    inputs, cos, sin = make_rope_case(device, dtype, *case)
    if cache != "sinusoidal":
        shape = (
            (1, tokens, rotary_dim)
            if cache == "batched"
            else (tokens, rotary_dim // 2 if cache == "repeated" else rotary_dim)
        )
        angles = torch.randn(shape, device=device)
        if cache == "repeated":
            angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos().to(table_dtype), angles.sin().to(table_dtype)
    if q_transposed or k_transposed:
        inputs = tuple(
            torch.randn(batch, tokens, heads, dim, device=device, dtype=dtype).transpose(1, 2).requires_grad_()
            if transposed
            else original
            for heads, transposed, original in zip((q_heads, k_heads), (q_transposed, k_transposed), inputs)
        )
    options = dict(unsqueeze_dim=1 if cache == "batched" or not head_first else 0)
    check_dual_reference(
        lambda q, k, *, implementation: F.rope(q, k, cos, sin, implementation=implementation, **options),
        inputs,
        implementation=implementation,
    )


@pytest.mark.api("functions.rope")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rope_fused_qkv_wide_stride(accuracy_backend, dtype):
    """Fused-QKV slices carry a wider sequence stride than compact [B,S,H,D].

    Production callers pass q/k that are slices of a packed fused-QKV
    projection directly to Mojo RoPE. The kernel reads such wide-stride views
    with their input strides while writing into compact output buffers using
    dedicated output strides; the wide-stride path must match the compact-input
    path bit-for-bit.
    """
    implementation, target, device = accuracy_backend

    batch, tokens, q_heads, kv_heads, dim = 2, 128, 36, 2, 128
    generator = torch.Generator(device="cpu").manual_seed(20261130)
    # Packed fused QKV storage: q/k are views whose sequence stride is
    # (q_heads + 2 * kv_heads) * dim, wider than n_heads * dim.
    packed = torch.randn(
        batch, tokens, q_heads + 2 * kv_heads, dim, generator=generator, dtype=dtype
    ).to(device)
    q_wide = packed[:, :, :q_heads]
    k_wide = packed[:, :, q_heads:q_heads + kv_heads]
    assert not q_wide.is_contiguous() and q_wide.stride(2) == dim
    assert not k_wide.is_contiguous() and k_wide.stride(2) == dim

    angles = torch.randn(batch, tokens, dim, generator=generator, dtype=torch.float32).to(device)
    cos = angles.cos().to(dtype)
    sin = angles.sin().to(dtype)
    unsqueeze_dim = 2  # cos [B, S, D] broadcasts to sequence-first [B, S, H, D]

    upstream_q = torch.randn(q_wide.shape, generator=generator, dtype=dtype).to(device)
    upstream_k = torch.randn(k_wide.shape, generator=generator, dtype=dtype).to(device)

    # Wide-stride inputs passed directly (the regression scenario).
    q_w = q_wide.detach()
    k_w = k_wide.detach()
    q_w.requires_grad_(True)
    k_w.requires_grad_(True)
    q_out_w, k_out_w = F.rope(
        q_w, k_w, cos, sin, unsqueeze_dim=unsqueeze_dim, implementation=implementation
    )
    gq_w, gk_w = torch.autograd.grad((q_out_w, k_out_w), (q_w, k_w), (upstream_q, upstream_k))

    # Compact control with identical values.
    q_c = q_wide.contiguous().detach().requires_grad_(True)
    k_c = k_wide.contiguous().detach().requires_grad_(True)
    q_out_c, k_out_c = F.rope(
        q_c, k_c, cos, sin, unsqueeze_dim=unsqueeze_dim, implementation=implementation
    )
    gq_c, gk_c = torch.autograd.grad((q_out_c, k_out_c), (q_c, k_c), (upstream_q, upstream_k))

    assert torch.equal(q_out_w, q_out_c), "wide-stride q output differs from compact path"
    assert torch.equal(k_out_w, k_out_c), "wide-stride k output differs from compact path"
    assert torch.equal(gq_w, gq_c), "wide-stride q gradient differs from compact path"
    assert torch.equal(gk_w, gk_c), "wide-stride k gradient differs from compact path"
    assert q_out_w.is_contiguous() and k_out_w.is_contiguous()

    expected_q, expected_k = rope_reference(q_c.detach(), k_c.detach(), cos, sin, unsqueeze_dim)
    assert_close(q_out_w, expected_q, dtype, name="wide-stride q vs torch reference")
    assert_close(k_out_w, expected_k, dtype, name="wide-stride k vs torch reference")


@pytest.mark.api("functions.rope")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rope_noncanonical_head_stride_fallback(accuracy_backend, dtype):
    """A [B,N,S,D].transpose(1,2) view passed as sequence-first [B,S,N,D].

    The view has head stride ``S * D`` instead of the kernel-hardcoded
    ``head_dim`` (and a non-contiguous head axis); normalization must detect
    the broken stride contract and fall back to a compact contiguous layout.
    """
    implementation, _, device = accuracy_backend

    batch, seq, heads, dim = 2, 64, 8, 64
    generator = torch.Generator(device="cpu").manual_seed(20261201)
    # Compact head-first [B, N, S, D], transposed to a [B, S, N, D] view whose
    # head axis (dim 2) stride is seq * dim rather than dim.
    q_headfirst = torch.randn(batch, heads, seq, dim, generator=generator, dtype=dtype).to(device)
    k_headfirst = torch.randn(batch, heads, seq, dim, generator=generator, dtype=dtype).to(device)
    q_bad = q_headfirst.transpose(1, 2)
    k_bad = k_headfirst.transpose(1, 2)
    assert q_bad.shape == (batch, seq, heads, dim)
    assert q_bad.stride(-2) == seq * dim and q_bad.stride(-1) == 1
    assert not q_bad.is_contiguous()

    angles = torch.randn(batch, seq, dim, generator=generator, dtype=torch.float32).to(device)
    cos = angles.cos().to(dtype)
    sin = angles.sin().to(dtype)
    unsqueeze_dim = 2  # cos [B, S, D] -> sequence-first [B, S, H, D]

    upstream_q = torch.randn(q_bad.shape, generator=generator, dtype=dtype).to(device)
    upstream_k = torch.randn(k_bad.shape, generator=generator, dtype=dtype).to(device)

    q_b = q_bad.detach().requires_grad_(True)
    k_b = k_bad.detach().requires_grad_(True)
    q_out_b, k_out_b = F.rope(
        q_b, k_b, cos, sin, unsqueeze_dim=unsqueeze_dim, implementation=implementation
    )
    gq_b, gk_b = torch.autograd.grad((q_out_b, k_out_b), (q_b, k_b), (upstream_q, upstream_k))

    q_good = q_bad.contiguous().detach().requires_grad_(True)
    k_good = k_bad.contiguous().detach().requires_grad_(True)
    q_out_g, k_out_g = F.rope(
        q_good, k_good, cos, sin, unsqueeze_dim=unsqueeze_dim, implementation=implementation
    )
    gq_g, gk_g = torch.autograd.grad((q_out_g, k_out_g), (q_good, k_good), (upstream_q, upstream_k))

    assert torch.equal(q_out_b, q_out_g), "head-stride fallback q differs from compact path"
    assert torch.equal(k_out_b, k_out_g), "head-stride fallback k differs from compact path"
    assert torch.equal(gq_b, gq_g), "head-stride fallback q grad differs from compact path"
    assert torch.equal(gk_b, gk_g), "head-stride fallback k grad differs from compact path"
    assert q_out_b.is_contiguous() and k_out_b.is_contiguous()

    expected_q, expected_k = rope_reference(q_bad, k_bad, cos, sin, unsqueeze_dim)
    assert_close(q_out_b, expected_q, dtype, name="head-stride fallback q vs torch reference")
    assert_close(k_out_b, expected_k, dtype, name="head-stride fallback k vs torch reference")


@pytest.mark.api("functions.rope")
@pytest.mark.parametrize("batch,tokens,q_heads,k_heads,head_first,dim,rotary_dim", ROPE_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.bitwise
def test_rope_shapes_bitwise(accuracy_backend, batch, tokens, q_heads, k_heads, head_first, dim, rotary_dim, dtype):
    implementation, _, device = accuracy_backend
    inputs, cos, sin = make_rope_case(device, dtype, batch, tokens, q_heads, k_heads, head_first, dim, rotary_dim)
    assert_repeatable(
        partial(F.rope, cos=cos, sin=sin, unsqueeze_dim=0 if head_first else 1, implementation=implementation),
        inputs,
    )


@pytest.mark.api("functions.rope")
def test_rope_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith(("npu.a2", "npu.a5")):
        pytest.skip("NPU Triton fake metadata")
    preload("rope", implementation="triton", target=target)
    ops = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    q = torch.randn(1, 4, 7, 16, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 7, 2, 16, device=device, dtype=q.dtype).transpose(1, 2)
    angles = torch.randn(1, 7, 16, device=device)
    inputs = (q, k, angles.cos().bfloat16(), angles.sin().bfloat16(), 1)
    for leaf in (ops.rope_fwd.default, ops.rope_bwd.default):
        torch.library.opcheck(leaf, inputs, test_utils=("test_faketensor",))


@pytest.mark.api("functions.rope")
@pytest.mark.parametrize("op", ["rope"])
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_compiled_layout(accuracy_backend, op, backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton", "native") or not target.startswith("npu."):
        pytest.skip("NPU contiguous-output contract")
    implementation = implementation or "triton"
    scaled = op == "swiglu_scaled"
    op = "swiglu" if scaled else op
    preload(op, implementation=implementation)
    x = torch.randn(17, 7, device=device, dtype=torch.bfloat16).T.requires_grad_()
    inputs = (x,)
    kwargs = {}
    if op == "rope":
        q = torch.randn(1, 4, 7, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 7, 2, 16, device=device, dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
        angles = torch.randn(1, 7, 16, device=device)
        inputs = (q, k)
        kwargs = {"cos": angles.cos().bfloat16(), "sin": angles.sin().bfloat16(), "unsqueeze_dim": 1}

    def run(*args):
        output = getattr(F, op)(*args, **kwargs, implementation=implementation)
        outputs = output if isinstance(output, tuple) else (output,)
        return outputs, tuple((y.stride(), y.is_contiguous()) for y in outputs)

    try:
        eager, metadata = run(*inputs)
        actual, captured_metadata = compile_fullgraph(run, backend=backend)(*inputs)
        assert captured_metadata == metadata
        assert all(y.is_contiguous() for y in actual)
        assert captured_metadata == tuple((y.stride(), y.is_contiguous()) for y in actual)
        reference = getattr(F, op)(*inputs, **kwargs, implementation="torch")
        reference = reference if isinstance(reference, tuple) else (reference,)
        for y, expected in zip(actual, reference):
            torch.testing.assert_close(y, expected, rtol=2e-2, atol=2e-2)
        upstream = tuple(torch.randn_like(y) for y in eager)
        grads = torch.autograd.grad(actual, inputs, upstream)
        expected_grads = torch.autograd.grad(reference, inputs, upstream)
        for grad, expected in zip(grads, expected_grads):
            torch.testing.assert_close(grad, expected, rtol=2e-2, atol=2e-2)
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.rope")
def test_rope_native_queue_and_guard(accuracy_backend, operator_test):
    implementation, target, device = accuracy_backend
    if operator_test["rope"] != "native" or not target.startswith("npu.a2"):
        pytest.skip("A2 native rope queue/guard regression")
    angles = torch.randn(1, 32, 64, device=device)
    cos = angles.cos().bfloat16()
    sin = angles.sin().bfloat16()
    fn = partial(F.rope, cos=cos, sin=sin, unsqueeze_dim=1, implementation="native")
    contiguous_inputs = (
        torch.randn(2, 4, 32, 64, device=device, dtype=torch.bfloat16, requires_grad=True),
        torch.randn(2, 2, 32, 64, device=device, dtype=torch.bfloat16, requires_grad=True),
    )
    alt_inputs = (
        torch.randn(2, 4, 32, 64, device=device, dtype=torch.bfloat16, requires_grad=True),
        torch.randn(2, 2, 32, 64, device=device, dtype=torch.bfloat16, requires_grad=True),
    )
    noncontiguous_inputs = (
        torch.randn(2, 32, 4, 64, device=device, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(),
        torch.randn(2, 32, 2, 64, device=device, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(),
    )
    check_nondefault_stream_lifetime(fn, noncontiguous_inputs, backward=True)
    check_interleaved_streams(fn, contiguous_inputs, alt_inputs, backward=True)
    check_queued_storage_resize(fn, contiguous_inputs, backward=True)
    check_stream_storage_retirement(fn, contiguous_inputs, backward=True)


@pytest.mark.api("functions.rope")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize(
    "x_shape,cos_shape,unsqueeze_dim",
    [
        ((2, 65, 4, 256), (2, 65, 96), 2),
        ((2, 4, 65, 128), (1, 65, 48), 1),
        ((129, 4, 256), (129, 96), 1),
        ((129, 4, 256), (1, 129, 96), 1),
        ((4, 129, 128), (1, 129, 48), 0),
        ((64, 2, 256), (64, 256), 1),
    ],
)
def test_rope_single_tensor_and_inverse(
    accuracy_backend, operator_test, dtype, table_dtype, inverse, x_shape, cos_shape, unsqueeze_dim
):
    """Verify single-tensor RoPE (k=None), inverse=True/False, non-pow2 R=48/96, and 3D [1,T,R] tables."""
    implementation, target, device = accuracy_backend
    selected = operator_test["rope"]
    if selected != "torch" and not (selected == "triton" and target.startswith("npu.a5")):
        pytest.skip("Single-tensor RoPE and inverse=True target A5 Triton and Torch")
    torch.manual_seed(202614)
    q = torch.randn(x_shape, device=device, dtype=dtype, requires_grad=True)
    # Independent halves exercise exact Jacobian transpose M^T even when s1 != s2
    cos = torch.randn(cos_shape, device=device, dtype=table_dtype)
    sin = torch.randn(cos_shape, device=device, dtype=table_dtype)

    out = F.rope(q, None, cos, sin, unsqueeze_dim=unsqueeze_dim, inverse=inverse, implementation=implementation)
    assert isinstance(out, torch.Tensor)
    assert out.shape == x_shape and out.dtype == dtype

    check_dual_reference(
        lambda x, c, s, *, implementation: F.rope(
            x, None, c, s, unsqueeze_dim=unsqueeze_dim, inverse=inverse, implementation=implementation
        ),
        (q, cos, sin),
        implementation=implementation,
    )


@pytest.mark.api("functions.rope")
@pytest.mark.accuracy
def test_rope_inverse_roundtrip_fp32(accuracy_backend, operator_test):
    """For true unit-circle (cos, sin) with repeated halves, inverse=True is the exact inverse of inverse=False."""
    implementation, target, device = accuracy_backend
    selected = operator_test["rope"]
    if selected != "torch" and not (selected == "triton" and target.startswith("npu.a5")):
        pytest.skip("Single-tensor RoPE and inverse=True target A5 Triton and Torch")
    torch.manual_seed(202615)
    x = torch.randn(64, 4, 256, device=device, dtype=torch.float32)
    angles = torch.randn(1, 64, 48, device=device, dtype=torch.float32)
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos(), angles.sin()
    y = F.rope(x, None, cos, sin, unsqueeze_dim=1, inverse=False, implementation=implementation)
    x_rec = F.rope(y, None, cos, sin, unsqueeze_dim=1, inverse=True, implementation=implementation)
    assert_close(x_rec, x, torch.float32, rtol=1e-5, atol=1e-5)


@pytest.mark.api("functions.rope")
def test_rope_single_fake_and_compile(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu.a5"):
        pytest.skip("A5 Triton single-tensor RoPE opcheck + compile")
    preload("rope", implementation="triton", target=target)
    ops = torch.ops.mojo_npu_triton_a5
    q = torch.randn(33, 4, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.randn(1, 33, 96, device=device, dtype=torch.float32)
    sin = torch.randn(1, 33, 96, device=device, dtype=torch.float32)
    for leaf in (ops.rope_single_fwd.default, ops.rope_single_bwd.default):
        torch.library.opcheck(leaf, (q.detach(), cos.squeeze(0), sin.squeeze(0), 1, True), test_utils=("test_faketensor",))

    def run(x):
        return F.rope(x, None, cos, sin, unsqueeze_dim=1, inverse=True, implementation="triton")

    try:
        y_eager = run(q)
        y_comp = compile_fullgraph(run, backend="aot_eager")(q)
        assert torch.equal(y_comp, y_eager)
        dy = torch.randn_like(y_eager)
        (dq_eager,) = torch.autograd.grad(y_eager, (q,), dy)
        (dq_comp,) = torch.autograd.grad(y_comp, (q,), dy)
        assert torch.equal(dq_comp, dq_eager)
    finally:
        torch._dynamo.reset()

