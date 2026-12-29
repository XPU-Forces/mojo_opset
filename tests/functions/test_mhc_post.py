# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Case matrix adapted for Ascend NPU by the mojo_opset contributors.
import pytest
import torch

from mojo_opset import functions
from mojo_opset import preload
from tests._checks import assert_close
from tests._checks import assert_dual_close
from tests._checks import check_dual_reference
from tests._compile import compile_fullgraph

# Case matrix anchored to the vLLM mHC kernel suite
# (tests/kernels/mhc/test_mhc_kernels.py): token tails, full tiles, a single
# stream, a wide hc_mult, a non-power-of-two hidden size and a very wide
# token axis with a tiny hidden size. The (4, 4096) rows are the GLM-5.3-Flash
# model spec (mhc=true, hc_mult=4, hidden_size=4096): decode tails through
# prefill tiles.
MHC_POST_CASES = [
    (0, 4, 4096),
    (1, 4, 4096),
    (33, 4, 5137),
    (128, 4, 4096),
    (1024, 4, 4096),
    (2, 1, 513),
    (7, 8, 5137),
    (8, 4, 7168),
    (65537, 4, 65),
    # Regression: hidden sizes above the A5 tile cap with no divisor close to
    # the cap (8191 is prime; 10042 = 2 x 5021) must keep the capped tile and
    # mask the tail instead of overflowing Unified Buffer at compile time.
    (1, 4, 8191),
    (2, 10, 10042),
]


def _mhc_post_inputs(num_tokens, hc_mult, hidden_size, device, *, strided=False):
    """BF16 x/residual and FP32 gates for one mhc_post case.

    Strided variants use dense-permuted layouts, which keep their strides
    through the input clones in check_dual_reference so the device kernels
    really see non-contiguous streams; sliced views such as x[:, ::2] would be
    densified instead.
    """
    if strided:
        x = torch.randn(hidden_size, num_tokens, dtype=torch.bfloat16, device=device).t()
        residual = torch.randn(hc_mult, num_tokens, hidden_size, dtype=torch.bfloat16, device=device).transpose(0, 1)
        post = torch.rand(1, num_tokens, hc_mult, device=device).permute(1, 2, 0)
        comb = torch.rand(hc_mult, hc_mult, num_tokens, device=device).permute(2, 0, 1)
    else:
        x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
        residual = torch.randn(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=device)
        post = torch.rand(num_tokens, hc_mult, 1, device=device)
        comb = torch.rand(num_tokens, hc_mult, hc_mult, device=device)
    return x, residual, post, comb


@pytest.mark.api("functions.mhc_post")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens,hc_mult,hidden_size", MHC_POST_CASES)
@pytest.mark.parametrize("strided", [False, True])
def test_mhc_post_preserves_weighted_residual_mix(accuracy_backend, num_tokens, hc_mult, hidden_size, strided):
    """Tile tails and non-contiguous streams stay inside the Tier 1 dual-reference budget.

    ``y`` (accelerator) is bounded against the CPU same-precision reference
    ``b`` and the CPU FP32 golden ``g`` via the peak/RMSE/bias ratios instead
    of a fixed tolerance.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    x, residual, post, comb = _mhc_post_inputs(num_tokens, hc_mult, hidden_size, device, strided=strided)
    if num_tokens:
        # Pinned rows: identity comb with a zero post term reproduces the
        # residual streams exactly; a zero comb with a unit post term
        # reproduces the sublayer output exactly.
        comb[0] = torch.eye(hc_mult, device=device)
        post[0].zero_()
    if num_tokens > 1:
        comb[1].zero_()
        post[1].fill_(1)
    inputs = (x, residual, post, comb)
    check_dual_reference(functions.mhc_post, inputs, implementation=implementation, backward=False)
    # The update is deterministic, so re-running the checked inputs reproduces
    # the verified output for the pinned exact algebraic rows below.
    actual = functions.mhc_post(*inputs, implementation=implementation)
    assert actual.is_contiguous()
    if num_tokens:
        assert_close(actual[0], residual[0], rtol=0, atol=0)
    if num_tokens > 1:
        assert_close(actual[1], x[1].unsqueeze(0).expand(hc_mult, -1), rtol=0, atol=0)


# Standard section 4 input distributions for residual fusion: non-zero means
# with distinct scales across every operand, sublayer output and residual
# streams orders of magnitude apart, and gate weights spanning tiny and large
# rows with mixed signs.
MHC_POST_DISTRIBUTION_CASES = [
    (33, 4, 5137),
    (128, 4, 4096),
]


@pytest.mark.api("functions.mhc_post")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens,hc_mult,hidden_size", MHC_POST_DISTRIBUTION_CASES)
@pytest.mark.parametrize("distribution", ["shifted-scales", "x-residual-magnitudes", "mixed-gates"])
def test_mhc_post_input_distributions(accuracy_backend, num_tokens, hc_mult, hidden_size, distribution):
    """Non-zero-mean, rescaled and magnitude-spread fusion inputs under Tier 1.

    The distributions are built in FP32 and quantized to BF16 once, so the
    payloads really carry the intended statistics; the golden re-upcasts the
    same quantized values, per the standard's upgrade-before-reference rule.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(7)
    x = torch.randn(num_tokens, hidden_size, device=device)
    residual = torch.randn(num_tokens, hc_mult, hidden_size, device=device)
    post = torch.rand(num_tokens, hc_mult, device=device)
    comb = torch.rand(num_tokens, hc_mult, hc_mult, device=device)
    if distribution == "shifted-scales":
        # Non-zero means with distinct scales on every operand.
        x = x * 0.5 + 3.0
        residual = residual * 0.25 + 1.5
        post = post * 1.5 + 0.25
        comb = comb * 2.0 - 0.5
    elif distribution == "x-residual-magnitudes":
        # Sublayer output four orders of magnitude below the residual streams:
        # the post term sits near the BF16 resolution of the comb mix.
        x = x * 1e-2
        residual = residual * 1e2
        post = post * 1.5 + 0.25
        comb = comb * 1.5 + 0.25
    else:
        # Alternating token rows collapse with tiny or large post gates,
        # while comb carries mixed signs.
        x = x * 0.5 - 1.5
        residual = residual * 0.5 + 2.0
        small_rows = (torch.arange(num_tokens, device=device) % 2 == 0).unsqueeze(-1)
        post = torch.where(small_rows, post * 1e-2, post * 1e2)
        comb = comb * 2.0 - 1.0
    inputs = (x.to(torch.bfloat16), residual.to(torch.bfloat16), post.unsqueeze(-1), comb)
    check_dual_reference(functions.mhc_post, inputs, implementation=implementation, backward=False)


@pytest.mark.api("functions.mhc_post")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens", [1, 7, 32])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_mhc_post_before_gather_is_bitwise_equal(accuracy_backend, num_tokens, tp_size):
    """Simulate sequence parallelism on one device, with padding and ranks
    holding no valid tokens: updating streams before or after the gather must
    be bitwise identical because every token is updated locally."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    hc_mult, hidden_size = 4, 4096  # GLM-5.3-Flash spec.
    padded_tokens = num_tokens + (-num_tokens) % tp_size
    x = torch.randn(padded_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    residual = torch.randn(padded_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=device)
    post = torch.rand(padded_tokens, hc_mult, 1, device=device)
    comb = torch.rand(padded_tokens, hc_mult, hc_mult, device=device)

    def gather(tensors):
        return torch.cat([t[:num_tokens] if i == 0 else t for i, t in enumerate(tensors)])[:num_tokens]

    x_shards = x.chunk(tp_size)
    residual_shards = residual.chunk(tp_size)
    post_shards = post.chunk(tp_size)
    comb_shards = comb.chunk(tp_size)
    before = functions.mhc_post(
        gather(x_shards),
        gather(residual_shards),
        gather(post_shards),
        gather(comb_shards),
        implementation=implementation,
    )
    after = torch.cat(
        [
            functions.mhc_post(x, res, post, comb, implementation=implementation)
            for x, res, post, comb in zip(x_shards, residual_shards, post_shards, comb_shards)
        ]
    )[:num_tokens]
    assert after.shape == (num_tokens, hc_mult, hidden_size)
    assert_close(after, before, rtol=0, atol=0)


@pytest.mark.api("functions.mhc_post")
@pytest.mark.accuracy
def test_mhc_post_accepts_2d_post_layer_mix(accuracy_backend):
    """The vLLM model passes [T, hc_mult, 1]; a [T, hc_mult] gate also works.

    The device 2D-gate call is checked against CPU references built from the
    canonical 3D-gate form, so a wrong unsqueeze changes ``y`` but not ``b``/``g``.
    """
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    x = torch.randn(7, 4096, dtype=torch.bfloat16, device=device)
    residual = torch.randn(7, 4, 4096, dtype=torch.bfloat16, device=device)
    post = torch.rand(7, 4, device=device)
    comb = torch.rand(7, 4, 4, device=device)
    actual = functions.mhc_post(x, residual, post, comb, implementation=implementation)
    post = post.cpu().unsqueeze(-1)
    baseline = functions.mhc_post(
        x.cpu(), residual.cpu(), post, comb.cpu(), implementation="torch"
    )
    golden = functions.mhc_post(
        x.cpu().float(), residual.cpu().float(), post, comb.cpu(), implementation="torch"
    )
    assert_dual_close(actual, baseline, golden, torch.bfloat16, allow_fp32_golden=True)


@pytest.mark.api("functions.mhc_post")
@pytest.mark.accuracy
def test_mhc_post_custom_op_supports_compile(accuracy_backend):
    """The registered custom op keeps schema/fake metadata and graph capture."""
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu"):
        pytest.skip("NPU Triton custom-op compile contract")
    preload("mhc_post", implementation="triton")
    namespace = "mojo_npu_triton_a5" if target.startswith("npu.a5") else "mojo_npu_triton_a2"
    x = torch.randn(2, 4096, dtype=torch.bfloat16, device=device)
    residual = torch.randn(2, 4, 4096, dtype=torch.bfloat16, device=device)
    post = torch.rand(2, 4, 1, device=device)
    comb = torch.rand(2, 4, 4, device=device)
    torch.library.opcheck(
        getattr(torch.ops, namespace).mhc_post_fwd.default,
        (x, residual, post, comb),
        test_utils=("test_schema", "test_faketensor"),
    )

    def run(x, residual, post, comb):
        return functions.mhc_post(x, residual, post, comb, implementation="triton")

    try:
        eager = run(x, residual, post, comb).clone()
        compiled = compile_fullgraph(run)
        actual = compiled(x, residual, post, comb)
        assert_close(actual, eager, rtol=0, atol=0)
    finally:
        torch._dynamo.reset()
