"""Accuracy and contract checks for quantize_mxfp4_indexer.

The accelerator result is compared bit-exactly against the eager reference: the operator's
contract is defined on the encoded bytes (E8M0 exponent bytes and packed E2M1 nibbles), so a
tolerance-based comparison would hide tie-break and sign-bit regressions.
"""

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from tests._checks import check_dual_reference
from tests._compile import compile_fullgraph

HEADS = 32
WIDTH = 128

# Production call sites hold [tokens, 32, 128]; rows that are not multiples of the tiling
# factor and 1D/4D inputs cover the leading-dimension handling.
SHAPES = [
    (128,),
    (1, 128),
    (3, 128),
    (7, 128),
    (32, 32, 128),
    (1, 32, 128),
    (2, 3, 128),
    (1, 5, 2, 128),
]


def _expected(x):
    return F.quantize_mxfp4_indexer(x, implementation="torch")


def _assert_bitexact(actual, expected, msg):
    for index, (got, want) in enumerate(zip(actual, expected)):
        assert got.dtype == want.dtype, f"{msg}: output[{index}] dtype {got.dtype} != {want.dtype}"
        assert got.shape == want.shape, f"{msg}: output[{index}] shape {tuple(got.shape)} != {tuple(want.shape)}"
        assert torch.equal(got.cpu(), want.cpu()), f"{msg}: output[{index}] is not bit-exact"


@pytest.mark.api("functions.quantize_mxfp4_indexer")
@pytest.mark.accuracy
@pytest.mark.parametrize("shape", SHAPES)
def test_shapes_bitexact(accuracy_backend, shape):
    implementation, _, device = accuracy_backend
    x = torch.randn(*shape, dtype=torch.bfloat16, device=device)
    actual = F.quantize_mxfp4_indexer(x, implementation=implementation)
    assert actual[0].shape == (*shape[:-1], 64) and actual[0].dtype == torch.uint8
    assert actual[1].shape == (*shape[:-1], 4) and actual[1].dtype == torch.uint8
    _assert_bitexact(actual, _expected(x), f"shape={shape}")


@pytest.mark.api("functions.quantize_mxfp4_indexer")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids=["bf16", "fp16", "fp32"])
def test_input_dtypes_bitexact(accuracy_backend, dtype):
    implementation, _, device = accuracy_backend
    x = torch.randn(9, HEADS, WIDTH, dtype=dtype, device=device)
    _assert_bitexact(
        F.quantize_mxfp4_indexer(x, implementation=implementation), _expected(x), f"dtype={dtype}"
    )


@pytest.mark.api("functions.quantize_mxfp4_indexer")
@pytest.mark.accuracy
def test_noncontiguous_input(accuracy_backend):
    implementation, _, device = accuracy_backend
    wide = torch.randn(6, 2 * WIDTH, dtype=torch.bfloat16, device=device)
    view = wide[:, WIDTH:]
    assert not view.is_contiguous()
    _assert_bitexact(F.quantize_mxfp4_indexer(view, implementation=implementation), _expected(view), "pitched")

    transposed = torch.randn(WIDTH, 64, dtype=torch.bfloat16, device=device).t()
    assert transposed.shape == (64, WIDTH) and not transposed.is_contiguous()
    _assert_bitexact(
        F.quantize_mxfp4_indexer(transposed, implementation=implementation), _expected(transposed), "transposed"
    )


@pytest.mark.api("functions.quantize_mxfp4_indexer")
@pytest.mark.accuracy
@pytest.mark.parametrize("shape", [(0, WIDTH), (0, HEADS, WIDTH)])
def test_zero_rows(accuracy_backend, shape):
    implementation, _, device = accuracy_backend
    x = torch.empty(*shape, dtype=torch.bfloat16, device=device)
    actual = F.quantize_mxfp4_indexer(x, implementation=implementation)
    assert actual[0].shape == (*shape[:-1], 64) and actual[1].shape == (*shape[:-1], 4)
    _assert_bitexact(actual, _expected(x), f"empty shape={shape}")


@pytest.mark.api("functions.quantize_mxfp4_indexer")
@pytest.mark.accuracy
def test_special_values_bitexact(accuracy_backend):
    implementation, _, device = accuracy_backend
    x = torch.zeros(4, WIDTH, dtype=torch.float32, device=device)

    # Row 0: all-zero with a negative-zero half; (-0.0 < 0) is False, so no sign bit.
    x[0] = 0.0
    x[0, ::2] = -0.0

    # Row 1: thresholds hit exactly. amax=96 makes the group scale exactly 2^4, so each
    # value lands on a threshold and must take the lower code; negatives keep the sign bit.
    thresholds = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]
    x[1, :8] = torch.tensor([t * 16 for t in thresholds])
    x[1, 8:16] = torch.tensor([-t * 16 for t in thresholds])
    x[1, 16:31] = torch.linspace(0.5, 90, 15)
    x[1, 31] = 96.0

    # Row 2: +-Inf and saturation. amax=inf clamps the E8M0 byte to 254.
    x[2, 0] = float("inf")
    x[2, 1] = float("-inf")
    x[2, 2] = torch.finfo(torch.float32).max
    x[2, 3] = -torch.finfo(torch.float32).max
    x[2, 4] = 1e38
    x[2, 5] = -1e38
    x[2, 6] = 6.0 * 2.0**-126
    x[2, 7] = 2.0**-126

    # Row 3: fp32 denormals; amax below the floor takes the 2^-126 minimum scale.
    x[3, :8] = torch.tensor(
        [2.0**-133, 2.0**-130, 2.0**-127, -2.0**-133, 2.0**-135, -2.0**-135, 2.0**-126, -2.0**-126]
    )

    data, scale = F.quantize_mxfp4_indexer(x, implementation=implementation)
    want_data, want_scale = _expected(x)
    _assert_bitexact((data, scale), (want_data, want_scale), "special values")

    # Lock the contract explicitly instead of only matching the reference.
    assert scale[0].tolist() == [1, 1, 1, 1]
    assert data[1, 0] & 0x0F == 0
    assert data[1, 0] >> 4 == 1
    assert data[1, 1] & 0x0F == 2
    assert data[1, 4] & 0x0F == 0x8
    assert data[1, 4] >> 4 == 0x9
    assert data[2, 0] == 0xF7
    assert data[2, 1] == 0xC4
    assert scale[2].tolist() == [254, 1, 1, 1]
    assert scale[3].tolist() == [1, 1, 1, 1]


@pytest.mark.api("functions.quantize_mxfp4_indexer")
@pytest.mark.accuracy
def test_scale_bytes_packed_word_layout(accuracy_backend):
    implementation, _, device = accuracy_backend
    x = torch.randn(3, HEADS, WIDTH, dtype=torch.bfloat16, device=device)
    _, scale = F.quantize_mxfp4_indexer(x, implementation=implementation)
    _, want_scale = _expected(x)
    packed = (
        scale[..., 0].int()
        | (scale[..., 1].int() << 8)
        | (scale[..., 2].int() << 16)
        | (scale[..., 3].int() << 24)
    )
    want_packed = (
        want_scale[..., 0].int()
        | (want_scale[..., 1].int() << 8)
        | (want_scale[..., 2].int() << 16)
        | (want_scale[..., 3].int() << 24)
    )
    assert torch.equal(packed.cpu(), want_packed.cpu())


@pytest.mark.api("functions.quantize_mxfp4_indexer")
@pytest.mark.accuracy
def test_nan_platform_contract(accuracy_backend):
    """NaN handling is a documented platform contract, not an IEEE propagation check.

    Ascend Triton uses fmax/fmin semantics: NaN neither contributes to the group amax nor
    becomes the maximum, so the scale follows the remaining values, and a NaN value saturates
    to code 7 without a sign bit. The eager reference propagates NaN instead, so it cannot be
    used as the expectation here; if the platform changes, this test is the contract alarm.
    """
    implementation, _, device = accuracy_backend
    if implementation == "torch":
        pytest.skip("torch reference follows IEEE NaN propagation")
    x = torch.ones(2, HEADS, WIDTH, dtype=torch.float32, device=device)
    x[0, 0, 0] = float("nan")
    x[1, 0, 0] = -float("nan")

    data, scale = F.quantize_mxfp4_indexer(x, implementation=implementation)

    assert scale[0, 0].tolist() == [125, 125, 125, 125]
    assert scale[1, 0].tolist() == [125, 125, 125, 125]
    assert data[0, 0, 0] & 0x0F == 7
    assert data[0, 0, 0] >> 4 == 6
    assert data[1, 0, 0] & 0x0F == 7

    masked = x.masked_fill(torch.isnan(x), 0.0)
    want_data, want_scale = _expected(masked)
    for row in range(2):
        expect = want_data[row, 0].cpu().clone()
        expect[0] = (expect[0] & 0xF0) | 7
        assert torch.equal(data[row, 0].cpu(), expect)
        assert torch.equal(scale[row, 0].cpu(), want_scale[row, 0].cpu())


@pytest.mark.api("functions.quantize_mxfp4_indexer")
@pytest.mark.accuracy
def test_rejects_invalid_input(accuracy_backend):
    implementation, _, device = accuracy_backend
    for bad_width in (127, 129, 64):
        with pytest.raises(ValueError, match="trailing dimension of 128"):
            F.quantize_mxfp4_indexer(
                torch.zeros(4, bad_width, dtype=torch.bfloat16, device=device), implementation=implementation
            )
    with pytest.raises(ValueError, match="floating tensor"):
        F.quantize_mxfp4_indexer(
            torch.zeros(4, WIDTH, dtype=torch.int32, device=device), implementation=implementation
        )


@pytest.mark.api("functions.quantize_mxfp4_indexer")
@pytest.mark.accuracy
@pytest.mark.parametrize("tokens", [1, 7, 32, 128], ids=lambda v: f"tokens{v}")
def test_dual_reference(accuracy_backend, tokens):
    _, _, device = accuracy_backend
    torch.manual_seed(20261215)
    x = torch.randn(tokens, HEADS, WIDTH, dtype=torch.bfloat16, device=device)
    check_dual_reference(
        F.quantize_mxfp4_indexer,
        (x,),
        implementation="triton",
        backward=False,
    )


@pytest.mark.api("functions.quantize_mxfp4_indexer")
def test_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu.a5"):
        pytest.skip("A5 Triton fake metadata")
    preload("quantize_mxfp4_indexer", implementation="triton", target=target)
    namespace = getattr(torch.ops, "mojo_npu_triton_a5")
    x = torch.randn(8, HEADS, WIDTH, dtype=torch.bfloat16, device=device)
    torch.library.opcheck(
        namespace.quantize_mxfp4_indexer_fwd.default,
        (x,),
        test_utils=("test_schema", "test_faketensor"),
    )


@pytest.mark.api("functions.quantize_mxfp4_indexer")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_compiled(accuracy_backend, backend):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU Triton compile contract")
    implementation = implementation or "triton"
    preload("quantize_mxfp4_indexer", implementation=implementation)
    x = torch.randn(8, HEADS, WIDTH, dtype=torch.bfloat16, device=device)

    def run(tensor):
        return F.quantize_mxfp4_indexer(tensor, implementation=implementation)

    try:
        eager = run(x)
        compiled = compile_fullgraph(run, backend=backend)(x)
        assert compiled[0].is_contiguous() and compiled[1].is_contiguous()
        _assert_bitexact(compiled, eager, f"compiled backend={backend}")
        _assert_bitexact(compiled, (_expected(x)), f"compiled-vs-torch backend={backend}")
    finally:
        torch._dynamo.reset()
