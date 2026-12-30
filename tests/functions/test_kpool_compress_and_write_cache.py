from dataclasses import dataclass
from dataclasses import replace
from importlib import import_module

import pytest
import torch

from torch._subclasses.fake_tensor import FakeTensorMode

from mojo_opset import Target
from mojo_opset import functions as F
from mojo_opset import preload
from mojo_opset.functions._dispatch import load_impl
from tests._checks import assert_dual_close
from tests._compile import compile_fullgraph

HEAD = 128
PAGE = 64
FP8 = torch.float8_e4m3fn
HADAMARD_SCALE = HEAD**-0.5


@dataclass(frozen=True)
class Case:
    case_id: str
    n: int
    pool: int
    index: str = "int64"
    blocks: int = 4
    layout: str = "linear"
    round_scale: bool = True
    mode: str = "write"
    seed: int = 20261103
    page: int = PAGE
    large_mean_logits: bool = False


PERF_CASES = [
    Case(f"p{pool}_n{n}", n, pool, blocks=max(1, (n + PAGE - 1) // PAGE))
    for pool in (4, 16)
    for n in (1, 3, 8, 64, 512, 4096)
]
CORRECTNESS_CASES = [
    Case(f"anchor_p{pool}_n{n}_{index}", n, pool, index, blocks, "offset17" if n == 1 else "linear")
    for n, pool, blocks in ((1, 16, 1), (3, 4, 2), (8, 4, 4), (8, 16, 4))
    for index in ("int32", "int64")
] + [
    Case("empty", 0, 4, mode="write_return"),
    Case("cross_page", 5, 16, "int32", 2, "cross_page"),
    Case("page32", 5, 16, "int32", 2, "cross_page", page=32),
    Case("page128", 5, 4, "int64", 2, "cross_page", page=128),
    Case("all_masked", 5, 4, layout="all_masked"),
    Case("write_return", 8, 16, round_scale=False, mode="write_return"),
    Case("return_only", 3, 4, mode="return"),
    Case("large_mean_logits_p4", 65, 4, mode="write_return", large_mean_logits=True),
    Case("large_mean_logits_p16", 33, 16, round_scale=False, mode="write_return", large_mean_logits=True),
]


def make_inputs(case):
    rng = torch.Generator().manual_seed(case.seed)
    shape = (case.n, case.pool, HEAD)
    k = torch.randn(shape, generator=rng)
    score = torch.randn(shape, generator=rng)
    ape = torch.randn((case.pool, HEAD), generator=rng)
    if case.large_mean_logits:
        k = k * 0.5 + 1.5
        score = score * 0.0625
        # FP32 bias supplies the common shift without erasing BF16 score differences.
        ape = ape * 0.0625 + 128.0
    k, score = k.bfloat16(), score.bfloat16()
    cache = torch.full((case.blocks, case.page, HEAD + 4), 0xA5, dtype=torch.uint8)
    loc = torch.arange(case.n, dtype=getattr(torch, case.index))
    mask = None
    if case.layout == "offset17":
        loc[0] = 17
    elif case.layout == "cross_page":
        loc[:] = torch.tensor([case.page, case.page - 1, -1, 0, 2 * case.page - 1])
        mask = torch.tensor([True, True, False, True, False])
    elif case.layout == "all_masked":
        loc.fill_(-1)
        mask = torch.zeros(case.n, dtype=torch.bool)
    return cache, k, score, ape, loc, mask


def rotated_keys(x):
    for stride in (1, 2, 4, 8, 16, 32, 64):
        pairs = x.reshape(x.shape[0], HEAD // (2 * stride), 2, stride)
        a, b = pairs.unbind(2)
        x = torch.stack((a + b, a - b), dim=2).reshape(x.shape[0], HEAD)
    return x * HADAMARD_SCALE


def quantization_scale(x, rounded):
    scale = x.abs().amax(dim=1).clamp_min(1e-4) * (1 / 448.0)
    return torch.exp2(torch.ceil(torch.log2(scale))) if rounded else scale


def reference(case, k, score, ape, mask):
    if mask is not None:
        k, score = k[mask], score[mask]
    logits = score.float() + ape
    weights = (logits - logits.amax(dim=1, keepdim=True)).exp()
    numerator = torch.zeros((k.shape[0], HEAD), dtype=torch.float32)
    denominator = torch.zeros_like(numerator)
    for slot in range(case.pool):
        numerator = torch.addcmul(numerator, k[:, slot].float(), weights[:, slot])
        denominator = denominator + weights[:, slot]
    pooled = numerator / denominator
    # Bound FP32 exp/division and accumulation differences before BF16 rounding.
    # Use weighted magnitudes so near-zero pooled values retain an absolute bound.
    eps = torch.finfo(torch.float32).eps
    weighted_abs = (k.float().abs() * weights).sum(dim=1) / denominator
    pool_error = 32 * eps * weighted_abs
    pooled_bf16 = pooled.bfloat16().float()
    pool_lo = (pooled - pool_error).bfloat16().float()
    pool_hi = (pooled + pool_error).bfloat16().float()
    pool_radius = torch.maximum(pooled_bf16 - pool_lo, pool_hi - pooled_bf16)

    rotated = rotated_keys(pooled_bf16)
    # Each Hadamard coefficient has the same magnitude. A BF16 midpoint
    # crossing before rotation can therefore affect even near-zero outputs.
    radius = (
        pool_radius.sum(dim=1, keepdim=True) + 8 * eps * pooled_bf16.abs().sum(dim=1, keepdim=True)
    ) * HADAMARD_SCALE
    x = rotated.bfloat16().float()
    lower = (rotated - radius).bfloat16().float()
    upper = (rotated + radius).bfloat16().float()
    scale = quantization_scale(x, case.round_scale)
    keys = (x / scale[:, None]).clamp(-448, 448).to(FP8)

    # Evaluate the same stored inputs in FP64 through pooling and rotation.
    # The golden pre-quantization keys let the baseline account for FP8 rounding.
    golden_weights = (score.double() + ape.double()).softmax(dim=1)
    golden_keys = rotated_keys((k.double() * golden_weights).sum(dim=1))
    golden_scale = quantization_scale(golden_keys, case.round_scale)
    return (keys, scale, lower, upper), (golden_keys, golden_scale)


def offsets(loc, page):
    loc = loc.long()
    page_base = (loc // page) * page * (HEAD + 4)
    row = loc % page
    return (
        page_base[:, None] + row[:, None] * HEAD + torch.arange(HEAD),
        page_base[:, None] + page * HEAD + row[:, None] * 4 + torch.arange(4),
    )


def check_payload(actual_k, actual_scale, baseline, golden, rounded, *, name):
    expected_k, expected_scale, lower, upper = baseline
    golden_keys, golden_scale = golden
    # Scale is computed from BF16 rotated keys. Dequantization also includes the FP8 rounding.
    observed = actual_k.float()
    assert_dual_close(actual_scale, expected_scale, golden_scale, torch.bfloat16, tier=1, name=f"{name} scale")
    assert_dual_close(
        observed * actual_scale[:, None],
        expected_k.float() * expected_scale[:, None],
        golden_keys,
        FP8,
        tier=1,
        name=f"{name} dequantized keys",
    )
    torch.testing.assert_close(actual_scale, expected_scale, rtol=0 if rounded else 0.008, atol=0)
    actual = actual_k.view(torch.uint8).to(torch.int16)
    expected = expected_k.view(torch.uint8).to(torch.int16)
    # Monotonic FP8 codes with +0 and -0 treated as the same value.
    actual = torch.where(actual >= 128, 128 - actual, actual)
    expected = torch.where(expected >= 128, 128 - expected, expected)
    delta = (actual - expected).abs()
    # Compare in numeric space against the FP8-rounded endpoints using the
    # scale already checked above. This keeps the allowance local to each value.
    scale = actual_scale[:, None]
    lo = (lower / scale).clamp(-448, 448).to(FP8).float()
    hi = (upper / scale).clamp(-448, 448).to(FP8).float()
    outside = (observed < lo) | (observed > hi)
    bad = ((delta > 1) & outside) | ~torch.isfinite(observed)
    if bad.any():
        row, column = bad.nonzero()[0].tolist()
        raise AssertionError(
            f"{name} FP8 mismatch at row {row}, dim {column}: got {observed[row, column].item()}, "
            f"expected {expected_k[row, column].float().item()}, "
            f"interval [{lo[row, column].item()}, {hi[row, column].item()}], "
            f"scale {actual_scale[row].item()}, max code distance {delta.max().item()}"
        )


def check(case, original, device_values, result):
    cache, k, score, ape, loc, mask = original
    baseline, golden = reference(case, k, score, ape, mask)
    actual = device_values[0].cpu()
    untouched = torch.ones(cache.numel(), dtype=torch.bool)
    if case.mode != "return":
        k_off, s_off = offsets(loc if mask is None else loc[mask], case.page)
        flat = actual.flatten()
        check_payload(
            flat[k_off].view(FP8),
            flat[s_off].flatten().view(torch.float32),
            baseline,
            golden,
            case.round_scale,
            name="cache",
        )
        untouched[k_off] = False
        untouched[s_off] = False
    if not torch.equal(actual.flatten()[untouched], cache.flatten()[untouched]):
        raise AssertionError("cache bytes outside write targets changed")
    if case.mode == "write":
        if result is not None:
            raise AssertionError("unexpected returned tensors")
    else:
        result_k, result_scale = (value.cpu() for value in result)
        check_payload(result_k, result_scale, baseline, golden, case.round_scale, name="return")
    for initial, final in zip(original[1:], device_values[1:]):
        if initial is not None and not torch.equal(initial, final.cpu()):
            raise AssertionError("an input tensor changed")


def run_case(case, values, implementation):
    cache, key, score, ape, loc, mask = values
    return F.kpool_compress_and_write_cache(
        cache,
        key,
        score,
        ape,
        loc,
        case.pool,
        write_mask=mask,
        round_scale=case.round_scale,
        return_compressed=case.mode != "write",
        write_cache=case.mode != "return",
        implementation=implementation,
    )


@pytest.mark.api("functions.kpool_compress_and_write_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize("case", PERF_CASES + CORRECTNESS_CASES, ids=lambda case: case.case_id)
def test_kpool_compress_and_write_cache_accuracy(accuracy_backend, case):
    implementation, target, device = accuracy_backend
    if Target.parse(target).arch_key not in {"npu.a2", "npu.a5"}:
        pytest.skip("KPool compression kernels support Ascend A2 and A5")

    original = make_inputs(case)
    cpu_values = tuple(value.clone() if value is not None else None for value in original)
    check(case, original, cpu_values, run_case(case, cpu_values, "torch"))
    device_values = tuple(value.to(device) if value is not None else None for value in original)
    check(case, original, device_values, run_case(case, device_values, implementation))


@pytest.mark.api("functions.kpool_compress_and_write_cache")
@pytest.mark.accuracy
def test_kpool_compress_and_write_cache_padded_pages(accuracy_backend):
    implementation, _, device = accuracy_backend
    case = Case("padded_pages", 65, 4)
    cache, key, score, ape, loc, mask = make_inputs(case)
    loc = loc.flip(0)
    payload_bytes = case.page * (HEAD + 4)
    backing = torch.full((case.blocks, payload_bytes + 16), 0xA5, dtype=torch.uint8)

    for target_device, provider in (("cpu", "torch"), (device, implementation)):
        actual_backing = backing.to(target_device, copy=True)
        actual_cache = actual_backing[:, 4 : 4 + payload_bytes].view(cache.shape)
        values = (actual_cache, *(value.to(target_device, copy=True) for value in (key, score, ape, loc)), mask)
        check(case, (cache, key, score, ape, loc, mask), values, run_case(case, values, provider))
        torch.testing.assert_close(actual_backing[:, :4].cpu(), backing[:, :4])
        torch.testing.assert_close(actual_backing[:, 4 + payload_bytes :].cpu(), backing[:, 4 + payload_bytes :])


@pytest.mark.reference
@pytest.mark.accuracy
def test_kpool_compress_and_write_cache_rejects_mixed_devices():
    case = PERF_CASES[0]
    cache, key, score, ape, loc, mask = make_inputs(case)
    values = (cache, key, score, ape, loc.to("meta"), mask)
    with pytest.raises(ValueError, match="same device"):
        run_case(case, values, "torch")


DISPATCH_CASES = [
    Case(f"boundary_p{pool}_n{n}", n, pool, blocks=(n + PAGE - 1) // PAGE + 1)
    for pool, sizes in ((4, (63, 64, 65, 511, 512, 513)), (16, (63, 64, 65, 511, 512, 513, 2047, 2048, 2049)))
    for n in sizes
]


@pytest.mark.api("functions.kpool_compress_and_write_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize("case", DISPATCH_CASES, ids=lambda case: case.case_id)
def test_kpool_compress_and_write_cache_dispatch(accuracy_backend, case):
    implementation, _, device = accuracy_backend
    original = make_inputs(case)
    # Reverse slots so complete tiles exercise the scattered-write fallback.
    original = (*original[:4], original[4].flip(0), original[5])
    device_values = tuple(value.to(device) if value is not None else None for value in original)
    check(case, original, device_values, run_case(case, device_values, implementation))


@pytest.mark.api("functions.kpool_compress_and_write_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize("variant", ("noncontiguous", "stream"))
def test_kpool_compress_and_write_cache_input_layout_and_stream(accuracy_backend, variant):
    implementation, _, device = accuracy_backend
    case = Case(variant, 65, 4)
    original = make_inputs(case)
    device_values = list(value.to(device) if value is not None else None for value in original)
    if variant == "noncontiguous":
        for i in (1, 2, 3):
            value = device_values[i]
            device_values[i] = value.transpose(-1, -2).contiguous().transpose(-1, -2)
            assert not device_values[i].is_contiguous()
        result = run_case(case, device_values, implementation)
    else:
        torch.npu.synchronize()
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            device_values[1].copy_(original[1].to(device))
            result = run_case(case, device_values, implementation)
        stream.synchronize()
    check(case, original, device_values, result)


@pytest.mark.api("functions.kpool_compress_and_write_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize("mode", ("write", "write_return", "return"))
def test_kpool_compress_and_write_cache_uses_tensor_device(accuracy_backend, mode):
    implementation, _, device = accuracy_backend
    if device != "npu" or torch.npu.device_count() < 2:
        pytest.skip("KPool device placement test requires two visible NPUs")

    caller = torch.npu.current_device()
    destination = torch.device("npu", (caller + 1) % torch.npu.device_count())
    stream = torch.npu.Stream(device=destination)
    case = Case("cross_device", 5, 4, mode=mode)
    original = make_inputs(case)
    with torch.npu.stream(stream):
        values = tuple(value.to(destination) if value is not None else None for value in original)
        with torch.npu.device(caller):
            assert torch.npu.current_device() == caller
            result = run_case(case, values, implementation)
            assert torch.npu.current_device() == caller
        assert torch.npu.current_stream(destination) == stream
    stream.synchronize()

    if result is not None:
        assert all(value.device == destination for value in result)
    check(case, original, values, result)


@pytest.mark.api("functions.kpool_compress_and_write_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize("backend", ("eager", "aot_eager"))
@pytest.mark.parametrize("mode", ("write", "write_return", "return"))
@pytest.mark.parametrize("pool,n", ((4, 3), (4, 64), (16, 512), (16, 2049)))
def test_kpool_compress_and_write_cache_fullgraph(accuracy_backend, backend, mode, pool, n):
    implementation, _, device = accuracy_backend
    preload("kpool_compress_and_write_cache", implementation=implementation)
    case = Case("compile", n, pool, blocks=(n + PAGE - 1) // PAGE + 1, mode=mode)
    cache = make_inputs(case)[0].to(device)

    def run(cache, key, score, ape, loc):
        return F.kpool_compress_and_write_cache(
            cache,
            key,
            score,
            ape,
            loc,
            pool,
            return_compressed=mode != "write",
            write_cache=mode != "return",
            implementation=implementation,
        )

    try:
        compiled = compile_fullgraph(run, backend=backend)
        for step in (1, 2):
            _, key, score, ape, loc, mask = make_inputs(replace(case, seed=case.seed + step))
            loc = (loc + step) % (case.blocks * case.page)
            original = (cache.cpu().clone(), key, score, ape, loc, mask)
            values = (cache, *(value.to(device) for value in original[1:5]), None)
            result = compiled(*values[:5])
            check(case, original, values, result)
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.kpool_compress_and_write_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize("backend", ("eager", "aot_eager"))
@pytest.mark.parametrize("layout,n", (("cross_page", 5), ("all_masked", 5), ("linear", 0)))
def test_kpool_compress_and_write_cache_masked_fullgraph(accuracy_backend, backend, layout, n):
    implementation, _, device = accuracy_backend
    preload("kpool_compress_and_write_cache", implementation=implementation)
    case = Case("compile_mask", n, 4, layout=layout)
    original = make_inputs(case)
    values = tuple(value.to(device) if value is not None else None for value in original)

    def run(cache, key, score, ape, loc, mask):
        return F.kpool_compress_and_write_cache(
            cache,
            key,
            score,
            ape,
            loc,
            4,
            write_mask=mask,
            implementation=implementation,
        )

    try:
        compiled = compile_fullgraph(run, backend=backend)
        result = compiled(*values)
        check(case, original, values, result)
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.kpool_compress_and_write_cache")
@pytest.mark.accuracy
def test_kpool_compress_and_write_cache_schema_and_fake(accuracy_backend):
    implementation, _, device = accuracy_backend
    preload("kpool_compress_and_write_cache", implementation=implementation)
    forward, _ = load_impl("kpool_compress_and_write_cache", implementation)
    if implementation == "torch":
        pytest.skip("Schema checks apply to the Triton custom operators")
    provider = import_module(forward.__module__)
    values = make_inputs(PERF_CASES[0])
    args = tuple(value.to(device) for value in values[:5])
    for leaf_name, mode in (
        ("_kpool_write_leaf", "write"),
        ("_kpool_write_return_leaf", "write_return"),
        ("_kpool_return_leaf", "return"),
    ):
        leaf = getattr(provider, leaf_name)
        schema = leaf._opoverload._schema
        assert bool(schema.arguments[0].alias_info and schema.arguments[0].alias_info.is_write) == (mode != "return")
        assert all(arg.alias_info is None for arg in schema.arguments[1:])
        leaf_args = (*args, 4, None, True) if mode == "write" else (*args, 4, True)
        torch.library.opcheck(leaf, leaf_args, test_utils=("test_schema", "test_faketensor"))
        with FakeTensorMode() as fake:
            result = F.kpool_compress_and_write_cache(
                *(fake.from_tensor(value) for value in args),
                4,
                return_compressed=mode != "write",
                write_cache=mode != "return",
                implementation=implementation,
            )
            if mode == "write":
                assert result is None
            else:
                key, scale = result
                assert key.shape == (1, HEAD) and key.dtype == FP8
                assert scale.shape == (1,) and scale.dtype == torch.float32
                assert key.device == args[1].device and scale.device == args[1].device


@pytest.mark.api("functions.kpool_compress_and_write_cache")
@pytest.mark.accuracy
def test_kpool_compress_and_write_cache_fullgraph_rejects_unaligned_cache(accuracy_backend):
    implementation, _, device = accuracy_backend
    if implementation == "torch":
        pytest.skip("Runtime alignment check belongs to the Triton operator")
    preload("kpool_compress_and_write_cache", implementation=implementation)
    case = PERF_CASES[0]
    cache, key, score, ape, loc, _ = make_inputs(case)
    backing = torch.empty(cache.numel() + 1, dtype=torch.uint8, device=device)
    cache = backing[1:].view(cache.shape)
    key, score, ape, loc = (value.to(device) for value in (key, score, ape, loc))

    def run(cache, key, score, ape, loc):
        return F.kpool_compress_and_write_cache(cache, key, score, ape, loc, 4, implementation=implementation)

    try:
        compiled = compile_fullgraph(run)
        with pytest.raises(ValueError, match="4-byte aligned"):
            compiled(cache, key, score, ape, loc)
    finally:
        torch._dynamo.reset()


@dataclass(frozen=True)
class ModelPrefillCase:
    """Synthetic vLLM prefill request lengths and paged cache capacity."""

    case_id: str
    pool: int
    request_lengths: tuple[int, ...]
    context_limit: int = 16384
    start_position: int = 0

    @property
    def n(self):
        return sum(self.request_lengths)

    @property
    def writes(self):
        return sum(length // self.pool for length in self.request_lengths)

    @property
    def pages_per_request(self):
        slots = (self.context_limit + self.pool - 1) // self.pool
        return (slots + PAGE - 1) // PAGE

    @property
    def operator_case(self):
        return Case(self.case_id, self.n, self.pool, blocks=len(self.request_lengths) * self.pages_per_request)


MODEL_PREFILL_CASES = [
    ModelPrefillCase("A_p4_t4", 4, (4,)),
    ModelPrefillCase("A_p4_t16", 4, (16,)),
    ModelPrefillCase("A_p4_t64", 4, (64,)),
    ModelPrefillCase("A_p4_t256", 4, (256,)),
    ModelPrefillCase("A_p4_t512", 4, (512,)),
    ModelPrefillCase("A_p4_t2048", 4, (2048,)),
    ModelPrefillCase("A_p4_t4096", 4, (4096,)),
    ModelPrefillCase("A_p4_t8192", 4, (8192,)),
    ModelPrefillCase("A_p4_t16384", 4, (16384,)),
    ModelPrefillCase("A_p4_t24576", 4, (24576,), context_limit=24576),
    ModelPrefillCase("A_p4_t32768", 4, (32768,), context_limit=32768),
    ModelPrefillCase("B_p4_t8192_b32_equal", 4, (256,) * 32),
    ModelPrefillCase("B_p4_t8192_b32_ragged", 4, (255,) * 31 + (287,)),
    ModelPrefillCase("B_p4_t16384_b32_equal", 4, (512,) * 32),
    ModelPrefillCase("B_p4_t16384_b32_ragged", 4, (511,) * 31 + (543,)),
    ModelPrefillCase("B_p4_t24576_b256_equal", 4, (96,) * 256),
    ModelPrefillCase("B_p4_t24576_b256_ragged", 4, (95,) * 255 + (351,)),
    ModelPrefillCase("B_p4_t32768_b128_equal", 4, (256,) * 128),
    ModelPrefillCase("B_p4_t32768_b128_ragged", 4, (255,) * 127 + (383,)),
    ModelPrefillCase("C_p4_t8192_ctx16384", 4, (8192,), start_position=8192),
    ModelPrefillCase("C_p4_t8192_ctx131072", 4, (8192,), context_limit=131072, start_position=122880),
    ModelPrefillCase("C_p4_t8192_ctx262144", 4, (8192,), context_limit=262144, start_position=253952),
    ModelPrefillCase("D_p4_t5", 4, (5,)),
    ModelPrefillCase("D_p4_t255", 4, (255,)),
    ModelPrefillCase("D_p4_t257", 4, (257,)),
    ModelPrefillCase("D_p4_t260", 4, (260,)),
    ModelPrefillCase("D_p4_t48_b16_all_masked", 4, (3,) * 16),
    ModelPrefillCase("E_p4_t65536_stress", 4, (65536,), context_limit=65536),
    ModelPrefillCase("E_p16_t16_compat", 16, (16,)),
    ModelPrefillCase("E_p16_t17_compat", 16, (17,)),
    ModelPrefillCase("E_p16_t8192_compat", 16, (8192,)),
    ModelPrefillCase("E_p16_t65536_compat", 16, (65536,), context_limit=65536),
]
MODEL_SKIP_CASES = [
    ModelPrefillCase("D_caller_t0", 4, (0,)),
    ModelPrefillCase("D_caller_t1", 4, (1,)),
    ModelPrefillCase("D_caller_t3", 4, (3,)),
]


def make_model_prefill_inputs(case):
    """Materialize the caller's overlapping gathers and pool-granular slot mask.

    Each request owns a shuffled, disjoint physical page table. Positions start
    on pool boundaries, as required by the upstream caller. Input preparation
    stays outside operator-only performance timing, including E2E timing.
    """
    assert case.pool in (4, 16)
    assert case.start_position % case.pool == 0
    assert all(0 <= length <= case.context_limit - case.start_position for length in case.request_lengths)
    if case.n < case.pool:
        return None  # The model caller returns before invoking the operator.

    rng = torch.Generator().manual_seed(20261119)
    key = torch.randn((case.n, HEAD), generator=rng).bfloat16()
    score = torch.randn((case.n, HEAD), generator=rng).bfloat16()
    ape = torch.randn((case.pool, HEAD), generator=rng)
    op_case = case.operator_case
    cache = torch.full((op_case.blocks, PAGE, HEAD + 4), 0xA5, dtype=torch.uint8)
    page_table = torch.randperm(op_case.blocks, generator=rng).reshape(-1, case.pages_per_request)
    loc = torch.full((case.n,), -1, dtype=torch.int64)
    begin = 0
    for request, length in enumerate(case.request_lengths):
        local = torch.arange(length)
        position = case.start_position + local
        complete = position % case.pool == case.pool - 1
        pool_id = position[complete] // case.pool
        physical_page = page_table[request, pool_id // PAGE]
        loc[begin + local[complete]] = physical_page * PAGE + pool_id % PAGE
        begin += length

    pos = torch.arange(case.n)
    mask = (loc >= 0) & (pos >= case.pool - 1)
    indices = (pos - (case.pool - 1)).clamp_min(0)[:, None] + torch.arange(case.pool)[None, :]
    return cache, key[indices], score[indices], ape, loc, mask


@pytest.mark.reference
@pytest.mark.parametrize("case", MODEL_PREFILL_CASES, ids=lambda case: case.case_id)
def test_model_prefill_fixture_contract(case):
    cache, key, score, _, loc, mask = make_model_prefill_inputs(case)
    assert key.shape == score.shape == (case.n, case.pool, HEAD)
    assert mask.sum().item() == case.writes
    assert (loc[~mask] == -1).all()
    assert torch.unique(loc[mask]).numel() == case.writes
    assert ((loc[mask] >= 0) & (loc[mask] < cache.shape[0] * PAGE)).all()
    # Independently enumerate each request's legal complete pools. Every valid
    # gathered window must belong to that request and end at the selected row.
    begin = 0
    selected = []
    for length in case.request_lengths:
        selected.extend(range(begin + case.pool - 1, begin + length, case.pool))
        begin += length
    assert mask.nonzero().flatten().tolist() == selected
    if selected:
        rng = torch.Generator().manual_seed(20261119)
        flat_key = torch.randn((case.n, HEAD), generator=rng).bfloat16()
        flat_score = torch.randn((case.n, HEAD), generator=rng).bfloat16()
        window = torch.tensor(selected)[:, None] - case.pool + 1 + torch.arange(case.pool)[None, :]
        expected_key, expected_score = flat_key[window], flat_score[window]
        assert torch.equal(key[mask], expected_key)
        assert torch.equal(score[mask], expected_score)


@pytest.mark.reference
@pytest.mark.parametrize("case", MODEL_SKIP_CASES, ids=lambda case: case.case_id)
def test_model_prefill_short_batch_skips_operator(case):
    assert make_model_prefill_inputs(case) is None


@pytest.mark.api("functions.kpool_compress_and_write_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize("case", MODEL_PREFILL_CASES, ids=lambda case: case.case_id)
def test_kpool_compress_model_prefill_accuracy(accuracy_backend, case):
    implementation, target, device = accuracy_backend
    if Target.parse(target).arch_key not in {"npu.a2", "npu.a5"}:
        pytest.skip("KPool compression kernels support Ascend A2 and A5")
    original = make_model_prefill_inputs(case)
    cpu_values = tuple(value.clone() for value in original)
    check(case.operator_case, original, cpu_values, run_case(case.operator_case, cpu_values, "torch"))
    device_values = tuple(value.to(device) for value in original)
    check(case.operator_case, original, device_values, run_case(case.operator_case, device_values, implementation))
