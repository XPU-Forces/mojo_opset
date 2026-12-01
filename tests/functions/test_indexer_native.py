"""A5 native LI entry, layout, compiler, and repeatability regressions."""

from functools import partial
from itertools import product

import pytest
import torch

from torch._subclasses.fake_tensor import FakeTensorMode

from mojo_opset import Target
from mojo_opset import functions
from mojo_opset import preload
from mojo_opset.functions._dispatch import resolve_implementation
from tests._checks import assert_dual_close
from tests._checks import assert_repeatable
from tests._checks import check_interleaved_streams
from tests._checks import check_nondefault_stream_lifetime
from tests._checks import check_queued_storage_resize
from tests._checks import check_stream_storage_retirement
from tests._compile import compile_fullgraph
from tests.functions.test_indexer import _lightning_fp64


DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.int8)
# Sixteen packed entries and four separate FP16/BF16 H128 decode entries.
ENTRY_CASES = [
    pytest.param(dtype, heads, dim, 5, 129, id=f"{dtype}-h{heads}-d{dim}-prefill")
    for dtype, heads, dim in product(DTYPES, (64, 128), (64, 128))
] + [
    pytest.param(dtype, 128, dim, 1, 2051, id=f"{dtype}-h128-d{dim}-decode")
    for dtype, dim in product((torch.float16, torch.bfloat16), (64, 128))
]
COMPILE_CASES = [
    pytest.param(dtype, 64, 128, 5, id=f"{dtype}-prefill") for dtype in DTYPES
] + [
    pytest.param(dtype, 128, dim, 1, id=f"{dtype}-d{dim}-decode")
    for dtype, dim in product((torch.float16, torch.bfloat16), (64, 128))
]


@pytest.fixture
def native_li_backend(accuracy_backend):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.a5") or (
        implementation or resolve_implementation("lightning_indexer", Target.parse(target))
    ) != "native":
        pytest.skip("Native LI requires the selected A5 native provider")
    from mojo_opset.kernels.npu_a5_native.lightning_indexer import lightning_indexer_fwd

    return device, lightning_indexer_fwd


def _inputs(device, dtype, heads, dim, queries, keys, *, batch=2, scale_dtype=torch.float32):
    def values(shape):
        if dtype == torch.int8:
            return torch.randint(-128, 128, shape, device=device, dtype=dtype)
        return torch.randn(shape, device=device, dtype=dtype)

    # Exercise normalization in the public API and in the native leaf itself.
    query = values((batch, queries, heads, dim * 2))[..., ::2]
    key = values((batch, keys, dim * 2))[..., ::2]
    weights = (torch.randn(batch, queries, heads * 2, device=device) * 0.02)[..., ::2]
    scale = (torch.randn(batch, keys * 2, device=device) * 0.02).to(scale_dtype)[:, ::2]
    return query, weights, key, scale


def _assert_scores_dual(actual, inputs):
    cpu_inputs = tuple(t.detach().cpu() if t is not None else None for t in inputs)
    baseline = functions.lightning_indexer(*cpu_inputs, implementation="torch")
    golden = _lightning_fp64(*cpu_inputs)
    q_dtype = inputs[0].dtype
    budget_dtype = torch.float32 if q_dtype == torch.int8 else q_dtype
    assert_dual_close(actual, baseline, golden, budget_dtype, name="index_score")


def _check_scores(inputs):
    actual = functions.lightning_indexer(*inputs, implementation="native")
    assert actual.shape == (inputs[0].shape[0], inputs[0].shape[1], inputs[2].shape[1])
    assert actual.dtype == torch.float32 and actual.is_contiguous()
    _assert_scores_dual(actual, inputs)
    return actual


@pytest.mark.api("functions.lightning_indexer")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype,heads,dim,queries,keys", ENTRY_CASES)
def test_native_entries_and_tails(native_li_backend, dtype, heads, dim, queries, keys):
    # M=5 exercises packed/pair-packed group tails; N=129/2051 crosses tile boundaries.
    _check_scores(_inputs(native_li_backend[0], dtype, heads, dim, queries, keys))


@pytest.mark.api("functions.lightning_indexer")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scale_kind", ("omitted", "broadcast", "fp16", "bf16"))
def test_native_key_scale_contract(native_li_backend, dtype, scale_kind):
    scale_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(scale_kind, torch.float32)
    query, weights, key, scale = _inputs(
        native_li_backend[0], dtype, 128, 64, 3, 257, scale_dtype=scale_dtype
    )
    if scale_kind == "omitted":
        scale = None
    elif scale_kind == "broadcast":
        scale = scale[0]
    _check_scores((query, weights, key, scale))


@pytest.mark.api("functions.lightning_indexer")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch,queries,keys", ((0, 3, 65), (2, 0, 65), (2, 3, 0)))
def test_native_empty_contract(native_li_backend, dtype, batch, queries, keys):
    device, forward = native_li_backend
    inputs = _inputs(device, dtype, 64, 128, queries, keys, batch=batch)
    _check_scores(inputs)
    torch.library.opcheck(forward, inputs, test_utils=("test_schema", "test_faketensor"))


@pytest.mark.api("functions.lightning_indexer")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype,heads,dim,queries,keys", ENTRY_CASES)
def test_native_fake_and_strided_leaf(native_li_backend, dtype, heads, dim, queries, keys):
    device, forward = native_li_backend
    inputs = _inputs(device, dtype, heads, dim, queries, keys, scale_dtype=torch.bfloat16)
    actual = forward(*inputs)
    _assert_scores_dual(actual, inputs)
    with FakeTensorMode() as mode:
        fake = forward(*(mode.from_tensor(t) for t in inputs))
    assert (actual.shape, actual.dtype, actual.device, actual.stride()) == (
        fake.shape, fake.dtype, fake.device, fake.stride()
    )
    assert actual.is_contiguous()
    torch.library.opcheck(forward, inputs, test_utils=("test_schema", "test_faketensor"))


@pytest.mark.api("functions.lightning_indexer")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype,heads,dim,queries", COMPILE_CASES)
@pytest.mark.parametrize("backend", ("eager", "aot_eager"))
def test_native_fullgraph(native_li_backend, dtype, heads, dim, queries, backend):
    preload("lightning_indexer", implementation="native")

    def run(*inputs):
        output = functions.lightning_indexer(*inputs, implementation="native")
        return output, output.stride(), output.is_contiguous()

    try:
        compiled = compile_fullgraph(run, backend=backend)
        for keys in (129, 257):
            inputs = _inputs(native_li_backend[0], dtype, heads, dim, queries, keys)
            # Compile through symbolic N, including its relation to key_scale.
            torch._dynamo.mark_dynamic(inputs[2], 1)
            torch._dynamo.mark_dynamic(inputs[3], 1)
            actual, stride, contiguous = compiled(*inputs)
            _assert_scores_dual(actual, inputs)
            assert actual.dtype == torch.float32 and contiguous and actual.is_contiguous()
            assert tuple(stride) == actual.stride()
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.lightning_indexer")
@pytest.mark.bitwise
@pytest.mark.parametrize("dtype,heads,dim,queries,keys", ENTRY_CASES)
def test_native_multiwave_bitwise(native_li_backend, dtype, heads, dim, queries, keys):
    # Prefill has enough work for multiple persistent tasks per physical core.
    queries = 65 if queries > 1 else 1
    inputs = _inputs(native_li_backend[0], dtype, heads, dim, queries, 2051)
    assert_repeatable(partial(functions.lightning_indexer, implementation="native"), inputs, backward=False)


@pytest.mark.api("functions.lightning_indexer")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", DTYPES)
def test_native_nondefault_stream(native_li_backend, dtype):
    device = native_li_backend[0]
    inputs = _inputs(device, dtype, 64, 128, 5, 257, scale_dtype=torch.float16)
    check_nondefault_stream_lifetime(partial(functions.lightning_indexer, implementation="native"), inputs)


@pytest.mark.api("functions.lightning_indexer")
@pytest.mark.bitwise
def test_native_interleaved_streams(native_li_backend):
    device = native_li_backend[0]
    inputs_a = tuple(t.contiguous() for t in _inputs(device, torch.bfloat16, 64, 128, 5, 129))
    inputs_b = tuple(t.contiguous() for t in _inputs(device, torch.float16, 128, 128, 17, 257))
    check_interleaved_streams(partial(functions.lightning_indexer, implementation="native"), inputs_a, inputs_b)


@pytest.mark.api("functions.lightning_indexer")
@pytest.mark.bitwise
@pytest.mark.parametrize("nondefault_stream", (False, True))
def test_native_queued_input_storage_resize(native_li_backend, nondefault_stream):
    """FSDP can resize a live input storage to zero immediately after an async op returns."""
    device = native_li_backend[0]
    inputs = tuple(t.contiguous() for t in _inputs(device, torch.bfloat16, 64, 128, 16, 512, batch=4))
    check_queued_storage_resize(
        partial(functions.lightning_indexer, implementation="native"),
        inputs,
        nondefault_stream=nondefault_stream,
    )


@pytest.mark.api("functions.lightning_indexer")
@pytest.mark.accuracy
@pytest.mark.parametrize("handoff", ("same", "wait"))
@pytest.mark.parametrize("contiguous_inputs", (False, True))
def test_native_stream_handoff_and_storage_retirement(native_li_backend, handoff, contiguous_inputs):
    device = native_li_backend[0]
    inputs = _inputs(
        device,
        torch.bfloat16,
        128,
        128,
        16,
        1024,
        batch=4,
        scale_dtype=torch.float32 if contiguous_inputs else torch.bfloat16,
    )
    if contiguous_inputs:
        inputs = tuple(t.contiguous() for t in inputs)
    check_stream_storage_retirement(
        partial(functions.lightning_indexer, implementation="native"),
        inputs,
        handoff=handoff,
    )
