"""write_mxfp4_indexer_cache accuracy and contract cases (A5 MXFP4 index cache).

Three kinds of evidence:
1. the upstream vllm_ascend case: fused write vs two-pass (write + fold) under ACL Graph replay;
2. bit-exact comparison against the ``torch`` provider across every output plane;
3. branch coverage: validation errors, dense_query layout fallback, masked rows,
   int64 address widening, empty tokens and non-64 row strides.
"""

import inspect

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from tests._checks import check_dual_reference

FILL = 165
HEADS = 32


def _assert_bitexact(got: torch.Tensor, want: torch.Tensor, msg: str) -> None:
    assert got.dtype == want.dtype, f"{msg}: dtype {got.dtype} != {want.dtype}"
    assert got.shape == want.shape, f"{msg}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    assert torch.equal(got.cpu(), want.cpu()), f"{msg}: bitwise comparison failed"


def _alloc_planes(pages: int, rows: int, device: str, row_pad: int = 1):
    """Allocate data/scale planes; row_pad > 1 makes the row stride differ from 64/4."""
    key_base = torch.full((pages, rows, row_pad, 64), FILL, dtype=torch.uint8, device=device)
    scale_base = torch.full((pages, rows, row_pad, 4), FILL, dtype=torch.uint8, device=device)
    return key_base[:, :, :1], scale_base[:, :, :1]


def _make_slots(tokens: int, pages: int, rows: int, dtype, device: str, mask_every: int = 7):
    """Unique (page, row) coordinates covering every group/lane, with masked rows mixed in."""
    assert pages * rows >= tokens and rows >= (tokens + pages - 1) // pages
    perm = torch.randperm(tokens)
    page = perm % pages
    row = perm // pages
    slots = torch.stack((page, row), dim=1).to(dtype)
    if mask_every:
        slots[::mask_every] = -1
    return slots.to(device)


def _make_query(tokens: int, device: str):
    sf_host = torch.randint(0, 256, (tokens, HEADS, 4), dtype=torch.uint8)
    sf_host[0, 0] = torch.tensor([0x01, 0x02, 0x03, 0x84], dtype=torch.uint8)
    weights_host = torch.randn(tokens, HEADS, dtype=torch.float32)
    return sf_host, (sf_host.to(device), weights_host.to(device)), weights_host


def _expected_dense(sf_host: torch.Tensor, weights_host: torch.Tensor):
    """Host-side dense query expectation: int16 word pairs plus bf16 head weights."""
    b0, b1, b2, b3 = sf_host.reshape(-1, 4).to(torch.int32).unbind(dim=1)
    packed_sf = torch.stack((b0 | (b1 << 8), b2 | (b3 << 8)), dim=1).to(torch.int16)
    return packed_sf.contiguous(), weights_host.to(torch.bfloat16).contiguous()


def _write_planes(x, slots, data_cache, scale_cache, folded, implementation=None):
    """Dual-reference entry point: return the mutated planes so they can be compared."""
    F.write_mxfp4_indexer_cache(
        x, slots, data_cache, scale_cache, folded=folded, implementation=implementation
    )
    return data_cache, scale_cache, folded


# ---------------------------------------------------------------------------
# 1. Upstream vllm_ascend case: fused write vs two-pass (write + fold) under graph replay
# ---------------------------------------------------------------------------


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize("with_query", [False, True])
def test_folded_writer_matches_two_pass_graph_replay(accuracy_backend, with_query):
    """Check cache writes and dense-query formatting across graph replays."""
    import torch_npu  # noqa: F401

    implementation, _, device = accuracy_backend
    tokens, rows, pages, heads = 32, 128, 3, 32
    torch.manual_seed(42)
    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    query = None
    sf_host = weights_host = None
    if with_query:
        sf_host = torch.randint(0, 256, (tokens, heads, 4), dtype=torch.uint8)
        sf_host[0, 0] = torch.tensor([0x01, 0x02, 0x03, 0x84], dtype=torch.uint8)
        weights_host = torch.randn(tokens, heads, dtype=torch.float32)
        query = (sf_host.to(device), weights_host.to(device))
    slots = torch.empty((tokens, 2), dtype=torch.int32, device=device)
    token = torch.arange(tokens, dtype=torch.int32)
    pages_host = (token // 8) % pages

    def allocate_planes():
        # Distinct page paddings catch accidental reuse of the raw plane stride.
        key = torch.full((pages, rows + 16, 1, 64), FILL, device=device, dtype=torch.uint8)[:, :rows]
        scale = torch.full((pages, rows + 32, 1, 4), FILL, device=device, dtype=torch.uint8)[:, :rows]
        folded = torch.full((pages, rows // 8 + 1, 1, 544), FILL, device=device, dtype=torch.uint8)[
            :, : rows // 8
        ]
        return key, scale, folded

    actual, expected = allocate_planes(), allocate_planes()

    def write():
        return F.write_mxfp4_indexer_cache(
            x, slots, *actual[:2], dense_query=query, folded=actual[2], implementation=implementation
        )

    slots.fill_(-1)
    write()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = write()
    for offset in (0, rows - 4):
        addresses = torch.stack((pages_host, (token + offset) % rows), dim=1)
        addresses[::7] = -1
        slots.copy_(addresses)
        x.neg_()
        if query is not None:
            sf_host = torch.bitwise_not(sf_host)
            weights_host = -weights_host
            query[0].copy_(sf_host)
            query[1].copy_(weights_host)
        graph.replay()
        F.write_mxfp4_indexer_cache(x, slots, *expected[:2], implementation=implementation)
        F.fold_indexer_cache_rows(expected[:2], expected[2], slots, implementation=implementation)
        for got, want in zip(actual, expected):
            assert torch.equal(got, want)
        if query is not None:
            want_sf, want_bf16 = _expected_dense(sf_host, weights_host)
            packed_sf, bf16_weights = outputs
            assert packed_sf.stride() == (1, tokens * heads)
            torch.testing.assert_close(packed_sf.cpu(), want_sf, atol=0, rtol=0)
            torch.testing.assert_close(bf16_weights.cpu(), want_bf16, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# 2. Bit-exact comparison against the torch provider across all output planes
# ---------------------------------------------------------------------------


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "tokens,rows,pages",
    [(1, 8, 1), (7, 16, 1), (32, 64, 3), (96, 128, 4)],
)
@pytest.mark.parametrize("with_query", [False, True])
@pytest.mark.parametrize("slots_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("with_folded", [False, True])
def test_write_matches_torch_reference(
    accuracy_backend, tokens, rows, pages, with_query, slots_dtype, with_folded
):
    implementation, _, device = accuracy_backend
    torch.manual_seed(tokens * 100 + rows + pages)
    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    slots = _make_slots(tokens, pages, rows, slots_dtype, device)
    query = None
    if with_query:
        _, query, _ = _make_query(tokens, device)

    folded = None
    if with_folded:
        folded = torch.full((pages, rows // 8, 1, 544), FILL, dtype=torch.uint8, device=device)
    key, scale = _alloc_planes(pages, rows, device)
    outputs = F.write_mxfp4_indexer_cache(
        x, slots, key, scale, dense_query=query, folded=folded, implementation=implementation
    )

    want_key, want_scale = _alloc_planes(pages, rows, device)
    want_folded = torch.full_like(folded, FILL) if with_folded else None
    want_outputs = F.write_mxfp4_indexer_cache(
        x, slots, want_key, want_scale, dense_query=query, folded=want_folded, implementation="torch"
    )

    _assert_bitexact(key, want_key, "data cache")
    _assert_bitexact(scale, want_scale, "scale cache")
    if with_folded:
        _assert_bitexact(folded, want_folded, "folded cache")
    if with_query:
        packed_sf, bf16_weights = outputs
        want_sf, want_bf16 = want_outputs
        assert packed_sf.stride() == (1, tokens * HEADS)
        _assert_bitexact(packed_sf, want_sf, "dense sf")
        _assert_bitexact(bf16_weights, want_bf16, "bf16 weights")
    else:
        assert outputs is None and want_outputs is None


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
def test_write_mxfp4_indexer_cache_dual_reference(accuracy_backend):
    implementation, _, device = accuracy_backend
    torch.manual_seed(5)
    tokens, rows, pages = 32, 64, 3
    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    slots = _make_slots(tokens, pages, rows, torch.int32, device)
    key, scale = _alloc_planes(pages, rows, device)
    folded = torch.full((pages, rows // 8, 1, 544), FILL, dtype=torch.uint8, device=device)
    check_dual_reference(
        _write_planes,
        (x, slots, key, scale, folded),
        implementation=implementation,
        backward=False,
    )


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
def test_padded_row_strides_are_honored(accuracy_backend):
    """Cache planes whose row stride is not 64/4 (dim1 padding) are written with the real stride."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(7)
    tokens, rows, pages = 32, 64, 3
    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    slots = _make_slots(tokens, pages, rows, torch.int32, device)
    _, query, _ = _make_query(tokens, device)

    key, scale = _alloc_planes(pages, rows, device, row_pad=2)
    folded = torch.full((pages, rows // 8, 1, 544), FILL, dtype=torch.uint8, device=device)
    assert key.stride(1) == 128 and scale.stride(1) == 8
    outputs = F.write_mxfp4_indexer_cache(
        x, slots, key, scale, dense_query=query, folded=folded, implementation=implementation
    )

    want_key, want_scale = _alloc_planes(pages, rows, device, row_pad=2)
    want_folded = torch.full_like(folded, FILL)
    want_outputs = F.write_mxfp4_indexer_cache(
        x, slots, want_key, want_scale, dense_query=query, folded=want_folded, implementation="torch"
    )

    _assert_bitexact(key, want_key, "data cache")
    _assert_bitexact(scale, want_scale, "scale cache")
    _assert_bitexact(folded, want_folded, "folded cache")
    _assert_bitexact(outputs[0], want_outputs[0], "dense sf")
    _assert_bitexact(outputs[1], want_outputs[1], "bf16 weights")


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
def test_int64_address_widening_beyond_int32(accuracy_backend):
    """A page stride pushing byte offsets past INT32_MAX (page 2 starts at 2**31) still writes."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(11)
    tokens, rows, pages = 5, 8, 3
    page_stride = 2**30  # page 2 starts at byte 2**31, beyond int32
    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    slots = torch.tensor(
        [[0, 0], [1, 3], [2, 7], [2, 0], [-1, 2]], dtype=torch.int64, device=device
    )

    key_buf = torch.empty(pages * page_stride + rows * 64, dtype=torch.uint8, device=device)
    key = key_buf.as_strided((pages, rows, 1, 64), (page_stride, 64, 64, 1))
    scale_buf = torch.empty(pages * page_stride + rows * 4, dtype=torch.uint8, device=device)
    scale = scale_buf.as_strided((pages, rows, 1, 4), (page_stride, 4, 4, 1))
    key.fill_(FILL)
    scale.fill_(FILL)

    F.write_mxfp4_indexer_cache(x, slots, key, scale, implementation=implementation)

    want_key_buf = torch.full_like(key_buf, FILL)
    want_scale_buf = torch.full_like(scale_buf, FILL)
    want_key = want_key_buf.as_strided(key.shape, key.stride())
    want_scale = want_scale_buf.as_strided(scale.shape, scale.stride())
    F.write_mxfp4_indexer_cache(x, slots, want_key, want_scale, implementation="torch")

    _assert_bitexact(key, want_key, "data cache")
    _assert_bitexact(scale, want_scale, "scale cache")
    # Confirm page 2 (offset > 2**31) really received a write instead of staying at FILL.
    assert (key[2] != FILL).any() and (scale[2] != FILL).any()


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
def test_all_slots_masked_still_formats_query(accuracy_backend):
    """Fully masked rows leave the cache planes alone but still format the query."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(3)
    tokens, rows, pages = 16, 32, 1
    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    slots = torch.full((tokens, 2), -1, dtype=torch.int32, device=device)
    sf_host, query, weights_host = _make_query(tokens, device)

    key, scale = _alloc_planes(pages, rows, device)
    outputs = F.write_mxfp4_indexer_cache(
        x, slots, key, scale, dense_query=query, implementation=implementation
    )

    assert torch.equal(key.cpu(), torch.full_like(key.cpu(), FILL))
    assert torch.equal(scale.cpu(), torch.full_like(scale.cpu(), FILL))
    want_sf, want_bf16 = _expected_dense(sf_host, weights_host)
    _assert_bitexact(outputs[0], want_sf, "dense sf")
    _assert_bitexact(outputs[1], want_bf16, "bf16 weights")


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
def test_zero_tokens_skips_launch(accuracy_backend):
    implementation, _, device = accuracy_backend
    rows, pages = 16, 1
    x = torch.empty(0, 128, dtype=torch.bfloat16, device=device)
    slots = torch.empty(0, 2, dtype=torch.int32, device=device)
    sf_host = torch.randint(0, 256, (0, HEADS, 4), dtype=torch.uint8)
    weights_host = torch.empty(0, HEADS, dtype=torch.float32)
    query = (sf_host.to(device), weights_host.to(device))

    key, scale = _alloc_planes(pages, rows, device)
    outputs = F.write_mxfp4_indexer_cache(
        x, slots, key, scale, dense_query=query, implementation=implementation
    )

    assert torch.equal(key.cpu(), torch.full_like(key.cpu(), FILL))
    assert torch.equal(scale.cpu(), torch.full_like(scale.cpu(), FILL))
    packed_sf, bf16_weights = outputs
    assert packed_sf.shape == (0, 2) and bf16_weights.shape == (0, HEADS)


# ---------------------------------------------------------------------------
# 3. dense_query layout branches: both legal layouts plus illegal-layout fallback
# ---------------------------------------------------------------------------


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
def test_dense_query_layout_2x2(accuracy_backend):
    implementation, _, device = accuracy_backend
    torch.manual_seed(21)
    tokens, rows, pages = 8, 16, 1
    sf_host = torch.randint(0, 256, (tokens, HEADS, 2, 2), dtype=torch.uint8)
    weights_host = torch.randn(tokens, HEADS, dtype=torch.float32)
    query = (sf_host.to(device), weights_host.to(device))

    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    slots = _make_slots(tokens, pages, rows, torch.int32, device)
    key, scale = _alloc_planes(pages, rows, device)
    outputs = F.write_mxfp4_indexer_cache(
        x, slots, key, scale, dense_query=query, implementation=implementation
    )

    want_key, want_scale = _alloc_planes(pages, rows, device)
    want_outputs = F.write_mxfp4_indexer_cache(
        x, slots, want_key, want_scale, dense_query=query, implementation="torch"
    )
    _assert_bitexact(key, want_key, "data cache")
    _assert_bitexact(scale, want_scale, "scale cache")
    want_sf, want_bf16 = _expected_dense(sf_host, weights_host)
    _assert_bitexact(outputs[0], want_sf, "dense sf")
    _assert_bitexact(outputs[1], want_bf16, "bf16 weights")
    _assert_bitexact(want_outputs[0], want_sf, "torch dense sf")
    _assert_bitexact(want_outputs[1], want_bf16, "torch bf16 weights")


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda sf, w, device: (sf, w[:, :16]), id="w_shape_16"),
        pytest.param(lambda sf, w, device: (sf, w.to(torch.float64)), id="w_dtype_fp64"),
        pytest.param(
            # Build the non-contiguous view on the device: a CPU->NPU copy would normalize it.
            lambda sf, w, device: (
                sf,
                torch.randn(w.shape[0], 64, dtype=torch.float32, device=device)[:, ::2],
            ),
            id="w_noncontiguous",
        ),
        pytest.param(lambda sf, w, device: (sf[..., :3], w), id="sf_shape_3"),
        pytest.param(lambda sf, w, device: (sf.to(torch.float32), w), id="sf_dtype_fp32"),
        pytest.param(
            lambda sf, w, device: (
                torch.randint(0, 256, (sf.numel() + 1,), dtype=torch.uint8, device=device)[1:].view(
                    *sf.shape
                ),
                w,
            ),
            id="sf_storage_misaligned",
        ),
    ],
)
def test_dense_query_invalid_layout_falls_back(accuracy_backend, mutate):
    """A dense_query that breaks the layout contract falls back to heads=0: None, cache still right."""
    implementation, _, device = accuracy_backend
    torch.manual_seed(22)
    tokens, rows, pages = 8, 16, 1
    sf_host = torch.randint(0, 256, (tokens, HEADS, 4), dtype=torch.uint8)
    weights_host = torch.randn(tokens, HEADS, dtype=torch.float32)
    sf_host2, weights_host2 = mutate(sf_host, weights_host, device)
    query = (sf_host2.to(device), weights_host2.to(device))

    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    slots = _make_slots(tokens, pages, rows, torch.int32, device)
    key, scale = _alloc_planes(pages, rows, device)
    outputs = F.write_mxfp4_indexer_cache(
        x, slots, key, scale, dense_query=query, implementation=implementation
    )

    assert outputs is None
    want_key, want_scale = _alloc_planes(pages, rows, device)
    F.write_mxfp4_indexer_cache(x, slots, want_key, want_scale, implementation="torch")
    _assert_bitexact(key, want_key, "data cache")
    _assert_bitexact(scale, want_scale, "scale cache")


# ---------------------------------------------------------------------------
# 4. Validation branches
# ---------------------------------------------------------------------------


def _valid_inputs(device, tokens=8, rows=16, pages=1):
    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    slots = _make_slots(tokens, pages, rows, torch.int32, device, mask_every=0)
    key, scale = _alloc_planes(pages, rows, device)
    return x, slots, key, scale


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "exc_builder, match",
    [
        pytest.param(lambda device: (torch.randn(128, device=device), None, None, None), "index K must be",
                     id="x_1d"),
        pytest.param(lambda device: (torch.randn(2, 4, 128, dtype=torch.bfloat16, device=device), None, None,
                                     None), "index K must be", id="x_3d"),
        pytest.param(lambda device: (torch.randn(4, 64, dtype=torch.bfloat16, device=device), None, None, None),
                     "index K must be", id="x_width_64"),
        pytest.param(lambda device: (None, torch.zeros(8, dtype=torch.int32, device=device), None, None),
                     "slots must be", id="slots_1d"),
        pytest.param(lambda device: (None, torch.zeros(8, 3, dtype=torch.int32, device=device), None, None),
                     "slots must be", id="slots_3col"),
        pytest.param(lambda device: (None, torch.zeros(8, 2, dtype=torch.int16, device=device), None, None),
                     "slots must be", id="slots_int16"),
        pytest.param(lambda device: (None, torch.zeros(8, 2, dtype=torch.float32, device=device), None, None),
                     "slots must be", id="slots_fp32"),
    ],
)
def test_input_validation_errors(accuracy_backend, exc_builder, match):
    _, _, device = accuracy_backend
    x, slots, key, scale = _valid_inputs(device)
    x2, slots2, _, _ = exc_builder(device)
    with pytest.raises(ValueError, match=match):
        F.write_mxfp4_indexer_cache(
            x2 if x2 is not None else x,
            slots2 if slots2 is not None else slots,
            key,
            scale,
        )


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "exc_builder, match",
    [
        pytest.param(lambda device: torch.full((1, 16, 64), FILL, dtype=torch.uint8, device=device),
                     "data cache must end in", id="data_cache_3d"),
        pytest.param(lambda device: torch.full((1, 16, 1, 32), FILL, dtype=torch.uint8, device=device),
                     "data cache must end in", id="data_cache_tail_32"),
        pytest.param(lambda device: torch.full((1, 16, 1, 64), FILL, dtype=torch.int8, device=device),
                     "must be uint8", id="data_cache_int8"),
        pytest.param(lambda device: torch.full((1, 16, 1, 5), FILL, dtype=torch.uint8, device=device),
                     "scale cache must end in", id="scale_cache_tail_5"),
        pytest.param(lambda device: torch.full((1, 16, 1, 4), FILL, dtype=torch.int16, device=device),
                     "must be uint8", id="scale_cache_int16"),
    ],
)
def test_cache_plane_validation_errors(accuracy_backend, exc_builder, match):
    _, _, device = accuracy_backend
    x, slots, key, scale = _valid_inputs(device)
    bad = exc_builder(device)
    if bad.shape[-1] in (64, 32):  # legal/illegal data-cache tail widths
        key = bad
    else:  # illegal scale-cache tail widths (4 is legal)
        scale = bad
    with pytest.raises(ValueError, match=match):
        F.write_mxfp4_indexer_cache(x, slots, key, scale)


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
def test_folded_validation_errors(accuracy_backend):
    _, _, device = accuracy_backend
    x, slots, key, scale = _valid_inputs(device, tokens=8, rows=16, pages=1)

    # Page size not divisible by eight (rows=12).
    key12, scale12 = _alloc_planes(1, 12, device)
    folded_bad_rows = torch.full((1, 1, 1, 544), FILL, dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="divisible by eight"):
        F.write_mxfp4_indexer_cache(
            torch.randn(8, 128, dtype=torch.bfloat16, device=device),
            _make_slots(8, 1, 12, torch.int32, device, mask_every=0),
            key12,
            scale12,
            folded=folded_bad_rows,
        )

    # Folded shape mismatch.
    folded_bad_shape = torch.full((1, 3, 1, 544), FILL, dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="folded index cache requires"):
        F.write_mxfp4_indexer_cache(x, slots, key, scale, folded=folded_bad_shape)

    # Folded last-dim stride != 1.
    wide = torch.full((1, 2, 1, 1088), FILL, dtype=torch.uint8, device=device)
    folded_strided = wide[..., ::2]
    assert folded_strided.shape == (1, 2, 1, 544) and folded_strided.stride(-1) == 2
    with pytest.raises(ValueError, match="folded index cache requires"):
        F.write_mxfp4_indexer_cache(x, slots, key, scale, folded=folded_strided)

    # Folded dtype / device mismatch.
    folded_bad_dtype = torch.full((1, 2, 1, 544), FILL, dtype=torch.int16, device=device)
    with pytest.raises(ValueError, match="folded index cache requires"):
        F.write_mxfp4_indexer_cache(x, slots, key, scale, folded=folded_bad_dtype)
    folded_bad_device = torch.full((1, 2, 1, 544), FILL, dtype=torch.uint8)
    with pytest.raises(ValueError, match="folded index cache requires"):
        F.write_mxfp4_indexer_cache(x, slots, key, scale, folded=folded_bad_device)


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.accuracy
def test_interface_is_frozen():
    write_sig = inspect.signature(F.write_mxfp4_indexer_cache)
    assert list(write_sig.parameters) == [
        "x",
        "slots",
        "data_cache",
        "scale_cache",
        "dense_query",
        "folded",
        "implementation",
    ]
    assert write_sig.parameters["dense_query"].kind is inspect.Parameter.KEYWORD_ONLY
    assert write_sig.parameters["folded"].kind is inspect.Parameter.KEYWORD_ONLY
    assert write_sig.parameters["implementation"].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
def test_write_mxfp4_indexer_cache_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu.a5"):
        pytest.skip("NPU Triton fake metadata")
    preload("write_mxfp4_indexer_cache", implementation="triton", target=target)
    namespace = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    tokens, rows, pages = 8, 16, 1
    x = torch.zeros((tokens, 128), dtype=torch.bfloat16, device=device)
    slots = torch.zeros((tokens, 2), dtype=torch.int32, device=device)
    key, scale = _alloc_planes(pages, rows, device)
    folded = torch.full((pages, rows // 8, 1, 544), FILL, dtype=torch.uint8, device=device)
    query_sf = torch.zeros((tokens * HEADS, 1), dtype=torch.int32, device=device)
    weights = torch.zeros((tokens, HEADS), dtype=torch.float32, device=device)
    dense_sf = torch.empty_strided(
        (tokens * HEADS, 2), (1, tokens * HEADS), dtype=torch.int16, device=device
    )
    bf16_weights = torch.empty((tokens, HEADS), dtype=torch.bfloat16, device=device)
    torch.library.opcheck(
        namespace.write_mxfp4_indexer_cache.default,
        (x, slots, key, scale, folded, query_sf, weights, dense_sf, bf16_weights, HEADS),
        test_utils=("test_schema", "test_faketensor"),
    )
