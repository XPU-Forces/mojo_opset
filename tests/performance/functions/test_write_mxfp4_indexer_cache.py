"""write_mxfp4_indexer_cache performance cases (production shapes, cold L2 via the harness).

Shape derivation (from the upstream call site):
  index K row = 64 B MXFP4 + 4 B E8M0, 16 tokens per program
  index page rows in MQA_PAGE_ROWS = (64, 128)
  page physical layout = dense K plane then dense E8M0 plane in one storage
  folded group = 8 rows x (64+4) B = 544 B
  dense query = (sf [T,32,4] uint8, weight [T,32] fp32)
  prefill chunk <= max-num-batched-tokens: 1024 / 2048 / 4096 / 8192
  decode tokens = num_seqs * (1 + num_speculative_tokens), next_n = 6

Case axes cover the kernel's branch structure, not just a size ladder:
  folded on/off   -> fused folded write vs the two-pass fallback
  dense on/off    -> dense query formatting vs plain cache write
  decode/prefill  -> grid size and cache write locality

The gate cases are the pre-registered workdir set; the small decode shapes
(96-384 tokens) stay in the dispatch-floor test because they measure launch
overhead rather than kernel throughput.
"""

import pytest
import torch

from mojo_opset import functions

WIDTH = 128
HEADS = 32
PAGES = 4096  # 131072-token model length / 64 rows, several seqs resident
FOLDED_GROUP_ROWS = 8
INDEX_KEY_BYTES = 64
INDEX_SCALE_BYTES = 4
FOLDED_ROW_BYTES = FOLDED_GROUP_ROWS * (INDEX_KEY_BYTES + INDEX_SCALE_BYTES)

# case id, tokens, folded, dense_query, page_rows, scope
CASES = [
    ("decode-128seq-n6-folded", 768, True, False, 64, "decode"),
    ("decode-128seq-n6-folded-dense", 768, True, True, 64, "decode"),
    ("decode-253seq-n6-plain", 1518, False, False, 64, "decode"),
    ("prefill-1024-folded-dense", 1024, True, True, 64, "prefill"),
    ("prefill-2048-folded-dense", 2048, True, True, 64, "prefill"),
    ("prefill-3072-folded-dense", 3072, True, True, 64, "prefill"),
    ("prefill-4096-folded", 4096, True, False, 64, "prefill"),
    ("prefill-4096-folded-dense", 4096, True, True, 64, "prefill"),
    ("prefill-6144-folded-dense", 6144, True, True, 64, "prefill"),
    ("prefill-8192-folded-dense", 8192, True, True, 64, "prefill"),
]

FLOOR_CASES = [
    ("decode-16seq-n6-plain", 96, False, False, 64, "decode"),
    ("decode-32seq-n6-folded", 192, True, False, 64, "decode"),
    ("decode-64seq-n6-folded-dense", 384, True, True, 64, "decode"),
]


def _planes(page_rows, device):
    """Dense K plane followed by dense E8M0 plane per page (indexer page_view)."""
    row_bytes = INDEX_KEY_BYTES + INDEX_SCALE_BYTES
    page_stride = page_rows * row_bytes
    storage = torch.zeros(PAGES * page_stride, device=device, dtype=torch.uint8)
    key = storage.as_strided(
        (PAGES, page_rows, 1, INDEX_KEY_BYTES),
        (page_stride, INDEX_KEY_BYTES, INDEX_KEY_BYTES, 1),
    )
    scale = storage.as_strided(
        (PAGES, page_rows, 1, INDEX_SCALE_BYTES),
        (page_stride, INDEX_SCALE_BYTES, INDEX_SCALE_BYTES, 1),
        page_rows * INDEX_KEY_BYTES,
    )
    return key, scale


def _build(tokens, folded, dense_query, page_rows, device):
    torch.manual_seed(1234)
    x = torch.randn(tokens, WIDTH, device=device, dtype=torch.bfloat16)
    # Random paging over the whole cache; ~1/13 rows are graph padding.
    slots = torch.stack(
        (
            torch.randint(0, PAGES, (tokens,), device=device),
            torch.randint(0, page_rows, (tokens,), device=device),
        ),
        dim=1,
    ).to(torch.int32)
    slots[5::13] = -1
    key, scale = _planes(page_rows, device)
    folded_plane = None
    if folded:
        folded_plane = torch.zeros(
            (PAGES, page_rows // FOLDED_GROUP_ROWS, 1, FOLDED_ROW_BYTES),
            device=device,
            dtype=torch.uint8,
        )
    query = None
    if dense_query:
        query = (
            torch.randint(0, 256, (tokens, HEADS, 4), device=device, dtype=torch.uint8),
            torch.randn(tokens, HEADS, device=device, dtype=torch.float32),
        )
    return x, slots, key, scale, folded_plane, query


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.parametrize(
    ("case_id", "tokens", "folded", "dense_query", "page_rows", "scope"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_write_mxfp4_indexer_cache(
    benchmark, perf_environment, case_id, tokens, folded, dense_query, page_rows, scope
):
    _, device, _, implementation = perf_environment

    def factory():
        x, slots, key, scale, folded_plane, query = _build(tokens, folded, dense_query, page_rows, device)
        return lambda: functions.write_mxfp4_indexer_cache(
            x,
            slots,
            key,
            scale,
            dense_query=query,
            folded=folded_plane,
            implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="write_mxfp4_indexer_cache",
        case=case_id,
        tokens=tokens,
        folded=folded,
        dense_query=dense_query,
        page_rows=page_rows,
        pages=PAGES,
        scope=scope,
        dtype="uint8",
        phase="forward",
    )


@pytest.mark.api("functions.write_mxfp4_indexer_cache")
@pytest.mark.parametrize(
    ("case_id", "tokens", "folded", "dense_query", "page_rows", "scope"),
    FLOOR_CASES,
    ids=[case[0] for case in FLOOR_CASES],
)
def test_write_mxfp4_indexer_cache_dispatch_floor(
    benchmark, perf_environment, case_id, tokens, folded, dense_query, page_rows, scope
):
    """Launch-floor evidence for small decode batches; not part of the throughput gate."""
    _, device, _, implementation = perf_environment

    def factory():
        x, slots, key, scale, folded_plane, query = _build(tokens, folded, dense_query, page_rows, device)
        return lambda: functions.write_mxfp4_indexer_cache(
            x,
            slots,
            key,
            scale,
            dense_query=query,
            folded=folded_plane,
            implementation=implementation,
        )

    benchmark(
        factory=factory,
        op="write_mxfp4_indexer_cache",
        case=case_id,
        tokens=tokens,
        folded=folded,
        dense_query=dense_query,
        page_rows=page_rows,
        pages=PAGES,
        scope=scope,
        dtype="uint8",
        phase="forward",
    )
