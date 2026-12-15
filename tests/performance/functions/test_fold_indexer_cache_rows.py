"""fold_indexer_cache_rows performance cases (production shapes, cold L2 via the harness).

Shape derivation (from the upstream call site):
  index page rows in MQA_PAGE_ROWS = (64, 128)
  page physical layout = dense K plane then dense E8M0 plane in one storage
  folded group = 8 rows x (64+4) B = 544 B
  prefill chunk <= max-num-batched-tokens: 1024 / 2048 / 4096 / 8192 / 16384
  decode tokens = num_seqs * (1 + num_speculative_tokens), next_n = 6

This kernel is a pure 68-byte gather/scatter, so size alone is a weak axis. The
extra axes are the three things that could change its cost:
  page_rows  64 vs 128     -> different page stride / group count
  paging     random vs sequential -> cache write locality (L2 hit rate)
  masked     graph padding rows (1/13) vs all valid

The gate cases are the pre-registered workdir set; the sub-15 us shapes
(768 / 1024 / 1518 tokens) stay in the dispatch-floor test.
"""

import pytest
import torch

from mojo_opset import functions

PAGES = 4096
FOLDED_GROUP_ROWS = 8
INDEX_KEY_BYTES = 64
INDEX_SCALE_BYTES = 4
FOLDED_ROW_BYTES = FOLDED_GROUP_ROWS * (INDEX_KEY_BYTES + INDEX_SCALE_BYTES)

# case id, tokens, page_rows, paging, masked, scope
CASES = [
    ("prefill-2048", 2048, 64, "random", True, "prefill"),
    ("prefill-4096", 4096, 64, "random", True, "prefill"),
    ("prefill-4096-rows128", 4096, 128, "random", True, "prefill"),
    ("prefill-4096-sequential", 4096, 64, "sequential", True, "prefill"),
    ("prefill-4096-allvalid", 4096, 64, "random", False, "prefill"),
    ("prefill-6144", 6144, 64, "random", True, "prefill"),
    ("prefill-8192", 8192, 64, "random", True, "prefill"),
    ("prefill-12288", 12288, 64, "random", True, "prefill"),
    ("prefill-16384", 16384, 64, "random", True, "prefill"),
    ("prefill-32768", 32768, 64, "random", True, "prefill"),
]

FLOOR_CASES = [
    ("decode-128seq-n6", 768, 64, "random", True, "decode"),
    ("prefill-1024", 1024, 64, "random", True, "prefill"),
    ("decode-253seq-n6", 1518, 64, "random", True, "decode"),
]


def _build(tokens, page_rows, paging, masked, device):
    torch.manual_seed(1234)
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
    folded = torch.zeros(
        (PAGES, page_rows // FOLDED_GROUP_ROWS, 1, FOLDED_ROW_BYTES),
        device=device,
        dtype=torch.uint8,
    )
    if paging == "random":
        slots = torch.stack(
            (
                torch.randint(0, PAGES, (tokens,), device=device),
                torch.randint(0, page_rows, (tokens,), device=device),
            ),
            dim=1,
        ).to(torch.int32)
    else:
        token = torch.arange(tokens, device=device, dtype=torch.int32)
        slots = torch.stack((token // page_rows % PAGES, token % page_rows), dim=1).to(torch.int32)
    if masked:
        slots[5::13] = -1
    return (key, scale), folded, slots


@pytest.mark.api("functions.fold_indexer_cache_rows")
@pytest.mark.parametrize(
    ("case_id", "tokens", "page_rows", "paging", "masked", "scope"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_fold_indexer_cache_rows(
    benchmark, perf_environment, case_id, tokens, page_rows, paging, masked, scope
):
    _, device, _, implementation = perf_environment

    def factory():
        cache, folded, slots = _build(tokens, page_rows, paging, masked, device)
        return lambda: functions.fold_indexer_cache_rows(
            cache, folded, slots, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="fold_indexer_cache_rows",
        case=case_id,
        tokens=tokens,
        page_rows=page_rows,
        paging=paging,
        masked=masked,
        pages=PAGES,
        scope=scope,
        dtype="uint8",
        phase="forward",
    )


@pytest.mark.api("functions.fold_indexer_cache_rows")
@pytest.mark.parametrize(
    ("case_id", "tokens", "page_rows", "paging", "masked", "scope"),
    FLOOR_CASES,
    ids=[case[0] for case in FLOOR_CASES],
)
def test_fold_indexer_cache_rows_dispatch_floor(
    benchmark, perf_environment, case_id, tokens, page_rows, paging, masked, scope
):
    """Launch-floor evidence for small batches; not part of the throughput gate."""
    _, device, _, implementation = perf_environment

    def factory():
        cache, folded, slots = _build(tokens, page_rows, paging, masked, device)
        return lambda: functions.fold_indexer_cache_rows(
            cache, folded, slots, implementation=implementation
        )

    benchmark(
        factory=factory,
        op="fold_indexer_cache_rows",
        case=case_id,
        tokens=tokens,
        page_rows=page_rows,
        paging=paging,
        masked=masked,
        pages=PAGES,
        scope=scope,
        dtype="uint8",
        phase="forward",
    )
