"""Tests for functions.rope_quant_insert.

The records are byte layouts (FP8 values, UE8M0 scale bytes, BF16 tail), so the record
cases compare the whole backing buffer byte-exactly against the torch reference; the same
full-buffer comparison covers untouched slots, non-group-tail tokens and the region past
``num_tokens``. The standard's dual-reference checks run on the decoded records
(``test_rope_quant_insert_dual_reference``).
"""

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from mojo_opset.kernels.torch.rope_quant_insert import rope_quant_insert_fwd
from tests._checks import assert_bitwise_equal
from tests._checks import assert_close
from tests._checks import assert_dual_close
from tests._compile import compile_fullgraph

FP8_MAX = 448.0
E8M0_MIN = 1e-4
VARIANTS = ["fp8", "mxfp8", "plain_bf16", "plain_fp8"]


def _rotate_tail(latent_rows, cs_rows):
    row = latent_rows.float()
    cos, sin = cs_rows[:, :32], cs_rows[:, 32:]
    even, odd = row[:, 448::2], row[:, 449::2]
    out = torch.empty_like(row[:, 448:])
    out[:, 0::2] = even * cos - odd * sin
    out[:, 1::2] = odd * cos + even * sin
    return out


def _ue8m0(x, block):
    tiles = x.reshape(*x.shape[:-1], x.shape[-1] // block, block)
    amax = tiles.abs().amax(-1).clamp(min=E8M0_MIN)
    exponent = torch.ceil(torch.log2(amax * (1.0 / FP8_MAX)))
    q = (tiles * torch.exp2(-exponent)[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    enc = (exponent + 127.0).clamp(0.0, 255.0).to(torch.uint8)
    return q.view(torch.uint8).reshape(*x.shape[:-1], x.shape[-1]), enc


def _oracle_backing(backing, variant, latent, positions, cos_sin, slots, compress_ratio, fp8_scale):
    expected = backing.clone()
    boundary = (slots >= 0) & ((positions + 1) % compress_ratio == 0)
    index = torch.nonzero(boundary).flatten()
    if index.numel() == 0:
        return expected
    block = 64
    record = {"fp8": 584, "mxfp8": 528}.get(variant, 512)
    slot = slots[index]
    page, row = (slot // block).long(), (slot % block).long()
    position = positions[index]
    cs_rows = cos_sin[position // compress_ratio * compress_ratio].float()
    rotated = _rotate_tail(latent[index], cs_rows)

    if variant == "fp8":
        q, enc = _ue8m0(latent[index].float()[:, :448], 64)
        q_off = (row * 576)[:, None] + torch.arange(448)
        expected[page[:, None], q_off] = q
        r_off = (row * 576 + 448)[:, None] + torch.arange(128)
        expected[page[:, None], r_off] = rotated.to(torch.bfloat16).view(torch.uint8)
        enc8 = torch.zeros((index.numel(), 8), dtype=torch.uint8)
        enc8[:, :7] = enc
        s_off = (block * 576 + row * 8)[:, None] + torch.arange(8)
        expected[page[:, None], s_off] = enc8
    elif variant == "mxfp8":
        full = torch.cat((latent[index].float()[:, :448], rotated), dim=-1)
        q, enc = _ue8m0(full, 32)
        v_off = (row * 528)[:, None] + torch.arange(512)
        expected[page[:, None], v_off] = q
        sc_off = (row * 528 + 512)[:, None] + torch.arange(16)
        expected[page[:, None], sc_off] = enc
    else:
        values = torch.cat((latent[index, :448], rotated.to(torch.bfloat16)), dim=-1)
        if variant == "plain_fp8":
            values = (values.float() * (1.0 / float(fp8_scale))).clamp(-FP8_MAX, FP8_MAX).to(
                torch.float8_e4m3fn
            )
        off = (row * record)[:, None] + torch.arange(record)
        expected[page[:, None], off] = values
    return expected


def _make_case(variant, num_tokens, compress_ratio, block=64, page_pad=0, seed=0,
                max_pos=512, contiguous_slots=False, phase=0):
    torch.manual_seed(seed)
    if contiguous_slots:
        # positions are the request's own token positions: the cos/sin table must span them.
        max_pos = max(max_pos, num_tokens)
    latent = torch.randn(num_tokens + 5, 512, dtype=torch.bfloat16)  # extra rows must not be read
    positions = torch.randint(0, max_pos, (num_tokens,), dtype=torch.int64)
    positions[0::3] = (positions[0::3] // compress_ratio) * compress_ratio
    positions[1::3] = (positions[1::3] // compress_ratio) * compress_ratio + compress_ratio - 1
    angles = torch.randn(max_pos, 32)
    cos_sin = torch.cat((angles.cos(), angles.sin()), -1)

    nslots = max(num_tokens, 1) * 2 + block
    num_blocks = (nslots + block - 1) // block
    if contiguous_slots:
        # Production prefill: consecutive tails on consecutive slots/positions; phase starts mid-page.
        slots = torch.arange(num_tokens, dtype=torch.int64) + phase
        positions = torch.arange(num_tokens, dtype=torch.int64)
    else:
        slots = torch.randperm(num_blocks * block)[:num_tokens].to(torch.int64)
        slots[::7] = -1

    prev = torch.cat((torch.tensor([-2], dtype=slots.dtype), slots[:-1]))
    prev_pos = torch.cat((torch.tensor([-2]), positions[:-1]))
    slot_contig = ((slots >= 0) & (slots == prev + 1) & (positions == prev_pos + 1)
                 & ((positions + 1) % compress_ratio == 0)).to(torch.uint8)

    if variant in ("fp8", "mxfp8"):
        record = 584 if variant == "fp8" else 528
        page_elems = ((block * record + 511) // 512) * 512 + page_pad
        backing = torch.randint(0, 256, (num_blocks, page_elems), dtype=torch.uint8)
        fp8_scale = None
    else:
        page_elems = block * 512 + page_pad
        dtype = torch.bfloat16 if variant == "plain_bf16" else torch.float8_e4m3fn
        backing = (
            torch.randint(0, 256, (num_blocks * page_elems * dtype.itemsize,), dtype=torch.uint8)
            .view(dtype)
            .view(num_blocks, page_elems)
        )
        fp8_scale = torch.tensor([0.7], dtype=torch.float32)
    return dict(
        variant=variant,
        latent=latent[:num_tokens],
        positions=positions,
        cos_sin=cos_sin,
        backing=backing,
        num_blocks=num_blocks,
        block=block,
        page_elems=page_elems,
        slots=slots,
        compress_ratio=compress_ratio,
        fp8_scale=fp8_scale,
        slot_contig=slot_contig,
        num_tokens=num_tokens,
    )


def _scatter_slots(case, start, stop):
    slots = case["slots"].clone()
    slots[start:stop] = slots[start:stop][torch.randperm(stop - start)]
    case["slots"] = slots
    prev = torch.cat((torch.tensor([-2], dtype=slots.dtype), slots[:-1]))
    prev_pos = torch.cat((torch.tensor([-2]), case["positions"][:-1]))
    case["slot_contig"] = ((slots >= 0) & (slots == prev + 1) & (case["positions"] == prev_pos + 1)).to(torch.uint8)


def _cache_view(backing, case):
    record = {"fp8": 584, "mxfp8": 528}.get(case["variant"], 512)
    return backing.as_strided(
        (case["num_blocks"], case["block"], record),
        (case["page_elems"], record, 1),
    )


def _run(implementation, case, device):
    actual_backing = case["backing"].clone().to(device)
    expected_backing = case["backing"].clone().to(device)
    kwargs = dict(
        latent=case["latent"].to(device),
        positions=case["positions"].to(device),
        cos_sin_cache=case["cos_sin"].to(device),
        slot_mapping=case["slots"].to(device),
        compress_ratio=case["compress_ratio"],
    )
    fp8_scale = None if case["fp8_scale"] is None else case["fp8_scale"].to(device)
    slot_contig = None if case["slot_contig"] is None else case["slot_contig"].to(device)
    F.rope_quant_insert(
        **kwargs,
        kv_cache=_cache_view(actual_backing, case),
        fp8_scale=fp8_scale,
        slot_contig=slot_contig,
        implementation=implementation,
    )
    F.rope_quant_insert(
        **kwargs,
        kv_cache=_cache_view(expected_backing, case),
        fp8_scale=fp8_scale,
        implementation="torch",
    )
    assert torch.equal(
        actual_backing.view(torch.uint8), expected_backing.view(torch.uint8)
    ), f"backing mismatch: {case['variant']} T={case['num_tokens']}"
    return actual_backing


def _skip_variant(target, variant):
    if target.startswith("npu.a2") and variant != "plain_bf16":
        pytest.skip("910B (A2) has no FP8: only the plain bf16 record is supported")


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "variant,num_tokens,compress_ratio",
    [
        ("fp8", 256, 2),
        ("fp8", 2048, 2),
        ("fp8", 4096, 1),
        # Non-8-aligned token counts exercise the masked tail of the RPP unroll and the partial-group fallback.
        ("fp8", 255, 2),
        ("fp8", 1023, 2),
        ("mxfp8", 256, 2),
        ("mxfp8", 2048, 2),
        ("mxfp8", 1023, 2),
        ("plain_bf16", 96, 2),
        ("plain_bf16", 2048, 1),
        ("plain_bf16", 255, 2),
        ("plain_fp8", 96, 2),
        ("plain_fp8", 255, 2),
    ],
    ids=lambda value: str(value),
)
def test_rope_quant_insert_variants(accuracy_backend, variant, num_tokens, compress_ratio):
    implementation, target, device = accuracy_backend
    _skip_variant(target, variant)
    case = _make_case(variant, num_tokens, compress_ratio, seed=num_tokens)
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("block", [1, 8, 32, 128])
@pytest.mark.parametrize("page_pad", [0, 512])
@pytest.mark.parametrize("variant", ["fp8", "plain_bf16"])
def test_rope_quant_insert_page_geometry(accuracy_backend, variant, block, page_pad):
    implementation, target, device = accuracy_backend
    _skip_variant(target, variant)
    case = _make_case(variant, 96, 2, block=block, page_pad=page_pad, seed=block)
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("variant", ["plain_bf16", "plain_fp8"])
@pytest.mark.parametrize("tokens", [256, 4096])
def test_rope_quant_insert_contiguous_group(accuracy_backend, variant, tokens):
    implementation, target, device = accuracy_backend
    _skip_variant(target, variant)
    case = _make_case(variant, tokens, 1, seed=tokens, contiguous_slots=True)
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("variant", ["fp8", "mxfp8", "plain_bf16"])
@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("page_pad", [0, 512])
@pytest.mark.parametrize("phase", [1, 5, 7])
def test_rope_quant_insert_contiguous_run_across_pages(accuracy_backend, variant, block, page_pad, phase):
    implementation, target, device = accuracy_backend
    _skip_variant(target, variant)
    case = _make_case(variant, 1024, 1, block=block, page_pad=page_pad, seed=block + phase,
                      contiguous_slots=True, phase=phase)
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens", [1000, 1017])
def test_rope_quant_insert_contiguous_run_partial_group_row(accuracy_backend, num_tokens):
    implementation, target, device = accuracy_backend
    _skip_variant(target, "fp8")
    case = _make_case("fp8", num_tokens, 1, seed=num_tokens, contiguous_slots=True, phase=5)
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("contig_dtype", [None, torch.uint8, torch.int32, torch.int64],
                         ids=["none", "uint8", "int32", "int64"])
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_rope_quant_insert_index_dtypes(accuracy_backend, variant, pos_dtype, contig_dtype):
    """Mid-page run with its middle scattered: 2D path, page-straddling groups and per-token path all run."""
    implementation, target, device = accuracy_backend
    _skip_variant(target, variant)
    case = _make_case(variant, 256, 1, page_pad=512, seed=43, contiguous_slots=True, phase=5)
    _scatter_slots(case, 64, 128)
    case["positions"] = case["positions"].to(pos_dtype)
    case["slot_contig"] = None if contig_dtype is None else case["slot_contig"].to(contig_dtype)
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("variant", ["fp8", "mxfp8", "plain_bf16", "plain_fp8"])
def test_rope_quant_insert_slot_contig_fast_path(accuracy_backend, variant):
    implementation, target, device = accuracy_backend
    _skip_variant(target, variant)
    case = _make_case(variant, 512, 1, seed=31, contiguous_slots=True)
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
def test_rope_quant_insert_slot_contig_mixed(accuracy_backend):
    implementation, target, device = accuracy_backend
    _skip_variant(target, "mxfp8")
    case = _make_case("mxfp8", 512, 1, seed=37, contiguous_slots=True)
    slots = case["slots"].clone()
    slots[64:128] = slots[64:128][torch.randperm(64)]
    case["slots"] = slots
    prev = torch.cat((torch.tensor([-2], dtype=slots.dtype), slots[:-1]))
    prev_pos = torch.cat((torch.tensor([-2]), case["positions"][:-1]))
    case["slot_contig"] = ((slots >= 0) & (slots == prev + 1)
                         & (case["positions"] == prev_pos + 1)).to(torch.uint8)
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("scatter_from", [10, 12, 15])
def test_rope_quant_insert_short_run_at_group_head(accuracy_backend, scatter_from):
    implementation, target, device = accuracy_backend
    _skip_variant(target, "mxfp8")
    case = _make_case("mxfp8", 32, 1, seed=53, contiguous_slots=True)
    slots = case["slots"].clone()
    slots[scatter_from:] = slots[scatter_from:][torch.randperm(32 - scatter_from)]
    case["slots"] = slots
    prev = torch.cat((torch.tensor([-2], dtype=slots.dtype), slots[:-1]))
    prev_pos = torch.cat((torch.tensor([-2]), case["positions"][:-1]))
    case["slot_contig"] = ((slots >= 0) & (slots == prev + 1)
                           & (case["positions"] == prev_pos + 1)).to(torch.uint8)
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
def test_rope_quant_insert_slot_contig_input_validation(accuracy_backend):
    _, _, device = accuracy_backend
    case = _make_case("mxfp8", 32, 1, seed=41)
    kw = dict(
        latent=case["latent"].to(device),
        positions=case["positions"].to(device),
        cos_sin_cache=case["cos_sin"].to(device),
        kv_cache=_cache_view(case["backing"].to(device), case),
        slot_mapping=case["slots"].to(device),
        compress_ratio=1,
    )
    import pytest as _pytest
    with _pytest.raises(ValueError):
        F.rope_quant_insert(**kw, slot_contig=torch.zeros(32, dtype=torch.float32, device=device))
    with _pytest.raises(ValueError):
        F.rope_quant_insert(**kw, slot_contig=torch.zeros(16, dtype=torch.uint8, device=device))


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
def test_rope_quant_insert_semantics(accuracy_backend):
    """Non-tail tokens and PAD slots leave their physical row untouched."""
    implementation, target, device = accuracy_backend
    _skip_variant(target, "plain_bf16")
    case = _make_case("plain_bf16", 33, 2, block=8, page_pad=256, seed=7)
    before = case["backing"].clone().view(torch.uint8)
    after = _run(implementation, case, device).cpu().view(torch.uint8)
    block = case["block"]
    row_bytes = 512 * 2  # bf16 record
    skipped = 0
    for t in range(case["num_tokens"]):
        slot = int(case["slots"][t])
        position = int(case["positions"][t])
        if slot < 0:
            skipped += 1
            continue
        if (position + 1) % 2 == 0:
            continue
        skipped += 1
        page, row = slot // block, slot % block
        assert torch.equal(
            after[page, row * row_bytes : (row + 1) * row_bytes],
            before[page, row * row_bytes : (row + 1) * row_bytes],
        ), f"non-tail token {t} modified its slot"
    assert skipped > 0


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
def test_rope_quant_insert_empty_batch(accuracy_backend):
    implementation, target, device = accuracy_backend
    _skip_variant(target, "plain_bf16")
    case = _make_case("plain_bf16", 0, 2, seed=11)
    before = case["backing"].clone()
    kwargs = dict(
        latent=case["latent"].to(device),
        positions=case["positions"].to(device),
        cos_sin_cache=case["cos_sin"].to(device),
        slot_mapping=case["slots"].to(device),
        compress_ratio=2,
    )
    backing = case["backing"].clone().to(device)
    F.rope_quant_insert(
        **kwargs, kv_cache=_cache_view(backing, case), implementation=implementation
    )
    assert torch.equal(backing.cpu().view(torch.uint8), before.view(torch.uint8))


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
def test_rope_quant_insert_special_values(accuracy_backend):
    implementation, target, device = accuracy_backend
    _skip_variant(target, "plain_bf16")
    case = _make_case("plain_bf16", 16, 2, seed=13)
    latent = case["latent"].clone()
    latent[0, 0] = float("nan")
    latent[1, 448] = float("nan")
    latent[2, 511] = float("inf")
    latent[3, 5] = float("-inf")
    case["latent"] = latent
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.bitwise
def test_rope_quant_insert_idempotent(accuracy_backend):
    implementation, target, device = accuracy_backend
    _skip_variant(target, "fp8")
    case = _make_case("fp8", 256, 2, seed=17)
    first = _run(implementation, case, device)
    second = first.clone()
    F.rope_quant_insert(
        latent=case["latent"].to(device),
        positions=case["positions"].to(device),
        cos_sin_cache=case["cos_sin"].to(device),
        kv_cache=_cache_view(second, case),
        slot_mapping=case["slots"].to(device),
        compress_ratio=2,
        implementation=implementation,
    )
    assert_bitwise_equal(first, second)


@pytest.mark.api("functions.rope_quant_insert")
def test_rope_quant_insert_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith(("npu.a2", "npu.a5")):
        pytest.skip("NPU Triton fake metadata")
    preload("rope_quant_insert", implementation="triton", target=target)
    namespace = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    case = _make_case("plain_bf16", 8, 2, seed=19)
    backing = case["backing"].clone().to(device)
    torch.library.opcheck(
        namespace.rope_quant_insert_fwd.default,
        (
            case["latent"].to(device),
            case["positions"].to(device),
            case["cos_sin"].to(device),
            _cache_view(backing, case),
            case["slots"].to(device),
            2,
            None,
            case["slot_contig"].to(device),
        ),
        test_utils=("test_schema", "test_faketensor"),
    )


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_rope_quant_insert_compiled(accuracy_backend, backend):
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU Triton compile contract")
    implementation = implementation or "triton"
    preload("rope_quant_insert", implementation=implementation)
    case = _make_case("plain_bf16", 64, 2, seed=23)
    backing = case["backing"].clone().to(device)
    latent = case["latent"].to(device)
    positions = case["positions"].to(device)
    cos_sin = case["cos_sin"].to(device)
    slots = case["slots"].to(device)

    def run(cache, latent, positions, cos_sin, slots):
        F.rope_quant_insert(
            latent,
            positions,
            cos_sin,
            cache,
            slots,
            2,
            implementation=implementation,
        )
        return (cache,)

    try:
        eager_backing = backing.clone()
        (eager,) = run(_cache_view(eager_backing, case), latent, positions, cos_sin, slots)
        compiled_backing = backing.clone()
        (actual,) = compile_fullgraph(run, backend=backend)(
            _cache_view(compiled_backing, case), latent, positions, cos_sin, slots
        )
        assert torch.equal(
            compiled_backing.view(torch.uint8), eager_backing.view(torch.uint8)
        )
    finally:
        torch._dynamo.reset()


@pytest.mark.reference
@pytest.mark.parametrize("variant", VARIANTS)
def test_reference_matches_oracle(variant):
    case = _make_case(variant, 64, 2, seed=29)
    backing = case["backing"].clone()
    F.rope_quant_insert(
        latent=case["latent"],
        positions=case["positions"],
        cos_sin_cache=case["cos_sin"],
        kv_cache=_cache_view(backing, case),
        slot_mapping=case["slots"],
        compress_ratio=2,
        fp8_scale=case["fp8_scale"],
        implementation="torch",
    )
    expected = _oracle_backing(
        case["backing"],
        variant,
        case["latent"],
        case["positions"],
        case["cos_sin"],
        case["slots"],
        2,
        case["fp8_scale"],
    )
    assert torch.equal(backing.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
def test_rope_quant_insert_rejects_strided_record_rows(accuracy_backend):
    implementation, target, device = accuracy_backend
    case = _make_case("fp8", 96, 2, seed=43)
    backing = case["backing"].clone().to(device)
    bad = backing.as_strided(
        (case["num_blocks"], case["block"], 584), (case["page_elems"], 576, 1)
    )
    with pytest.raises(ValueError, match="one record per row"):
        F.rope_quant_insert(
            latent=case["latent"].to(device),
            positions=case["positions"].to(device),
            cos_sin_cache=case["cos_sin"].to(device),
            kv_cache=bad,
            slot_mapping=case["slots"].to(device),
            compress_ratio=case["compress_ratio"],
            implementation=implementation,
        )


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
def test_rope_quant_insert_rejects_strided_cos_sin(accuracy_backend):
    implementation, target, device = accuracy_backend
    case = _make_case("fp8", 96, 2, seed=43)
    wide = torch.randn(case["cos_sin"].shape[0], 128, dtype=torch.float32, device=device)
    cos_sin = wide[:, ::2]
    assert cos_sin.shape[-1] == 64 and cos_sin.stride(-1) == 2
    with pytest.raises(ValueError, match="cos_sin_cache"):
        F.rope_quant_insert(
            latent=case["latent"].to(device),
            positions=case["positions"].to(device),
            cos_sin_cache=cos_sin,
            kv_cache=_cache_view(case["backing"].to(device), case),
            slot_mapping=case["slots"].to(device),
            compress_ratio=case["compress_ratio"],
            implementation=implementation,
        )


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("variant", ["fp8", "mxfp8", "plain_bf16"])
def test_rope_quant_insert_strided_slot_contig(accuracy_backend, variant):
    implementation, target, device = accuracy_backend
    _skip_variant(target, variant)
    case = _make_case(variant, 256, 1, seed=41, contiguous_slots=True)
    _scatter_slots(case, 64, 128)
    flags = case["slot_contig"].to(device)
    base = torch.ones(flags.numel() * 2, dtype=torch.uint8, device=device)
    base[1::2] = flags
    view = base[1::2]
    assert view.stride(0) == 2 and view.data_ptr() == base.data_ptr() + 1
    case["slot_contig"] = view
    _run(implementation, case, device)


def _fp8_code_order(tensor):
    """Monotonic integer per FP8 codeword (E4M3/E5M2 are sign-magnitude)."""
    code = tensor.cpu().view(torch.uint8).to(torch.int32)
    return torch.where(code >= 0x80, 0x80 - code, code)


def _dual_written_rows(case):
    valid = (case["slots"] >= 0) & ((case["positions"] + 1) % case["compress_ratio"] == 0)
    index = valid.nonzero().flatten()
    assert index.numel() > 0, "case writes no rows"
    return (case["slots"][index] // case["block"]).long(), (case["slots"][index] % case["block"]).long()


def _dual_flat(backing):
    return backing.contiguous().view(torch.uint8).reshape(-1)


def _dual_decode_584(flat, case, page, row):
    """Decode 584-byte rows per the kernel's layout: 448 FP8 codewords at
    ``row * 576``, the BF16 RoPE tail behind them, and 7 UE8M0 scale bytes at
    ``block * 576 + row * 8`` of the page."""
    base = page * case["page_elems"] + row * 576
    codes = flat[base[:, None] + torch.arange(448)]
    tail = flat[base[:, None] + 448 + torch.arange(128)]
    scale_base = page * case["page_elems"] + case["block"] * 576 + row * 8
    scale_bytes = flat[scale_base[:, None] + torch.arange(8)][:, :7]
    values = codes.contiguous().view(torch.float8_e4m3fn).float()
    scale = torch.exp2(scale_bytes.float() - 127.0)
    dequant = values * scale.repeat_interleave(64, dim=1)
    tail_values = tail.contiguous().view(torch.bfloat16)
    return codes, scale_bytes, dequant, tail_values


def _dual_decode_528(flat, case, page, row):
    """Decode 528-byte rows: 512 FP8 codewords, then 16 UE8M0 scale bytes, one per 32-dim block."""
    base = page * case["page_elems"] + row * 528
    codes = flat[base[:, None] + torch.arange(512)]
    scale_bytes = flat[base[:, None] + 512 + torch.arange(16)]
    values = codes.contiguous().view(torch.float8_e4m3fn).float()
    scale = torch.exp2(scale_bytes.float() - 127.0)
    dequant = values * scale.repeat_interleave(32, dim=1)
    return codes, scale_bytes, dequant


def _dual_decode_plain(flat, case, page, row):
    """Decode the written rows of a plain [pages, block, 512] record (bytes)."""
    es = 2 if case["variant"] == "plain_bf16" else 1
    base = page * case["page_elems"] * es + row * 512 * es
    return flat[base[:, None] + torch.arange(512 * es)]


def _dual_assert_untouched(label, after, case, page, row):
    """Rows - and the 584-byte record's scale bytes - that no token selected keep the original bytes."""
    es = 2 if case["variant"] == "plain_bf16" else 1
    after_flat, before_flat = _dual_flat(after), _dual_flat(case["backing"])
    written = page * case["block"] + row
    keep = torch.ones(case["num_blocks"] * case["block"], dtype=torch.bool)
    keep[written] = False
    keep = keep.nonzero().flatten()
    keep_page, keep_row = (keep // case["block"]).long(), (keep % case["block"]).long()
    page_base = keep_page * case["page_elems"] * es
    if case["variant"] == "fp8":
        spans = (
            (page_base + keep_row * 576 * es, 576 * es),
            (page_base + case["block"] * 576 * es + keep_row * 8, 8),
        )
    elif case["variant"] == "mxfp8":
        spans = ((page_base + keep_row * 528 * es, 528 * es),)
    else:
        spans = ((page_base + keep_row * 512 * es, 512 * es),)
    for offset, width in spans:
        index = offset[:, None] + torch.arange(width)
        assert torch.equal(after_flat[index], before_flat[index]), (
            f"{label}: rows that no token selected were modified"
        )


def _dual_assert_ue8m0_scale(y_scale, b_scale, g_scale):
    """UE8M0 scale bytes: exact against the same-precision baseline; against the FP32 golden the
    exponent may differ by one on a power-of-two amax boundary (each chain ceil(log2) on opposite
    sides and quantises its codewords against its own exponent, so the dequantised values match)."""
    assert_close(y_scale, b_scale, name="scale_bytes", rtol=0, atol=0)
    drift = (y_scale.float() - g_scale.float()).abs()
    assert int(drift.max()) <= 1, (
        f"scale_exponent: candidate exponent diverges from the FP32 golden by "
        f"{int(drift.max())} > 1 on {int((drift > 1).sum())}/{drift.numel()} groups"
    )


def _dual_run(implementation, case, device, pass_slot_contig):
    """The standard's three references on separate caches: candidate on the accelerator,
    baseline = torch kernel on CPU at the input dtype, golden = same with the latent upcast
    to FP32 (called directly, the entry rejects FP32 latents). Caches keep the storage dtype."""
    slot_contig = case["slot_contig"] if pass_slot_contig else None
    device_kwargs = dict(
        positions=case["positions"].to(device),
        cos_sin_cache=case["cos_sin"].to(device),
        slot_mapping=case["slots"].to(device),
        compress_ratio=case["compress_ratio"],
    )
    cpu_kwargs = dict(
        positions=case["positions"],
        cos_sin_cache=case["cos_sin"],
        slot_mapping=case["slots"],
        compress_ratio=case["compress_ratio"],
    )
    device_backing = case["backing"].clone().to(device)
    F.rope_quant_insert(
        latent=case["latent"].to(device),
        kv_cache=_cache_view(device_backing, case),
        fp8_scale=None if case["fp8_scale"] is None else case["fp8_scale"].to(device),
        slot_contig=None if slot_contig is None else slot_contig.to(device),
        implementation=implementation,
        **device_kwargs,
    )
    baseline_backing = case["backing"].clone()
    rope_quant_insert_fwd(
        case["latent"], kv_cache=_cache_view(baseline_backing, case),
        fp8_scale=case["fp8_scale"], slot_contig=slot_contig, **cpu_kwargs,
    )
    golden_backing = case["backing"].clone()
    rope_quant_insert_fwd(
        case["latent"].float(), kv_cache=_cache_view(golden_backing, case),
        fp8_scale=case["fp8_scale"], slot_contig=slot_contig, **cpu_kwargs,
    )
    return device_backing, baseline_backing, golden_backing


def _dual_check(case, actual, baseline, golden, page, row):
    """Tier 1 checks on the decoded records."""
    variant = case["variant"]
    for label, backing in (("candidate", actual), ("baseline", baseline), ("golden", golden)):
        _dual_assert_untouched(label, backing, case, page, row)
    y_flat, b_flat, g_flat = _dual_flat(actual), _dual_flat(baseline), _dual_flat(golden)
    if variant == "fp8":
        y_codes, y_scale, y_deq, y_tail = _dual_decode_584(y_flat, case, page, row)
        b_codes, b_scale, b_deq, b_tail = _dual_decode_584(b_flat, case, page, row)
        g_codes, g_scale, g_deq, g_tail = _dual_decode_584(g_flat, case, page, row)
        assert_close(_fp8_code_order(y_codes), _fp8_code_order(b_codes), name="quantized", rtol=0, atol=1)
        _dual_assert_ue8m0_scale(y_scale, b_scale, g_scale)
        assert_dual_close(y_deq, b_deq, g_deq, torch.float8_e4m3fn, name="dequantized", allow_fp32_golden=True)
        assert_dual_close(y_tail, b_tail, g_tail.float(), torch.bfloat16, name="rope_tail", allow_fp32_golden=True)
    elif variant == "mxfp8":
        y_codes, y_scale, y_deq = _dual_decode_528(y_flat, case, page, row)
        b_codes, b_scale, b_deq = _dual_decode_528(b_flat, case, page, row)
        g_codes, g_scale, g_deq = _dual_decode_528(g_flat, case, page, row)
        assert_close(_fp8_code_order(y_codes), _fp8_code_order(b_codes), name="quantized", rtol=0, atol=1)
        _dual_assert_ue8m0_scale(y_scale, b_scale, g_scale)
        assert_dual_close(y_deq, b_deq, g_deq, torch.float8_e4m3fn, name="dequantized", allow_fp32_golden=True)
    elif variant == "plain_bf16":
        y_rows = _dual_decode_plain(y_flat, case, page, row).contiguous().view(torch.bfloat16)
        b_rows = _dual_decode_plain(b_flat, case, page, row).contiguous().view(torch.bfloat16)
        g_rows = _dual_decode_plain(g_flat, case, page, row).contiguous().view(torch.bfloat16)
        assert_dual_close(y_rows, b_rows, g_rows.float(), torch.bfloat16, name="values", allow_fp32_golden=True)
    else:
        y_codes = _dual_decode_plain(y_flat, case, page, row)
        b_codes = _dual_decode_plain(b_flat, case, page, row)
        g_codes = _dual_decode_plain(g_flat, case, page, row)
        assert_close(_fp8_code_order(y_codes), _fp8_code_order(b_codes), name="quantized", rtol=0, atol=1)
        # fp8_scale is the caller's input shared by all three runs; the dequantised values fold it back in.
        fp8_scale = case["fp8_scale"]
        y_deq = y_codes.contiguous().view(torch.float8_e4m3fn).float() * fp8_scale
        b_deq = b_codes.contiguous().view(torch.float8_e4m3fn).float() * fp8_scale
        g_deq = g_codes.contiguous().view(torch.float8_e4m3fn).float() * fp8_scale
        assert_dual_close(y_deq, b_deq, g_deq, torch.float8_e4m3fn, name="dequantized", allow_fp32_golden=True)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("pass_slot_contig", [True, False], ids=["flag", "no_flags"])
@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("variant", VARIANTS)
def test_rope_quant_insert_dual_reference(accuracy_backend, variant, compress_ratio, pass_slot_contig):
    """Dual reference on the decoded records (docs/operator_accuracy_standard.md §1)."""
    implementation, target, device = accuracy_backend
    _skip_variant(target, variant)
    plans = [
        dict(tokens=64, contiguous_slots=True, seed=101 + compress_ratio, big_mean=False),
        dict(tokens=96, contiguous_slots=False, seed=202 + compress_ratio, big_mean=True),
    ]
    for plan in plans:
        case = _make_case(variant, plan["tokens"], compress_ratio, seed=plan["seed"],
                          contiguous_slots=plan["contiguous_slots"])
        if plan["big_mean"]:
            # Large-mean low-variance latent: built in FP32, quantised once to the operator's BF16 input.
            case["latent"] = (torch.randn(plan["tokens"], 512) * 0.5 + 256.0).to(torch.bfloat16)
        actual, baseline, golden = _dual_run(implementation, case, device, pass_slot_contig)
        page, row = _dual_written_rows(case)
        _dual_check(case, actual.cpu(), baseline, golden, page, row)


def _call_kwargs(case, device):
    return dict(
        latent=case["latent"].to(device),
        positions=case["positions"].to(device),
        cos_sin_cache=case["cos_sin"].to(device),
        kv_cache=_cache_view(case["backing"].to(device), case),
        slot_mapping=case["slots"].to(device),
        compress_ratio=case["compress_ratio"],
        fp8_scale=None if case["fp8_scale"] is None else case["fp8_scale"].to(device),
    )


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("variant", ["fp8", "mxfp8", "plain_fp8"])
def test_rope_quant_insert_a2_declaration(accuracy_backend, variant):
    implementation, target, device = accuracy_backend
    if not str(target).startswith("npu.a2") or implementation == "torch":
        pytest.skip("A2 declaration")
    case = _make_case(variant, 64, 1, seed=11)
    with pytest.raises(NotImplementedError):
        F.rope_quant_insert(**_call_kwargs(case, device), implementation=implementation)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("variant", ["fp8", "mxfp8"])
@pytest.mark.parametrize("distribution", ["zero-groups", "large-magnitude"])
def test_rope_quant_insert_quant_distributions(accuracy_backend, variant, distribution):
    implementation, target, device = accuracy_backend
    _skip_variant(target, variant)
    case = _make_case(variant, 256, 2, seed=71)
    latent = case["latent"].clone()
    if distribution == "zero-groups":
        latent[:, :64] = 0
    else:
        latent = latent * 1e3
    case["latent"] = latent
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("fp8_scale", [0.7, 1.0, 2.5])
def test_rope_quant_insert_plain_fp8_scale(accuracy_backend, fp8_scale):
    implementation, target, device = accuracy_backend
    _skip_variant(target, "plain_fp8")
    case = _make_case("plain_fp8", 96, 2, seed=13)
    case["fp8_scale"] = torch.tensor([fp8_scale], dtype=torch.float32)
    _run(implementation, case, device)


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
def test_rope_quant_insert_rejects_invalid_inputs(accuracy_backend):
    _, _, device = accuracy_backend
    case = _make_case("fp8", 64, 1, seed=9)
    base = _call_kwargs(case, device)

    def call(**overrides):
        return F.rope_quant_insert(**{**base, **overrides}, implementation="torch")

    with pytest.raises(ValueError, match="latent"):
        call(latent=base["latent"].to(torch.float16))
    with pytest.raises(ValueError, match="latent"):
        call(latent=torch.stack((base["latent"], base["latent"])))
    with pytest.raises(ValueError, match="latent"):
        wide = torch.zeros(64, 1024, dtype=torch.bfloat16, device=device)
        call(latent=wide[:, :512])
    with pytest.raises(ValueError, match="compress_ratio"):
        call(compress_ratio=3)
    with pytest.raises(ValueError, match="slot_mapping"):
        call(slot_mapping=torch.cat((base["slot_mapping"], base["slot_mapping"])))
    with pytest.raises(ValueError, match="kv_cache"):
        call(kv_cache=torch.zeros((2, 8, 512), dtype=torch.float16, device=device))
    with pytest.raises(ValueError, match="288"):
        call(kv_cache=torch.zeros((2, 8, 288), dtype=torch.uint8, device=device))
    with pytest.raises(ValueError, match="plain"):
        call(kv_cache=torch.zeros((2, 8, 528), dtype=torch.bfloat16, device=device))

    plain = _call_kwargs(_make_case("plain_fp8", 64, 1, seed=9), device)
    with pytest.raises(ValueError, match="fp8_scale"):
        F.rope_quant_insert(**{**plain, "fp8_scale": None}, implementation="torch")


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "layout",
    ["mxfp8_short_page_stride", "fp8_odd_page_stride", "fp8_odd_base_address"],
    ids=["page_stride_below_bound", "odd_page_stride", "odd_base_address"],
)
def test_rope_quant_insert_rejects_bad_page_geometry(accuracy_backend, layout):
    """uint8 records need a page stride covering ``block * record`` bytes; the 584-byte
    record additionally needs an even page stride and base address so the 2-byte BF16
    tail writes stay aligned."""
    implementation, target, device = accuracy_backend
    case = _make_case("mxfp8" if layout.startswith("mxfp8") else "fp8", 64, 1, seed=9)
    if layout == "mxfp8_short_page_stride":
        record = 528
        page_stride = case["block"] * record - 2  # even, but below the per-page footprint
        match = r"page stride must be at least"
        storage = case["backing"].to(device)
    elif layout == "fp8_odd_page_stride":
        record = 584
        page_stride = case["block"] * record + 1  # odd
        match = r"even page stride"
        # Roomier storage so the misaligned view stays inside it before the entry rejects.
        storage = torch.randint(
            0, 256, (case["num_blocks"] * (case["block"] * record + 512),), dtype=torch.uint8, device=device
        )
    else:
        record = 584
        page_stride = case["page_elems"]
        match = r"even base address"
        storage = torch.randint(
            0, 256, (case["backing"].numel() + 1,), dtype=torch.uint8, device=device
        )[1:]
        assert storage.data_ptr() % 2 == 1
    bad = storage.as_strided((case["num_blocks"], case["block"], record), (page_stride, record, 1))
    with pytest.raises(ValueError, match=match):
        F.rope_quant_insert(
            latent=case["latent"].to(device),
            positions=case["positions"].to(device),
            cos_sin_cache=case["cos_sin"].to(device),
            kv_cache=bad,
            slot_mapping=case["slots"].to(device),
            compress_ratio=case["compress_ratio"],
            implementation=implementation,
        )


@pytest.mark.api("functions.rope_quant_insert")
@pytest.mark.accuracy
@pytest.mark.parametrize("variant", VARIANTS)
def test_rope_quant_insert_positions_longer_than_slots(accuracy_backend, variant):
    """``positions`` may carry entries past ``slot_mapping``; only the first
    ``slot_mapping.numel()`` entries are read, so trailing positions that would
    select a token must not change any cache byte."""
    implementation, target, device = accuracy_backend
    _skip_variant(target, variant)
    compress_ratio = 2
    case = _make_case(variant, 96, compress_ratio, seed=61)
    max_pos = case["cos_sin"].shape[0]
    # Five entries past num_tokens whose values satisfy the group-tail selection.
    start = int(case["positions"][-1]) + 1
    while start % compress_ratio != compress_ratio - 1:
        start += 1
    extra = [(start + compress_ratio * k) % max_pos for k in range(5)]
    case["positions"] = torch.cat(
        (case["positions"], torch.tensor(extra, dtype=case["positions"].dtype))
    )
    assert case["positions"].numel() == case["num_tokens"] + 5
    padded = _run(implementation, case, device)
    reference = _run(implementation, _make_case(variant, 96, compress_ratio, seed=61), device)
    assert torch.equal(padded.cpu().view(torch.uint8), reference.cpu().view(torch.uint8))
