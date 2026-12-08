"""Tests for functions.glm5_next_lightning_indexer: random cases re-draw seeds until visible
scores separate beyond the fp32 accumulation spread; tied-score cases compare sorted rows."""

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset.kernels.torch.glm5_next_lightning_indexer import _pool_scores
from mojo_opset.kernels.torch.glm5_next_lightning_indexer import glm5_next_lightning_indexer_fwd as _ref
from tests._checks import assert_bitwise_equal
from tests._checks import assert_dual_close

OP = "glm5_next_lightning_indexer"
DTYPES = [torch.bfloat16, torch.float16]
NEG = torch.finfo(torch.float32).min
_GAP = 1e-2  # far above the CPU-vs-NPU fp32 accumulation spread, far below real score gaps


def _case(name, **kwargs):
    case = dict(
        name=name,
        lens=(3, 0, 5, 2),  # tokens per request; 0 = zero-length request
        starts=(0, 0, 1, 0),
        heads=16,
        dim=64,
        pool_size=2,
        index_topk=4,
        block=7,
        seq_cap=1.0,  # pool_seq_lens = floor(full * cap); < 1 clamps visibility
        pool_extra=0,
        spare_cols=0,
        pack_tail=False,
        index_dtype=torch.int32,
        seed=0,
        centered=False,
        zero_query=False,
        allow_ties=False,
        hand_builder=None,
    )
    case.update(kwargs)
    return case


CASES = [
    _case("base"),
    _case("heads_8", heads=8),  # below the tl.dot M-floor: HEADS_POW2 pads to 16 zero-weight rows
    _case("heads_32", heads=32),
    _case("heads_64", heads=64, dim=128),
    _case("dim_96", dim=96),
    _case("dim_128", dim=128),
    _case("pool_size_1", pool_size=1, index_topk=4),
    _case("pool_size_4", pool_size=4, index_topk=8, lens=(7, 3, 11, 0), starts=(0, 2, 0, 0)),
    _case("block_pow2", block=64),
    _case("clamped", seq_cap=0.5),
    _case("pools_127", pool_size=1, lens=(1,), starts=(126,)),
    _case("pools_128", pool_size=1, lens=(1,), starts=(127,), seed=1),
    _case("pools_129", pool_size=1, lens=(1,), starts=(128,), seed=2),
    _case("tie", zero_query=True, allow_ties=True, lens=(6,), starts=(1,)),
    _case("pack_tail", pack_tail=True, lens=(4,), starts=(0,)),
    _case("pack_tail_far", pack_tail=True, lens=(5,), starts=(6,)),
    _case("wide_buffer", pool_extra=3),
    _case("spare_cols", spare_cols=2),
    _case("int64_index", index_dtype=torch.int64),
    _case("single_pool", pool_size=1, lens=(1,), starts=(0,)),
    _case("many_requests", lens=(2, 0, 4, 1, 3, 0, 6, 2), starts=(0, 0, 1, 0, 2, 0, 0, 4)),
    _case("t_zero", lens=(0, 0), starts=(0, 0)),
    _case("r_zero", lens=(), starts=()),
    _case("zero_mean", centered=True, lens=(4,), starts=(0,), seed=3),
    _case("relu_discriminator", hand_builder="relu"),
]


def _build(case, dtype, device):
    torch.manual_seed(case["seed"])
    lens = torch.tensor(case["lens"], dtype=torch.int64)
    starts = torch.tensor(case["starts"], dtype=torch.int64)
    requests = lens.numel()
    pool_size = case["pool_size"]
    full = (starts + lens) // pool_size
    seq_lens = torch.floor(full.to(torch.float64) * case["seq_cap"]).to(torch.int64)
    max_pool_seq_len = max(1, int(seq_lens.max()) + case["pool_extra"]) if requests else max(1, case["pool_extra"])
    total = int(lens.sum())

    positions = torch.cat(
        [starts[req] + torch.arange(int(lens[req]), dtype=torch.int64) for req in range(requests)]
    ) if total else torch.zeros(0, dtype=torch.int64)
    cum = torch.cat([torch.zeros(1, dtype=torch.int64), lens.cumsum(0)])

    block = case["block"]
    pages_per_request = -(-max_pool_seq_len // block)
    pages = requests * pages_per_request + 1  # validation requires at least one page
    block_table = torch.randperm(pages)[: requests * pages_per_request].reshape(requests, pages_per_request).clone()
    if case["spare_cols"]:
        garbage = torch.arange(pages, pages + case["spare_cols"], dtype=torch.int64).expand(requests, -1)
        block_table = torch.cat([block_table, garbage], dim=1)

    shift = 0.0 if case["centered"] else 0.5  # keep most per-head ReLU inputs positive so scores separate
    if case["zero_query"]:
        query = torch.zeros(total, case["heads"], case["dim"], dtype=dtype, device=device)
        weights = torch.ones(total, case["heads"], dtype=dtype, device=device)
    else:
        query = torch.randn(total, case["heads"], case["dim"], dtype=dtype, device=device) + shift
        weights = torch.randn(total, case["heads"], dtype=dtype, device=device)
    pool_cache = torch.randn(pages, block, case["dim"], dtype=dtype, device=device) + shift

    index_dtype = case["index_dtype"]
    return dict(
        query=query,
        weights=weights,
        pool_cache=pool_cache,
        block_table=block_table.to(device=device, dtype=index_dtype),
        cum_query_lens=cum.to(device=device, dtype=index_dtype),
        pool_seq_lens=seq_lens.to(device=device, dtype=index_dtype),
        positions=positions.to(device=device, dtype=index_dtype),
        index_topk=case["index_topk"],
        index_kpool=pool_size,
        max_pool_seq_len=max_pool_seq_len,
        pack_tail=case["pack_tail"],
    )


def _build_relu_case(dtype, device):
    tokens, heads, dim = 4, 16, 8
    query = torch.zeros(tokens, heads, dim, dtype=dtype, device=device)
    for head in range(heads):
        query[:, head, head % dim] = 1.0
    weights = torch.full((tokens, heads), -1.0, dtype=dtype, device=device)
    pool_cache = torch.zeros(2, 2, dim, dtype=dtype, device=device)
    pool_cache[0, 0, :4] = -10.0
    pool_cache[0, 0, 4:] = 2.0
    pool_cache[0, 1, :4] = -1.0
    pool_cache[0, 1, 4:] = 1.0
    return dict(
        query=query,
        weights=weights,
        pool_cache=pool_cache,
        block_table=torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        cum_query_lens=torch.tensor([0, tokens], dtype=torch.int32, device=device),
        pool_seq_lens=torch.tensor([2], dtype=torch.int32, device=device),
        positions=torch.arange(tokens, dtype=torch.int32, device=device),
        index_topk=4,
        index_kpool=2,
        max_pool_seq_len=2,
        pack_tail=False,
    )


def _assert_separated(args):
    cpu = _to_cpu(args, torch.float32)
    scores = _pool_scores(
        cpu["query"], cpu["weights"], cpu["pool_cache"], cpu["block_table"],
        cpu["cum_query_lens"], cpu["pool_seq_lens"], cpu["positions"],
        args["index_kpool"], args["max_pool_seq_len"],
    )
    for row in scores:
        visible = row[row > NEG / 2]  # drop sentinel lanes; a finite score cannot reach NEG/2
        if visible.numel() > 1:
            gap = visible.sort(descending=True).values.diff().abs().min()
            assert gap > _GAP, f"near-tied visible scores ({gap:.3e}); draw another seed"


def _build_separated(case, dtype, device):
    if case["hand_builder"] == "relu":
        return _build_relu_case(dtype, device)
    if case.get("allow_ties"):
        return _build(case, dtype, device)
    for attempt in range(8):
        args = _build(dict(case, seed=case["seed"] + attempt), dtype, device)
        try:
            _assert_separated(args)
        except AssertionError:
            continue
        return args
    raise AssertionError("no seed with separated visible scores")


def _to_cpu(args, dtype=None):
    out = {}
    for name, value in args.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            if dtype is not None and value.is_floating_point():
                value = value.to(dtype)
        out[name] = value
    return out


@pytest.mark.api(f"functions.{OP}")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_glm5_next_lightning_indexer_accuracy(accuracy_backend, case, dtype):
    """A2 does not register the entry: the dispatch lookup fails there."""
    implementation, target, device = accuracy_backend
    args = _build_separated(case, dtype, device)
    if str(target).startswith("npu.a2"):
        with pytest.raises((LookupError, NotImplementedError)):
            F.glm5_next_lightning_indexer(**args, implementation=implementation)
        return
    actual = F.glm5_next_lightning_indexer(**args, implementation=implementation).cpu()
    expected = _ref(**_to_cpu(args))
    assert actual.shape == expected.shape
    assert actual.dtype == torch.int32
    if case.get("allow_ties"):
        # Equal scores make the selected set implementation-defined; the multiset must still match.
        assert_bitwise_equal(actual.sort(-1).values, expected.sort(-1).values, phase=f"{OP}.sorted[{case['name']}]")
    else:
        assert_bitwise_equal(actual, expected, phase=f"{OP}[{case['name']}]")


@pytest.mark.api(f"functions.{OP}")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", DTYPES)
def test_relu_discriminator(accuracy_backend, dtype):
    """Signed weights with unit queries: a folded (no-ReLU) ranking flips the top-2 pool order."""
    implementation, target, device = accuracy_backend
    args = _build_relu_case(dtype, device)
    if str(target).startswith("npu.a2"):
        with pytest.raises((LookupError, NotImplementedError)):
            F.glm5_next_lightning_indexer(**args, implementation=implementation)
        return
    actual = F.glm5_next_lightning_indexer(**args, implementation=implementation).cpu()
    expected = _ref(**_to_cpu(args))
    assert_bitwise_equal(actual, expected, phase=f"{OP}.relu_discriminator")

    cpu = _to_cpu(args, torch.float32)
    truth = _pool_scores(
        cpu["query"], cpu["weights"], cpu["pool_cache"], cpu["block_table"],
        cpu["cum_query_lens"], cpu["pool_seq_lens"], cpu["positions"], args["index_kpool"], args["max_pool_seq_len"],
    )
    folded = torch.einsum("thd,tgd->thg", cpu["query"], _gathered_keys(cpu))
    folded = torch.einsum("th,thg->tg", cpu["weights"], folded)
    true_order = torch.topk(truth[3], 2).indices.tolist()
    folded_order = torch.topk(folded[3], 2).indices.tolist()
    assert true_order == [1, 0], true_order
    assert folded_order == [0, 1], folded_order


def _gathered_keys(cpu):
    pools = torch.arange(cpu["max_pool_seq_len"])
    block = cpu["pool_cache"].shape[1]
    pages = cpu["block_table"].to(torch.int64)[:, pools // block]
    return cpu["pool_cache"][pages, pools - (pools // block) * block].float()


DUAL_CASES = ["base", "clamped", "pool_size_4", "pools_128", "pack_tail", "zero_mean"]


@pytest.mark.api(f"functions.{OP}")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case_name", DUAL_CASES)
def test_dual_reference(accuracy_backend, case_name, dtype):
    """Both references call the torch provider directly: the entry's dtype whitelist rejects fp32-upcast inputs."""
    implementation, target, device = accuracy_backend
    case = next(c for c in CASES if c["name"] == case_name)
    args = _build_separated(case, dtype, device)
    if str(target).startswith("npu.a2"):
        with pytest.raises((LookupError, NotImplementedError)):
            F.glm5_next_lightning_indexer(**args, implementation=implementation)
        return
    actual = F.glm5_next_lightning_indexer(**args, implementation=implementation).cpu()
    baseline = _ref(**_to_cpu(args))
    golden = _ref(**_to_cpu(args, torch.float32))
    assert_dual_close(actual, baseline, golden, dtype, name=f"{OP}[{case_name}]")


@pytest.mark.api(f"functions.{OP}")
@pytest.mark.accuracy
def test_entry_contract(accuracy_backend):
    _, _, device = accuracy_backend
    base = _build(_case("base"), torch.bfloat16, device)

    def call(**overrides):
        return F.glm5_next_lightning_indexer(**{**base, **overrides}, implementation="torch")

    with pytest.raises(ValueError):
        call(index_topk=0)
    with pytest.raises(ValueError):
        call(index_topk=True)
    with pytest.raises(ValueError):
        call(index_kpool=0)
    with pytest.raises(ValueError):
        call(index_kpool=True)
    with pytest.raises(ValueError):
        call(max_pool_seq_len=0)
    with pytest.raises(ValueError):
        call(index_topk=5)
    with pytest.raises(ValueError):
        call(query=base["query"].float())
    with pytest.raises(ValueError):
        call(query=base["query"].double())
    with pytest.raises(ValueError):
        call(query=base["query"].unsqueeze(0))
    with pytest.raises(ValueError):
        call(query=base["query"].transpose(1, 2))
    with pytest.raises(ValueError):
        call(weights=base["weights"][:2])
    with pytest.raises(ValueError):
        call(weights=base["weights"].float())
    with pytest.raises(ValueError):
        call(pool_cache=base["pool_cache"].float())
    with pytest.raises(ValueError):
        call(pool_cache=base["pool_cache"][..., :32])
    with pytest.raises(ValueError):
        call(pool_cache=base["pool_cache"][:0])
    with pytest.raises(ValueError):
        call(pool_cache=base["pool_cache"][:, :0])
    with pytest.raises(ValueError):
        call(block_table=base["block_table"].float())
    with pytest.raises(ValueError):
        call(block_table=base["block_table"][0])
    with pytest.raises(ValueError):
        call(block_table=base["block_table"][:, :0])
    with pytest.raises(ValueError):
        call(cum_query_lens=base["cum_query_lens"].float())
    with pytest.raises(ValueError):
        call(cum_query_lens=base["cum_query_lens"][:-1])
    with pytest.raises(ValueError):
        call(pool_seq_lens=base["pool_seq_lens"].float())
    with pytest.raises(ValueError):
        call(pool_seq_lens=base["pool_seq_lens"][:-1])
    with pytest.raises(ValueError):
        call(positions=base["positions"][:-1])
    with pytest.raises(ValueError):
        call(positions=base["positions"].float())


@pytest.mark.api(f"functions.{OP}")
@pytest.mark.accuracy
@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_returns_minus_ones(accuracy_backend, dtype):
    implementation, _, device = accuracy_backend
    for name in ("t_zero", "r_zero"):
        case = next(c for c in CASES if c["name"] == name)
        args = _build(case, dtype, device)
        actual = F.glm5_next_lightning_indexer(**args, implementation=implementation)
        width = args["index_topk"] + args["index_kpool"] - 1
        assert actual.shape == (0, 1, width)
        assert actual.dtype == torch.int32
