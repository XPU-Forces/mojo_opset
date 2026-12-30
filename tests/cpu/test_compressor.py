"""CPU coverage of public contracts and the torch/reference dispatch."""

import pytest
import torch

from scripts.compressor import SHAPES

from mojo_opset import Target
from mojo_opset import functions as F
from mojo_opset.functions._dispatch import resolve_implementation
from mojo_opset.kernels import npu_a5_triton
from mojo_opset.kernels import torch as torch_ops
from tests._checks import assert_bitwise_equal
from tests.functions import test_compressor_from_projected as accuracy
from tests.performance.functions import test_compressor_from_projected as performance


def test_a5_binding_and_performance_matrix():
    name = "compressor_from_projected"
    assert callable(getattr(F, name))
    assert npu_a5_triton.OPS[name] == torch_ops.OPS[name] == "compressor"
    for target in ("npu.a5", "npu.a5.950pr", "npu.a5.950dt"):
        assert resolve_implementation(name, Target.parse(target)) == "triton"
    assert list(SHAPES) == [row[0] for row in performance.MATRIX]
    for label, r, u, d, line in performance.MATRIX:
        shape = SHAPES[label]
        assert (shape.requests, shape.used, shape.dim, shape.limits[0]) == (r, u, d, line)
        for residual in (0, 1):
            assert sum(shape.io_bytes(residual)) == performance._io_bytes(r * u, d, r, u, residual)


@pytest.mark.parametrize("gathered", [None, "mixed", "valid", "ring"])
def test_reference_reads_old_page_before_any_writes(gathered):
    k, s, state, m, p, i = accuracy._build(
        128, [35, 1, 0, 9, 7, 2], [3, 1, 3, 31, 5, 1], [2, 2, 3, -1, 2, 6], gathered=gathered, seed=17
    )
    out = torch.full_like(k, accuracy.POISON, dtype=torch.bfloat16)
    actual = state.clone()
    result = F.compressor_from_projected(
        k, s, actual, m, out, max_query_len=35, num_cores=7, prev_rows=p, prev_row_indices=i, implementation="torch"
    )
    assert result is out
    expected, updated, _ = accuracy._expected(k, s, state, m, p, i)
    assert_bitwise_equal(out, expected.bfloat16())
    assert_bitwise_equal(actual, updated)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("kv", lambda t: t.half()),
        ("scores", lambda t: t.double()),
        ("scores", lambda t: t[:-1]),
        ("out", lambda t: t.float()),
        ("out", lambda t: t[:-1]),
        ("state_cache", lambda t: t.half()),
        ("state_cache", lambda t: t[:, :31].contiguous()),
        ("state_cache", lambda t: t[:, :, :128].contiguous()),
        ("metadata", lambda t: t.long()),
        ("metadata", lambda t: t[:4]),
        ("metadata", lambda t: t.flatten()),
        ("metadata", lambda t: t.T.contiguous().T),
        ("kv", lambda t: t.T.contiguous().T),
        ("prev_rows", lambda t: t.half()),
        ("prev_rows", lambda t: t[:, :128].contiguous()),
        ("prev_rows", lambda t: None),
        ("prev_row_indices", lambda t: None),
        ("prev_row_indices", lambda t: t.int()),
        ("prev_row_indices", lambda t: t[:1]),
        ("prev_row_indices", lambda t: t.to("meta")),
        ("kv", lambda t: t.to("meta")),
        ("num_cores", lambda _: 0),
        ("num_cores", lambda _: -1),
        ("max_query_len", lambda _: -1),
        ("max_query_len", lambda _: 15),
        ("width", lambda _: 96),
    ],
)
def test_bad_input_has_no_partial_writes(field, bad):
    dim = bad(128) if field == "width" else 128
    k, s, state, m, p, i = accuracy._build(dim, [4, 4], [0, 1], [1, 2], seed=71, gathered="valid")
    args = dict(
        kv=k,
        scores=s,
        state_cache=state,
        metadata=m,
        prev_rows=p,
        prev_row_indices=i,
        out=torch.full_like(k, accuracy.POISON, dtype=torch.bfloat16),
        max_query_len=4,
        num_cores=8,
    )
    if field != "width":
        args[field] = bad(args[field])
    before = [args[k].clone() for k in ("out", "state_cache")]
    # No provider is loaded until validation succeeds, including on a CPU host.
    with pytest.raises(ValueError):
        F.compressor_from_projected(**args)
    assert_bitwise_equal([args["out"], args["state_cache"]], before)
