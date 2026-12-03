"""Tests for functions.moe_router_topk.

The tie contract (descending value, ascending index) is shared by the triton
kernels and the torch reference, so the indices are pinned bit-exactly with
``torch.equal``; the fp32-renormalized weights follow the accuracy standard's
floating tolerance (the renormalization sums order their additions
differently), asserted with the shared ``assert_close`` budget of the weights
dtype. Tests against ``torch.topk`` itself only check the value multiset: the
contract intentionally reorders equal-value experts.
"""

import pytest
import torch

from mojo_opset import functions as F
from tests._checks import assert_close
from tests._checks import assert_repeatable
from tests._compile import compile_fullgraph

# (num_tokens, num_experts, top_k, dtype): production shapes (Qwen3.5-397B:
# 512 experts, top-10; Qwen3: 128 experts, top-8) and the shapes that exercise
# the dispatch bounds of the row kernel.
SHAPES = [
    (1, 512, 10, torch.bfloat16),
    (32, 512, 10, torch.bfloat16),
    (256, 512, 10, torch.bfloat16),
    (2048, 512, 10, torch.bfloat16),
    (8192, 512, 10, torch.bfloat16),
    (2048, 128, 8, torch.bfloat16),
    (256, 16, 8, torch.bfloat16),
    (256, 100, 10, torch.bfloat16),
    (256, 360, 10, torch.bfloat16),
    (256, 512, 1, torch.bfloat16),
    (64, 512, 512, torch.bfloat16),
    (2048, 1024, 10, torch.bfloat16),
    (64, 1024, 1024, torch.bfloat16),
    (256, 512, 10, torch.float16),
    (256, 360, 10, torch.float16),
]


def _logits(num_tokens, num_experts, dtype, device, seed=0, pitch=0):
    torch.manual_seed(seed)
    if pitch:
        backing = torch.randn(num_tokens, num_experts + pitch, dtype=dtype, device=device)
        return backing[:, :num_experts]
    return torch.randn(num_tokens, num_experts, dtype=dtype, device=device)


def _run(implementation, logits, top_k, indices_type=torch.int32):
    actual = F.moe_router_topk(logits, top_k, indices_type, implementation=implementation)
    expected = F.moe_router_topk(logits, top_k, indices_type, implementation="torch")
    assert torch.equal(actual[1].cpu(), expected[1].cpu()), "indices differ"
    assert_close(actual[0].cpu(), expected[0].cpu(), name="weights")
    return actual


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens,num_experts,top_k,dtype", SHAPES,
                         ids=["t1_e512_k10", "t32_e512_k10", "t256_e512_k10", "t2048_e512_k10",
                              "t8192_e512_k10", "qwen3_t2048_e128_k8", "small_e16_k8", "e100_k10",
                              "e360_k10", "k1_e512", "k_eq_e_512", "e1024_k10", "e1024_k_eq_e",
                              "fp16_e512_k10", "fp16_e360_k10"])
def test_moe_router_topk_shapes(accuracy_backend, num_tokens, num_experts, top_k, dtype):
    """Production and boundary shapes across the dtype axis."""
    implementation, _, device = accuracy_backend
    logits = _logits(num_tokens, num_experts, dtype, device, seed=17)
    weights, indices = _run(implementation, logits, top_k)
    assert weights.shape == (num_tokens, top_k) and weights.dtype == dtype
    assert indices.shape == (num_tokens, top_k) and indices.dtype == torch.int32


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_moe_router_topk_indices_type(accuracy_backend, indices_type):
    implementation, _, device = accuracy_backend
    logits = _logits(64, 512, torch.bfloat16, device, seed=23)
    weights, indices = F.moe_router_topk(logits, 10, indices_type, implementation=implementation)
    assert indices.dtype == indices_type
    expected = F.moe_router_topk(logits, 10, indices_type, implementation="torch")
    assert torch.equal(indices.cpu(), expected[1].cpu())
    assert_close(weights.cpu(), expected[0].cpu(), name="weights")


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
@pytest.mark.parametrize("kind", ["all_equal", "top_trio", "k_boundary"], ids=["all", "trio", "boundary"])
def test_moe_router_topk_tie_contract(accuracy_backend, kind):
    """Equal probabilities select ascending indices; the reference agrees bit-exactly.

    Against ``torch.topk`` the selected value multiset is the same; only the
    order (and the boundary-tie membership) of equal-value experts differs.
    """
    implementation, _, device = accuracy_backend
    num_tokens, num_experts, top_k = 64, 512, 10
    logits = torch.zeros(num_tokens, num_experts, dtype=torch.bfloat16, device=device)
    if kind == "top_trio":
        logits[:, 5] = 1.0
        logits[:, 100] = 1.0
        logits[:, 300] = 1.0
    elif kind == "k_boundary":
        gen = torch.Generator().manual_seed(29)
        torch.manual_seed(29)
        logits += (torch.rand((num_tokens, num_experts), device=device) - 0.5).to(dtype=logits.dtype)
        probs = torch.nn.functional.softmax(logits.float(), dim=-1)
        kth = probs.topk(top_k, dim=-1).values[:, -1:]
        logits[:, 0] = kth[:, 0].to(logits.dtype)  # index 0 joins the K-th value's tie group
    weights, indices = _run(implementation, logits, top_k)
    # Ascending expert indices inside every equal-probability group of the selection.
    probs = torch.nn.functional.softmax(logits.float(), dim=-1)
    for row in range(min(num_tokens, 8)):
        groups = {}
        for pos, expert in enumerate(indices[row].tolist()):
            groups.setdefault(probs[row, expert].item(), []).append(expert)
        for members in groups.values():
            assert members == sorted(members), f"tie group not ascending: {members}"
    # The value multiset matches torch.topk's selection (equal values may reorder).
    ref_vals = probs.topk(top_k, dim=-1).values
    got_vals = probs.gather(1, indices.long())
    assert_close(got_vals, ref_vals, rtol=0, atol=0, name="tie value multiset")


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
def test_moe_router_topk_extreme_logits(accuracy_backend):
    """Finite extremes of the logits dtype saturate the softmax deterministically."""
    implementation, _, device = accuracy_backend
    logits = torch.zeros(64, 512, dtype=torch.bfloat16, device=device)
    logits[:, 7] = 3.0e38
    logits[:, 9] = -3.0e38
    logits += torch.randn(64, 512, device=device).to(dtype=logits.dtype)
    weights, indices = _run(implementation, logits, 10)
    assert indices[0, 0].item() == 7
    assert float(weights.float().max()) > 0.99  # the +max logit dominates its row


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
def test_moe_router_topk_strided_rows(accuracy_backend):
    """A row pitch above num_experts in the logits."""
    implementation, _, device = accuracy_backend
    backing = torch.randn(64, 512 + 16, dtype=torch.bfloat16, device=device)
    logits = backing[:, :512]
    assert logits.stride(0) == 528 and logits.stride(1) == 1
    _run(implementation, logits, 10)


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
def test_moe_router_topk_empty_batch(accuracy_backend):
    implementation, _, device = accuracy_backend
    logits = torch.zeros(0, 512, dtype=torch.bfloat16, device=device)
    weights, indices = F.moe_router_topk(logits, 10, implementation=implementation)
    assert weights.shape == (0, 10) and indices.shape == (0, 10)


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "broken,match",
    [
        ("ndim", "router_logits must be a bf16/fp16"),
        ("dtype", "router_logits must be a bf16/fp16"),
        ("col_stride", "router_logits must have unit column stride"),
        ("experts_zero", "num_experts must lie in"),
        ("experts_big", "num_experts must lie in"),
        ("k_zero", "top_k must be an int in"),
        ("k_big", "top_k must be an int in"),
        ("k_float", "top_k must be an int in"),
        ("indices_type", "indices_type must be torch.int32 or torch.int64"),
    ],
)
def test_moe_router_topk_rejects_invalid_inputs(accuracy_backend, broken, match):
    implementation, _, device = accuracy_backend
    logits = torch.randn(64, 512, dtype=torch.bfloat16, device=device)
    args = {"router_logits": logits, "top_k": 10, "indices_type": torch.int32, "implementation": implementation}
    if broken == "ndim":
        args["router_logits"] = logits.flatten()
    elif broken == "dtype":
        args["router_logits"] = logits.float()
    elif broken == "col_stride":
        args["router_logits"] = torch.randn(64, 1024, dtype=torch.bfloat16, device=device)[:, ::2]
    elif broken == "experts_zero":
        args["router_logits"] = logits[:, :0]
    elif broken == "experts_big":
        args["router_logits"] = torch.randn(2, 4097, dtype=torch.bfloat16, device=device)
    elif broken == "k_zero":
        args["top_k"] = 0
    elif broken == "k_big":
        args["top_k"] = 513
    elif broken == "k_float":
        args["top_k"] = 10.0
    elif broken == "indices_type":
        args["indices_type"] = torch.int16
    with pytest.raises(ValueError, match=match):
        F.moe_router_topk(**args)


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.bitwise
@pytest.mark.parametrize("num_tokens", [300, 2048], ids=["t300", "t2048"])
def test_moe_router_topk_repeatable(accuracy_backend, num_tokens):
    """Two identical calls give identical bytes."""
    implementation, _, device = accuracy_backend
    logits = _logits(num_tokens, 512, torch.bfloat16, device, seed=31)
    w1, i1 = F.moe_router_topk(logits, 10, implementation=implementation)
    w2, i2 = F.moe_router_topk(logits, 10, implementation=implementation)
    assert torch.equal(w1.cpu(), w2.cpu()) and torch.equal(i1.cpu(), i2.cpu())


@pytest.mark.api("functions.moe_router_topk")
def test_moe_router_topk_dispatch_paths(accuracy_backend, monkeypatch):
    """A recording stub pins the launch: grid = min(num_tokens, cores)."""
    import triton

    import mojo_opset.kernels.npu_a5_triton.moe_router_topk as provider

    implementation, target, device = accuracy_backend
    if target != "npu.a5":
        pytest.skip("launch recorder targets the A5 provider module")
    launches = []

    class Recorder:
        def __getitem__(self, grid):
            def record(*args, **kwargs):
                # positional: (logits, row_stride, weights, w_stride, indices, i_stride,
                #              num_rows, num_experts, top_k)
                launches.append((tuple(grid), args[7], args[8]))

            return record

    monkeypatch.setattr(provider, "_moe_router_topk_kernel", Recorder())
    properties = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
    cores = int(properties["num_vectorcore"])
    for num_tokens in (1, 15, 16, 17, cores, cores * 2):
        logits = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
        F.moe_router_topk(logits, 10, implementation=implementation)
    expected = [min((n + 15) // 16, cores) for n in (1, 15, 16, 17, cores, cores * 2)]
    assert [la[0][0] for la in launches] == expected, launches
    assert all(la[1] == 512 and la[2] == 10 for la in launches)


@pytest.mark.api("functions.moe_router_topk")
def test_moe_router_topk_fake_metadata(accuracy_backend):
    import torch

    from mojo_opset import preload
    from mojo_opset.kernels.npu_a5_triton.moe_router_topk import moe_router_topk_fwd

    implementation, target, device = accuracy_backend
    if implementation not in (None, "triton") or not target.startswith("npu.a"):
        pytest.skip("NPU Triton fake metadata")
    preload("moe_router_topk", implementation="triton", target=target)
    namespace = getattr(torch.ops, f"mojo_npu_triton_{target.split('.')[1]}")
    logits = torch.randn(32, 512, dtype=torch.bfloat16, device=device)
    torch.library.opcheck(
        namespace.moe_router_topk_fwd.default,
        (logits, 10, torch.int32),
    )


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_moe_router_topk_compiled(accuracy_backend, backend):
    implementation, _, device = accuracy_backend
    logits = torch.randn(256, 512, dtype=torch.bfloat16, device=device)

    def run(x):
        return F.moe_router_topk(x, 10, implementation=implementation)

    weights, indices = compile_fullgraph(run, backend=backend)(logits)
    expected = F.moe_router_topk(logits, 10, implementation="torch")
    assert torch.equal(indices.cpu(), expected[1].cpu())
    assert_close(weights.cpu(), expected[0].cpu(), name="weights")
