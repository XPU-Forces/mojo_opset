"""Tests for functions.moe_router_topk: indices are pinned bit-exactly against the torch
reference (shared tie contract); weights pass the fp32 dual reference (backward=False,
inference-only entry); ``torch.topk`` comparisons check the value multiset only.
"""

import pytest
import torch

from mojo_opset import functions as F
from mojo_opset import preload
from mojo_opset.kernels.torch.moe_router_topk import moe_router_topk_fwd
from tests._checks import assert_close
from tests._checks import check_dual_reference
from tests._compile import compile_fullgraph

# (num_tokens, num_experts, top_k, dtype): production shapes (Qwen3.5, Qwen3) and dispatch-bound shapes.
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
    # (T >= 449, K >= 128) pins the UB row-block budget at its boundary (BLOCK_K = 512 rows
    # must halve R); E = 1 and E = 4096 pin the BLOCK_E extremes of the entry contract.
    (8192, 512, 128, torch.bfloat16),
    (449, 512, 512, torch.bfloat16),
    (4, 1, 1, torch.bfloat16),
    (64, 4096, 10, torch.bfloat16),
    (256, 512, 10, torch.float16),
    (256, 360, 10, torch.float16),
]


def _logits(num_tokens, num_experts, dtype, device, seed=0):
    torch.manual_seed(seed)
    return torch.randn(num_tokens, num_experts, dtype=dtype, device=device)


def _run(implementation, logits, top_k, indices_type=torch.int32):
    actual = F.moe_router_topk(logits, top_k, indices_type, implementation=implementation)
    expected = F.moe_router_topk(logits, top_k, indices_type, implementation="torch")
    assert torch.equal(actual[1].cpu(), expected[1].cpu()), "indices differ"
    assert_close(actual[0].cpu(), expected[0].cpu(), name="weights")
    # The fp32 golden bypasses the entry: its dtype whitelist rejects fp32 logits.
    check_dual_reference(
        F.moe_router_topk, (logits, top_k, indices_type),
        implementation=implementation, backward=False, golden_fn=moe_router_topk_fwd,
    )
    return actual


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
@pytest.mark.parametrize("num_tokens,num_experts,top_k,dtype", SHAPES,
                         ids=["t1_e512_k10", "t32_e512_k10", "t256_e512_k10", "t2048_e512_k10",
                              "t8192_e512_k10", "qwen3_t2048_e128_k8", "small_e16_k8", "e100_k10",
                              "e360_k10", "k1_e512", "k_eq_e_512", "e1024_k10", "e1024_k_eq_e",
                              "t8192_e512_k128", "t449_e512_k512", "e1_k1", "e4096_k10",
                              "fp16_e512_k10", "fp16_e360_k10"])
def test_moe_router_topk_shapes(accuracy_backend, num_tokens, num_experts, top_k, dtype):
    implementation, _, device = accuracy_backend
    logits = _logits(num_tokens, num_experts, dtype, device, seed=17)
    weights, indices = _run(implementation, logits, top_k)
    assert weights.shape == (num_tokens, top_k) and weights.dtype == dtype
    assert indices.shape == (num_tokens, top_k) and indices.dtype == torch.int32


def _sensitive_logits(num_tokens, num_experts, dtype, device, distribution, seed=37):
    torch.manual_seed(seed)
    logits = torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device)
    if distribution == "large-mean-small-var":
        # bf16 ulp at 256 / fp16 ulp at 128 collapses rows to a few distinct logits: large exact tie groups.
        mean, std = (256.0, 0.5) if dtype is torch.bfloat16 else (128.0, 2.0)
        logits = logits * std + mean
    elif distribution == "shifted-scales":
        row_scale = torch.empty(num_tokens, 1, dtype=torch.float32, device=device).uniform_(0.1, 10.0)
        row_shift = torch.empty(num_tokens, 1, dtype=torch.float32, device=device).uniform_(-20.0, 20.0)
        logits = logits * row_scale + row_shift
    else:  # few-dominant: 2-4 boosted experts per row saturate the softmax.
        counts = torch.randint(2, 5, (num_tokens,), device=device)
        draw = torch.rand(num_tokens, num_experts, device=device)
        ranks = draw.argsort(dim=-1, descending=True).argsort(dim=-1)
        boost = torch.rand(num_tokens, num_experts, device=device) * 20.0 + 20.0
        logits = logits + boost * (ranks < counts.unsqueeze(1))
    return logits.to(dtype)


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "distribution",
    ["large-mean-small-var", "shifted-scales", "few-dominant"],
    ids=["large_mean_small_var", "shifted_scales", "few_dominant"],
)
@pytest.mark.parametrize(
    "num_tokens,num_experts,top_k",
    [(33, 512, 10), (128, 512, 10), (7, 128, 8)],
    ids=["t33_e512_k10", "t128_e512_k10", "t7_e128_k8"],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_moe_router_topk_sensitive_distributions(accuracy_backend, dtype, num_tokens, num_experts, top_k, distribution):
    implementation, _, device = accuracy_backend
    logits = _sensitive_logits(num_tokens, num_experts, dtype, device, distribution)
    _run(implementation, logits, top_k)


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
    implementation, _, device = accuracy_backend
    num_tokens, num_experts, top_k = 64, 512, 10
    logits = torch.zeros(num_tokens, num_experts, dtype=torch.bfloat16, device=device)
    if kind == "top_trio":
        logits[:, 5] = 1.0
        logits[:, 100] = 1.0
        logits[:, 300] = 1.0
    elif kind == "k_boundary":
        torch.manual_seed(29)
        logits += (torch.rand((num_tokens, num_experts), device=device) - 0.5).to(dtype=logits.dtype)
        probs = torch.nn.functional.softmax(logits.float(), dim=-1)
        kth = probs.topk(top_k, dim=-1).values[:, -1:]
        logits[:, 0] = kth[:, 0].to(logits.dtype)  # index 0 joins the K-th value's tie group
    weights, indices = _run(implementation, logits, top_k)
    probs = torch.nn.functional.softmax(logits.float(), dim=-1)
    for row in range(min(num_tokens, 8)):
        groups = {}
        for pos, expert in enumerate(indices[row].tolist()):
            groups.setdefault(probs[row, expert].item(), []).append(expert)
        for members in groups.values():
            assert members == sorted(members), f"tie group not ascending: {members}"
    ref_vals = probs.topk(top_k, dim=-1).values
    got_vals = probs.gather(1, indices.long())
    assert_close(got_vals, ref_vals, rtol=0, atol=0, name="tie value multiset")


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
def test_moe_router_topk_extreme_logits(accuracy_backend):
    implementation, _, device = accuracy_backend
    logits = torch.zeros(64, 512, dtype=torch.bfloat16, device=device)
    logits[:, 7] = 3.0e38
    logits[:, 9] = -3.0e38
    logits += torch.randn(64, 512, device=device).to(dtype=logits.dtype)
    weights, indices = _run(implementation, logits, 10)
    assert indices[0, 0].item() == 7
    assert float(weights.float().max()) > 0.99


@pytest.mark.api("functions.moe_router_topk")
@pytest.mark.accuracy
def test_moe_router_topk_strided_rows(accuracy_backend):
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
    ref_weights, ref_indices = F.moe_router_topk(logits, 10, implementation="torch")
    assert weights.shape == ref_weights.shape and weights.dtype == ref_weights.dtype
    assert indices.shape == ref_indices.shape and indices.dtype == ref_indices.dtype


@pytest.mark.api("functions.moe_router_topk")
def test_moe_router_topk_rejects_requires_grad(accuracy_backend):
    implementation, _, device = accuracy_backend
    logits = torch.randn(64, 512, dtype=torch.bfloat16, device=device, requires_grad=True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        F.moe_router_topk(logits, 10, implementation=implementation)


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
    implementation, _, device = accuracy_backend
    logits = _logits(num_tokens, 512, torch.bfloat16, device, seed=31)
    w1, i1 = F.moe_router_topk(logits, 10, implementation=implementation)
    w2, i2 = F.moe_router_topk(logits, 10, implementation=implementation)
    assert torch.equal(w1.cpu(), w2.cpu()) and torch.equal(i1.cpu(), i2.cpu())


@pytest.mark.api("functions.moe_router_topk")
def test_moe_router_topk_dispatch_paths(accuracy_backend, monkeypatch):
    import triton

    import mojo_opset.kernels.npu_a5_triton.moe_router_topk as provider

    implementation, target, device = accuracy_backend
    if target != "npu.a5" or implementation not in (None, "triton"):
        pytest.skip("launch recorder targets the A5 provider module")
    launches = []

    class Recorder:
        def __getitem__(self, grid):
            def record(*args, **kwargs):
                # positional: (logits, row_stride, weights, w_stride, indices, i_stride, num_rows, num_experts, top_k)
                launches.append((tuple(grid), args[1], args[7], args[8]))

            return record

    monkeypatch.setattr(provider, "_moe_router_topk_kernel", Recorder())
    properties = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
    cores = int(properties["num_vectorcore"])

    for num_tokens in (1, 15, 16, 17, cores, cores * 2):
        logits = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
        F.moe_router_topk(logits, 10, implementation=implementation)
    # (1, 15, 16, 17, cores) -> one program per token; 2 * cores -> R = 2, full grid.
    expected = [1, 15, 16, 17, cores, cores]
    assert [la[0][0] for la in launches] == expected, launches
    assert all(la[1] == 512 and la[2] == 512 and la[3] == 10 for la in launches)

    # Strided rows launch directly: the recorded row stride is the padded view's stride, and
    # a .contiguous() copy at the entry would collapse it to num_experts.
    backing = torch.randn(16, 512 + 16, dtype=torch.bfloat16, device=device)
    strided = backing[:, :512]
    assert strided.stride(0) == 528 and strided.stride(1) == 1
    F.moe_router_topk(strided, 10, implementation=implementation)
    assert launches[-1] == ((16,), 528, 512, 10), launches[-1]


@pytest.mark.api("functions.moe_router_topk")
def test_moe_router_topk_dispatch_paths_a2(accuracy_backend, monkeypatch):
    import triton

    import mojo_opset.kernels.npu_a2_triton.moe_router_topk as provider

    implementation, target, device = accuracy_backend
    if target != "npu.a2" or implementation not in (None, "triton"):
        pytest.skip("launch recorder targets the A2 provider module")
    launches = []

    class Recorder:
        def __getitem__(self, grid):
            def record(*args, **kwargs):
                # positional: (logits, row_stride, weights, w_stride, indices, i_stride, num_rows, num_experts, top_k)
                launches.append((tuple(grid), args[1], args[7], args[8]))

            return record

    monkeypatch.setattr(provider, "_moe_router_topk_kernel", Recorder())
    properties = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
    cores = int(properties["num_vectorcore"])

    for num_tokens in (1, cores, cores * 2):
        logits = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
        F.moe_router_topk(logits, 10, implementation=implementation)
        assert launches[-1][0][0] <= cores, launches[-1]
        assert launches[-1][1] == 512, launches[-1]

    # Same stride assertion as the A5 recorder: a padded row-strided view reaches the kernel
    # with its real row stride instead of a contiguous re-pack.
    backing = torch.randn(16, 512 + 16, dtype=torch.bfloat16, device=device)
    strided = backing[:, :512]
    assert strided.stride(0) == 528 and strided.stride(1) == 1
    F.moe_router_topk(strided, 10, implementation=implementation)
    assert launches[-1] == ((16,), 528, 512, 10), launches[-1]
    assert all(la[2] == 512 and la[3] == 10 for la in launches)


@pytest.mark.api("functions.moe_router_topk")
def test_moe_router_topk_fake_metadata(accuracy_backend):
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
    implementation, target, device = accuracy_backend
    if not target.startswith("npu.") or implementation == "torch":
        pytest.skip("NPU Triton compile contract")
    implementation = implementation or "triton"
    # Compilation cannot load a kernel binding: preload it like the other operators' compile tests.
    preload("moe_router_topk", implementation=implementation)
    logits = torch.randn(256, 512, dtype=torch.bfloat16, device=device)

    def run(x):
        return F.moe_router_topk(x, 10, implementation=implementation)

    weights, indices = compile_fullgraph(run, backend=backend)(logits)
    expected = F.moe_router_topk(logits, 10, implementation="torch")
    assert torch.equal(indices.cpu(), expected[1].cpu())
    assert_close(weights.cpu(), expected[0].cpu(), name="weights")
