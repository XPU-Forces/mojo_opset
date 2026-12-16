"""Tests for functions.flash_attention_score."""

from functools import partial

import pytest
import torch

from mojo_opset import Target
from mojo_opset import functions as F
from mojo_opset import preload
from mojo_opset.functions._dispatch import resolve_implementation
from tests._checks import assert_close
from tests._checks import assert_repeatable

GQA_CASES = [(24, 4), (32, 4), (8, 2), (4, 1), (1, 1)]
LAYOUTS = ["BNSD", "BSND"]
DTYPES = [torch.float16, torch.bfloat16]


def _qkv(layout, batch, n_q, n_kv, s_q, s_kv, head_dim, dtype, device, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if layout == "BNSD":
        q_shape = (batch, n_q, s_q, head_dim)
        kv_shape = (batch, n_kv, s_kv, head_dim)
    else:
        q_shape = (batch, s_q, n_q, head_dim)
        kv_shape = (batch, s_kv, n_kv, head_dim)
    q = torch.randn(q_shape, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)
    k = torch.randn(kv_shape, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)
    v = torch.randn(kv_shape, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)
    return q, k, v


def _call(q, k, v, n_q, layout, sparse, implementation, stats=True):
    return F.flash_attention_score(
        q,
        k,
        v,
        head_num=n_q,
        input_layout=layout,
        sparse_mode=sparse,
        return_softmax_stats=stats,
        implementation=implementation,
    )


@pytest.mark.api("functions.flash_attention_score")
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("sparse", [0, 3])
@pytest.mark.parametrize("n_q,n_kv", GQA_CASES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.accuracy
def test_flash_attention_score_accuracy(accuracy_backend, layout, sparse, n_q, n_kv, dtype):
    implementation, _, device = accuracy_backend
    q, k, v = _qkv(layout, 1, n_q, n_kv, 32, 32, 64, dtype, device, seed=17)
    actual = _call(q, k, v, n_q, layout, sparse, implementation)
    expected = _call(q, k, v, n_q, layout, sparse, "torch")
    assert_close(actual[0], expected[0], dtype, name="attention_out")
    assert_close(actual[1], expected[1], torch.float32, rtol=1e-4, atol=1e-4, name="softmax_max")
    assert_close(actual[2], expected[2], torch.float32, rtol=5e-3, atol=5e-3, name="softmax_sum")


@pytest.mark.api("functions.flash_attention_score")
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("sparse", [0, 3])
@pytest.mark.bitwise
def test_flash_attention_score_bitwise(accuracy_backend, layout, sparse):
    implementation, _, device = accuracy_backend
    q, k, v = _qkv(layout, 2, 4, 1, 32, 32, 64, torch.bfloat16, device, seed=23)
    function = partial(
        F.flash_attention_score,
        head_num=4,
        input_layout=layout,
        sparse_mode=sparse,
        return_softmax_stats=True,
        implementation=implementation,
    )
    assert_repeatable(function, (q, k, v), backward=False)


@pytest.mark.api("functions.flash_attention_score")
@pytest.mark.accuracy
def test_flash_attention_score_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    selected = implementation or resolve_implementation("flash_attention_score", Target.parse(target))
    if selected != "catlass":
        pytest.skip("only the CATLASS provider exposes a fake-registered custom op")
    preload("flash_attention_score", implementation="catlass", target=target)
    from mojo_opset.kernels.npu_a5_catlass.flash_attention_score import flash_attention_score_fwd

    cases = [
        (
            torch.empty(1, 4, 32, 64, device=device, dtype=torch.float16),
            torch.empty(1, 1, 32, 64, device=device, dtype=torch.float16),
            0,
        ),
        (
            torch.empty(1, 32, 4, 64, device=device, dtype=torch.float16),
            torch.empty(1, 32, 1, 64, device=device, dtype=torch.float16),
            3,
        ),
    ]
    for query, key, layout in cases:
        value = torch.empty_like(key)
        torch.library.opcheck(
            flash_attention_score_fwd,
            (query, key, value, None, 0.125, 4, layout, 0),
            test_utils=("test_faketensor",),
        )


@pytest.mark.api("functions.flash_attention_score")
@pytest.mark.accuracy
def test_flash_attention_score_batch_invariant(accuracy_backend):
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    num_seqs, batch, n_q, n_kv, seq_len, head_dim = 320, 8, 24, 4, 512, 128
    # Range 32..512 with mean around 150, as specified by the customer case.
    lengths = (32 + (seq_len - 32) * torch.rand(num_seqs).pow(3)).long()
    lengths = lengths.clamp(32, seq_len)

    q = torch.randn(num_seqs, n_q, seq_len, head_dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(num_seqs, n_kv, seq_len, head_dim, dtype=torch.bfloat16, device=device)
    v = torch.randn(num_seqs, n_kv, seq_len, head_dim, dtype=torch.bfloat16, device=device)
    for index, length in enumerate(lengths.tolist()):
        q[index, :, length:, :] = 0
        k[index, :, length:, :] = 0
        v[index, :, length:, :] = 0

    reference = None
    seen = set()
    generator = torch.Generator(device="cpu").manual_seed(2026)
    for _ in range(10):
        order = torch.randperm(num_seqs, generator=generator)
        if reference is None:
            reference = {
                "out": torch.empty_like(q),
                "max": torch.empty((num_seqs, n_q, seq_len, 8), dtype=torch.float32, device=device),
                "sum": torch.empty((num_seqs, n_q, seq_len, 8), dtype=torch.float32, device=device),
            }
        indices_device = order.to(device)
        for start in range(0, num_seqs, batch):
            indices = order[start : start + batch]
            device_indices = indices_device[start : start + batch]
            out, smax, ssum = F.flash_attention_score(
                q[device_indices],
                k[device_indices],
                v[device_indices],
                head_num=n_q,
                input_layout="BNSD",
                sparse_mode=3,
                return_softmax_stats=True,
                implementation=implementation,
            )
            for offset, sequence in enumerate(indices.tolist()):
                length = int(lengths[sequence])
                if sequence in seen:
                    assert torch.equal(out[offset, :, :length], reference["out"][sequence, :, :length])
                    assert torch.equal(smax[offset, :, :length], reference["max"][sequence, :, :length])
                    assert torch.equal(ssum[offset, :, :length], reference["sum"][sequence, :, :length])
                else:
                    reference["out"][sequence, :, :length] = out[offset, :, :length]
                    reference["max"][sequence, :, :length] = smax[offset, :, :length]
                    reference["sum"][sequence, :, :length] = ssum[offset, :, :length]
                    seen.add(sequence)


@pytest.mark.api("functions.flash_attention_score")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_layout": "BSH"},
        {"input_layout": "TND"},
        {"input_layout": "NOPE"},
        {"sparse_mode": 1},
        {"sparse_mode": 2},
    ],
)
def test_flash_attention_score_rejects_unsupported_layout_or_sparse(accuracy_backend, kwargs):
    implementation, _, device = accuracy_backend
    q, k, v = _qkv("BNSD", 1, 4, 1, 8, 8, 64, torch.float16, device)
    with pytest.raises(ValueError):
        F.flash_attention_score(q, k, v, head_num=4, implementation=implementation, **kwargs)


@pytest.mark.api("functions.flash_attention_score")
@pytest.mark.accuracy
def test_flash_attention_score_rejects_bad_shapes_and_dtypes(accuracy_backend):
    implementation, _, device = accuracy_backend
    q, k, v = _qkv("BNSD", 1, 4, 1, 8, 8, 80, torch.float16, device)
    with pytest.raises(ValueError, match="multiple of 16"):
        F.flash_attention_score(q[..., :65], k[..., :65], v[..., :65], head_num=4, implementation=implementation)
    with pytest.raises(ValueError, match="divisible"):
        F.flash_attention_score(
            q, k.expand(1, 3, 8, 80), v.expand(1, 3, 8, 80), head_num=4, implementation=implementation
        )
    with pytest.raises(ValueError, match="empty"):
        F.flash_attention_score(q[:, :, :0], k[:, :, :0], v[:, :, :0], head_num=4, implementation=implementation)
    with pytest.raises(ValueError, match="float16 and bfloat16"):
        F.flash_attention_score(q.float(), k.float(), v.float(), head_num=4, implementation=implementation)
    with pytest.raises(ValueError, match="atten_mask"):
        F.flash_attention_score(
            q, k, v, atten_mask=torch.zeros(8, 8, device=device), head_num=4, implementation=implementation
        )
    with pytest.raises(ValueError, match="at most 128"):
        wide = torch.empty(1, 4, 8, 144, device=device, dtype=torch.float16)
        F.flash_attention_score(wide, wide[:, :1], wide[:, :1], head_num=4, implementation=implementation)


@pytest.mark.api("functions.flash_attention_score")
@pytest.mark.accuracy
def test_flash_attention_score_autograd(accuracy_backend):
    implementation, _, device = accuracy_backend
    q, k, v = _qkv("BNSD", 1, 4, 1, 8, 8, 64, torch.bfloat16, device, seed=51)
    q1, k1, v1 = q.clone().requires_grad_(), k.clone().requires_grad_(), v.clone().requires_grad_()
    out = F.flash_attention_score(
        q1, k1, v1, head_num=4, input_layout="BNSD", sparse_mode=3, implementation=implementation
    )
    out.float().sum().backward()

    q2, k2, v2 = q.clone().requires_grad_(), k.clone().requires_grad_(), v.clone().requires_grad_()
    ref = F.flash_attention_score(q2, k2, v2, head_num=4, input_layout="BNSD", sparse_mode=3, implementation="torch")
    ref.float().sum().backward()

    assert_close(q1.grad, q2.grad, torch.bfloat16, name="dq")
    assert_close(k1.grad, k2.grad, torch.bfloat16, name="dk")
    assert_close(v1.grad, v2.grad, torch.bfloat16, name="dv")
