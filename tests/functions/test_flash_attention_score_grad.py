"""Tests for functions.flash_attention_score_grad and autograd integration."""

import pytest
import torch

from mojo_opset import Target
from mojo_opset import functions as F
from mojo_opset import preload
from mojo_opset.functions._dispatch import resolve_implementation
from tests._checks import assert_close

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


def _grad(q, k, v, dy, smax, ssum, out, n_q, layout, sparse, implementation):
    return F.flash_attention_score_grad(
        q,
        k,
        v,
        dy,
        softmax_max=smax,
        softmax_sum=ssum,
        attention_in=out,
        scale_value=q.shape[-1] ** -0.5,
        head_num=n_q,
        input_layout=layout,
        keep_prob=1.0,
        sparse_mode=sparse,
        implementation=implementation,
    )


@pytest.mark.api("functions.flash_attention_score_grad")
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("sparse", [0, 3])
@pytest.mark.parametrize("n_q,n_kv", GQA_CASES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.accuracy
def test_flash_attention_score_grad_accuracy(accuracy_backend, layout, sparse, n_q, n_kv, dtype):
    implementation, _, device = accuracy_backend
    q, k, v = _qkv(layout, 1, n_q, n_kv, 16, 16, 64, dtype, device, seed=31)
    dy = torch.randn_like(q)
    out, smax, ssum = F.flash_attention_score(
        q,
        k,
        v,
        head_num=n_q,
        input_layout=layout,
        sparse_mode=sparse,
        return_softmax_stats=True,
        implementation="torch",
    )
    actual = _grad(q, k, v, dy, smax, ssum, out, n_q, layout, sparse, implementation)
    expected = _grad(q, k, v, dy, smax, ssum, out, n_q, layout, sparse, "torch")
    for name, got, want in zip(("dq", "dk", "dv"), actual, expected):
        assert_close(got, want, dtype, name=name)


@pytest.mark.api("functions.flash_attention_score_grad")
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("sparse", [0, 3])
@pytest.mark.accuracy
def test_flash_attention_score_autograd(accuracy_backend, layout, sparse):
    implementation, _, device = accuracy_backend
    q, k, v = _qkv(layout, 1, 4, 1, 16, 16, 64, torch.bfloat16, device, seed=41)
    q1, k1, v1 = q.clone().requires_grad_(), k.clone().requires_grad_(), v.clone().requires_grad_()
    out = F.flash_attention_score(
        q1, k1, v1, head_num=4, input_layout=layout, sparse_mode=sparse, implementation=implementation
    )
    out.float().sum().backward()

    q2, k2, v2 = q.clone().requires_grad_(), k.clone().requires_grad_(), v.clone().requires_grad_()
    ref = F.flash_attention_score(
        q2, k2, v2, head_num=4, input_layout=layout, sparse_mode=sparse, implementation="torch"
    )
    ref.float().sum().backward()

    assert_close(q1.grad, q2.grad, torch.bfloat16, name="dq")
    assert_close(k1.grad, k2.grad, torch.bfloat16, name="dk")
    assert_close(v1.grad, v2.grad, torch.bfloat16, name="dv")


@pytest.mark.api("functions.flash_attention_score_grad")
@pytest.mark.accuracy
def test_flash_attention_score_grad_fake_metadata(accuracy_backend):
    implementation, target, device = accuracy_backend
    selected = implementation or resolve_implementation("flash_attention_score_grad", Target.parse(target))
    if selected != "catlass":
        pytest.skip("only the CATLASS provider exposes a fake-registered custom op")
    preload("flash_attention_score_grad", implementation="catlass", target=target)
    from mojo_opset.kernels.npu_a5_catlass.flash_attention_score_grad import flash_attention_score_grad_fwd

    q = torch.empty(1, 4, 16, 64, device=device, dtype=torch.float16)
    k = torch.empty(1, 1, 16, 64, device=device, dtype=torch.float16)
    v = torch.empty_like(k)
    dy = torch.empty_like(q)
    out = torch.empty_like(q)
    smax = torch.empty(1, 4, 16, 8, device=device, dtype=torch.float32)
    ssum = torch.empty_like(smax)
    torch.library.opcheck(
        flash_attention_score_grad_fwd,
        (dy, q, k, v, out, smax, ssum, 0.125, 4, 0, 0, 1.0, None),
        test_utils=("test_faketensor",),
    )


@pytest.mark.api("functions.flash_attention_score_grad")
@pytest.mark.accuracy
def test_flash_attention_score_grad_batch_invariant(accuracy_backend):
    implementation, _, device = accuracy_backend
    torch.manual_seed(0)
    num_seqs, batch, n_q, n_kv, seq_len, head_dim = 64, 4, 24, 4, 512, 128
    lengths = (64 + (seq_len - 64) * torch.rand(num_seqs).pow(2)).long().clamp(64, seq_len)
    q = torch.randn(num_seqs, n_q, seq_len, head_dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(num_seqs, n_kv, seq_len, head_dim, dtype=torch.bfloat16, device=device)
    v = torch.randn(num_seqs, n_kv, seq_len, head_dim, dtype=torch.bfloat16, device=device)
    dy = torch.randn_like(q)
    for index, length in enumerate(lengths.tolist()):
        q[index, :, length:, :] = 0
        k[index, :, length:, :] = 0
        v[index, :, length:, :] = 0
        dy[index, :, length:, :] = 0

    reference = {"dq": torch.empty_like(q), "dk": torch.empty_like(k), "dv": torch.empty_like(k)}
    seen = set()
    generator = torch.Generator(device="cpu").manual_seed(2027)
    for _ in range(5):
        order = torch.randperm(num_seqs, generator=generator).to(device)
        for start in range(0, num_seqs, batch):
            indices = order[start : start + batch]
            cpu_indices = indices.cpu()
            qb, kb, vb, dyb = q[indices], k[indices], v[indices], dy[indices]
            out, smax, ssum = F.flash_attention_score(
                qb,
                kb,
                vb,
                head_num=n_q,
                input_layout="BNSD",
                sparse_mode=3,
                return_softmax_stats=True,
                implementation=implementation,
            )
            dq, dk, dv = _grad(qb, kb, vb, dyb, smax, ssum, out, n_q, "BNSD", 3, implementation)
            for offset, sequence in enumerate(cpu_indices.tolist()):
                length = int(lengths[sequence])
                if sequence in seen:
                    assert torch.equal(dq[offset, :, :length], reference["dq"][sequence, :, :length])
                    assert torch.equal(dk[offset, :, :length], reference["dk"][sequence, :, :length])
                    assert torch.equal(dv[offset, :, :length], reference["dv"][sequence, :, :length])
                else:
                    reference["dq"][sequence, :, :length] = dq[offset, :, :length]
                    reference["dk"][sequence, :, :length] = dk[offset, :, :length]
                    reference["dv"][sequence, :, :length] = dv[offset, :, :length]
                    seen.add(sequence)


@pytest.mark.api("functions.flash_attention_score_grad")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "mutate",
    ["keep_prob", "layout_bsh", "layout_tnd", "sparse1", "sparse2", "head_ratio", "stats_shape", "head_dim"],
)
def test_flash_attention_score_grad_rejects_invalid(accuracy_backend, mutate):
    implementation, _, device = accuracy_backend
    q, k, v = _qkv("BNSD", 1, 4, 1, 8, 8, 64, torch.float16, device)
    dy = torch.randn_like(q)
    out, smax, ssum = F.flash_attention_score(
        q,
        k,
        v,
        head_num=4,
        input_layout="BNSD",
        sparse_mode=0,
        return_softmax_stats=True,
        implementation="torch",
    )
    kwargs = dict(
        softmax_max=smax,
        softmax_sum=ssum,
        attention_in=out,
        scale_value=0.125,
        head_num=4,
        input_layout="BNSD",
        keep_prob=1.0,
        sparse_mode=0,
        implementation=implementation,
    )
    if mutate == "keep_prob":
        kwargs["keep_prob"] = 0.9
    elif mutate == "layout_bsh":
        kwargs["input_layout"] = "BSH"
    elif mutate == "layout_tnd":
        kwargs["input_layout"] = "TND"
    elif mutate == "sparse1":
        kwargs["sparse_mode"] = 1
    elif mutate == "sparse2":
        kwargs["sparse_mode"] = 2
    elif mutate == "head_ratio":
        k = torch.randn(1, 3, 8, 64, device=device, dtype=torch.float16)
        v = torch.randn_like(k)
        kwargs["softmax_max"] = torch.randn(1, 4, 8, 8, device=device, dtype=torch.float32)
        kwargs["softmax_sum"] = torch.randn_like(kwargs["softmax_max"])
    elif mutate == "stats_shape":
        kwargs["softmax_max"] = smax[..., :4]
    elif mutate == "head_dim":
        q = torch.randn(1, 4, 8, 72, device=device, dtype=torch.float16)
        k = torch.randn(1, 1, 8, 72, device=device, dtype=torch.float16)
        v = torch.randn_like(k)
        dy = torch.randn_like(q)
        kwargs["attention_in"] = q.clone()
    with pytest.raises(ValueError):
        F.flash_attention_score_grad(q, k, v, dy, **kwargs)


@pytest.mark.api("functions.flash_attention_score_grad")
@pytest.mark.accuracy
def test_flash_attention_score_grad_workspace_limit(accuracy_backend, monkeypatch):
    implementation, _, device = accuracy_backend
    q, k, v = _qkv("BNSD", 1, 4, 1, 8, 8, 64, torch.float16, device)
    dy = torch.randn_like(q)
    out, smax, ssum = F.flash_attention_score(
        q,
        k,
        v,
        head_num=4,
        input_layout="BNSD",
        sparse_mode=0,
        return_softmax_stats=True,
        implementation="torch",
    )
    monkeypatch.setenv("MOJO_CATLASS_FA_WORKSPACE_LIMIT", "1")
    with pytest.raises(ValueError, match="workspace estimate"):
        F.flash_attention_score_grad(
            q,
            k,
            v,
            dy,
            softmax_max=smax,
            softmax_sum=ssum,
            attention_in=out,
            scale_value=0.125,
            head_num=4,
            input_layout="BNSD",
            keep_prob=1.0,
            sparse_mode=0,
            implementation=implementation,
        )
