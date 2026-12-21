"""Comprehensive tests for SWA extensions (head_dim=256, softcap, tied KV, swa_infer)."""

from functools import partial

import pytest
import torch

from mojo_opset import functions as F
from tests._checks import assert_close
from tests._checks import assert_repeatable
from tests._checks import check_dual_reference
from tests._compile import compile_fullgraph
from tests._fixtures import check_swa_case


def _require_a5_or_torch(accuracy_backend, selected: str) -> None:
    _, target, _ = accuracy_backend
    if selected != "torch" and not (selected in ("triton", "native") and target.startswith("npu.a5")):
        pytest.skip("SWA extensions (head_dim=256, softcap) target A5 Triton/Native and Torch")


def _fp64_swa_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lengths: list[tuple[int, int]],
    *,
    local_window: int | None,
    global_window: int | None,
    interleave: bool,
    softmax_scale: float,
    softcap: float,
    grad_out: torch.Tensor | None = None,
):
    q_ref = q.detach().cpu().double().requires_grad_(grad_out is not None)
    k_ref = k.detach().cpu().double().requires_grad_(grad_out is not None)
    v_ref = v.detach().cpu().double().requires_grad_(grad_out is not None)

    q_heads, kv_heads = q.shape[1], k.shape[1]
    head_idx = torch.arange(q_heads)
    head_idx = head_idx % kv_heads if interleave else head_idx // (q_heads // kv_heads)

    full_causal = local_window is None and global_window is None
    gw = 0 if global_window is None else global_window

    q_off = 0
    kv_off = 0
    outs = []
    for q_len, kv_len in lengths:
        if q_len == 0:
            kv_off += kv_len
            continue
        qi = q_ref[q_off : q_off + q_len].transpose(0, 1)
        ki = k_ref[kv_off : kv_off + kv_len][:, head_idx].transpose(0, 1)
        vi = v_ref[kv_off : kv_off + kv_len][:, head_idx].transpose(0, 1)
        q_pos = torch.arange(q_len)[:, None] + (kv_len - q_len)
        k_pos = torch.arange(kv_len)[None, :]
        if full_causal:
            mask = k_pos <= q_pos
        else:
            local_ok = (k_pos >= q_pos - local_window) if local_window is not None else torch.zeros_like(k_pos, dtype=torch.bool)
            mask = (k_pos <= q_pos) & ((k_pos < gw) | local_ok)
        scores = (qi @ ki.transpose(-1, -2)) * softmax_scale
        if softcap > 0.0:
            scores = softcap * torch.tanh(scores / softcap)
        probs = scores.masked_fill(~mask, -torch.inf).softmax(-1)
        outs.append((probs @ vi).transpose(0, 1))
        q_off += q_len
        kv_off += kv_len

    expected = torch.cat(outs, dim=0) if outs else torch.empty_like(q_ref)
    if grad_out is None:
        return expected
    expected.backward(grad_out.detach().cpu().double())
    return expected, q_ref.grad, k_ref.grad, v_ref.grad


@pytest.mark.api("functions.swa")
@pytest.mark.accuracy
@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("heads", [(4, 2), (2, 1), (1, 1), (8, 2)])
@pytest.mark.parametrize("softcap", [0.0, 2.0, 50.0])
@pytest.mark.parametrize("interleave", [False, True])
@pytest.mark.parametrize("output_f32", [False, True])
def test_swa_head_configs_and_softcap(
    accuracy_backend, dim, heads, softcap, interleave, output_f32
):
    implementation, _, device = accuracy_backend
    q_heads, kv_heads = heads
    if q_heads == kv_heads and interleave:
        pytest.skip("AABB and ABAB are identical when Hq == Hkv")
    selected = check_swa_case(
        accuracy_backend,
        dtype=torch.bfloat16,
        dim=dim,
        interleave=interleave,
        output_f32=output_f32,
        windows=(128, 0),
    )
    _require_a5_or_torch(accuracy_backend, selected)

    torch.manual_seed(101 + dim + q_heads * 7 + int(softcap))
    lengths = [(97, 97), (161, 161)]
    total = sum(x for x, _ in lengths)
    cu = torch.tensor([0, 97, 258], dtype=torch.int32, device=device)
    inputs = tuple(
        torch.randn(total, h, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
        for h in (q_heads, kv_heads, kv_heads)
    )
    options = dict(
        is_causal=True,
        local_window_size=128,
        global_window_size=0,
        softmax_scale=dim**-0.5,
        gqa_interleave=interleave,
        output_f32=output_f32,
        softcap=softcap,
    )
    check_dual_reference(
        lambda q_in, k_in, v_in, *, implementation: F.swa(
            q_in, k_in, v_in, cu, cu, implementation=implementation, **options
        ),
        inputs,
        implementation=implementation,
        tier=2,
    )


@pytest.mark.api("functions.swa")
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "local_window,global_window,lengths",
    [
        (0, 0, [(65, 65), (129, 193)]),
        (31, 0, [(129, 129), (195, 259)]),
        (63, 4, [(128, 256), (131, 300)]),
        (64, 33, [(193, 257)]),
        (256, 0, [(321, 321), (190, 260)]),
        (256, 64, [(300, 512)]),
        (None, 16, [(129, 193)]),
        (None, None, [(130, 194)]),
        (128, 0, [(0, 0), (129, 129), (0, 64), (95, 160)]),
    ],
)
@pytest.mark.parametrize("softcap", [0.0, 2.0, 30.0])
def test_swa_d256_windows_and_varlen_fp64(
    accuracy_backend, local_window, global_window, lengths, softcap
):
    implementation, _, device = accuracy_backend
    selected = check_swa_case(
        accuracy_backend,
        dtype=torch.bfloat16,
        dim=256,
        output_f32=True,
        windows=(local_window, global_window),
    )
    _require_a5_or_torch(accuracy_backend, selected)

    gen = torch.Generator().manual_seed(2026)
    q_heads, kv_heads, dim = 4, 2, 256
    total_q = sum(ql for ql, _ in lengths)
    total_kv = sum(kl for _, kl in lengths)
    q_cpu = torch.randn(total_q, q_heads, dim, generator=gen, dtype=torch.bfloat16)
    k_cpu = torch.randn(total_kv, kv_heads, dim, generator=gen, dtype=torch.bfloat16)
    v_cpu = torch.randn(total_kv, kv_heads, dim, generator=gen, dtype=torch.bfloat16)
    dout_cpu = torch.randn(total_q, q_heads, dim, generator=gen, dtype=torch.bfloat16)

    scale = dim**-0.5
    exp_out, exp_dq, exp_dk, exp_dv = _fp64_swa_oracle(
        q_cpu,
        k_cpu,
        v_cpu,
        lengths,
        local_window=local_window,
        global_window=global_window,
        interleave=False,
        softmax_scale=scale,
        softcap=softcap,
        grad_out=dout_cpu,
    )

    cu_q_t = torch.tensor([0, *(ql for ql, _ in lengths)], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    cu_kv_t = torch.tensor([0, *(kl for _, kl in lengths)], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)

    q = q_cpu.to(device).requires_grad_()
    k = k_cpu.to(device).requires_grad_()
    v = v_cpu.to(device).requires_grad_()
    actual = F.swa(
        q, k, v, cu_q_t, cu_kv_t,
        is_causal=True, local_window_size=local_window, global_window_size=global_window,
        softmax_scale=scale, gqa_interleave=False, output_f32=True, softcap=softcap,
        implementation=implementation,
    )
    actual.backward(dout_cpu.to(device))

    for name, got, ref in (
        ("output", actual, exp_out),
        ("dQ", q.grad, exp_dq),
        ("dK", k.grad, exp_dk),
        ("dV", v.grad, exp_dv),
    ):
        got_f64 = got.detach().cpu().double()
        assert_close(got_f64, ref, atol=2.5e-2, rtol=2.5e-2, name=name)
        if ref.norm() > 0:
            assert (got_f64 - ref).norm() / ref.norm() < 0.015, name


@pytest.mark.api("functions.swa")
@pytest.mark.accuracy
@pytest.mark.parametrize("tokens,heads", [(4096, (4, 2)), (8192, (2, 1)), (4096, (1, 1))])
@pytest.mark.parametrize("softcap", [0.0, 2.0, 50.0])
def test_swa_d256_long_seq_chunk_schedule(accuracy_backend, tokens, heads, softcap):
    implementation, _, device = accuracy_backend
    selected = check_swa_case(
        accuracy_backend, dtype=torch.bfloat16, dim=256, output_f32=True, windows=(256, 0)
    )
    _require_a5_or_torch(accuracy_backend, selected)
    if device != "npu" or selected == "torch":
        pytest.skip("long sequence schedule test targets NPU kernels")

    torch.manual_seed(77)
    q_heads, kv_heads = heads
    dim = 256
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    q = torch.randn(tokens, q_heads, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(tokens, kv_heads, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(tokens, kv_heads, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn_like(q)

    options = dict(
        local_window_size=256,
        global_window_size=0,
        softmax_scale=dim**-0.5,
        output_f32=True,
        softcap=softcap,
    )
    q_ref, k_ref, v_ref = (t.detach().clone().requires_grad_() for t in (q, k, v))
    out = F.swa(q, k, v, cu, cu, implementation=implementation, **options)
    out_ref = F.swa(q_ref, k_ref, v_ref, cu, cu, implementation="torch", **options)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), dout)

    assert_close(out, out_ref, rtol=3e-2, atol=3e-2, name="out")
    assert_close(dq, dq_ref, rtol=4e-2, atol=5e-2, name="dq")
    assert_close(dk, dk_ref, rtol=4e-2, atol=5e-2, name="dk")
    assert_close(dv, dv_ref, rtol=4e-2, atol=5e-2, name="dv")


@pytest.mark.api("functions.swa")
@pytest.mark.accuracy
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("softcap", [2.0, 50.0])
def test_swa_tied_kv(accuracy_backend, compiled, softcap):
    implementation, _, device = accuracy_backend
    selected = check_swa_case(
        accuracy_backend, dtype=torch.bfloat16, dim=256, output_f32=True, windows=(128, 0)
    )
    _require_a5_or_torch(accuracy_backend, selected)

    torch.manual_seed(314)
    tokens, q_heads, kv_heads, dim = 193, 4, 2, 256
    cu = torch.tensor([0, 65, tokens], dtype=torch.int32, device=device)
    q = torch.randn(tokens, q_heads, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn(tokens, kv_heads, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn_like(q)

    def run_tied(q_in, kv_in):
        return F.swa(
            q_in,
            kv_in,
            kv_in,
            cu,
            cu,
            local_window_size=128,
            global_window_size=0,
            output_f32=True,
            softcap=softcap,
            implementation=implementation,
        )

    try:
        fn = compile_fullgraph(run_tied) if compiled else run_tied
        out = fn(q, kv)
        dq, dkv = torch.autograd.grad(out, (q, kv), dout)

        exp_out, exp_dq, exp_dk, exp_dv = _fp64_swa_oracle(
            q,
            kv,
            kv,
            [(65, 65), (tokens - 65, tokens - 65)],
            local_window=128,
            global_window=0,
            interleave=False,
            softmax_scale=dim**-0.5,
            softcap=softcap,
            grad_out=dout,
        )
        exp_dkv = exp_dk + exp_dv

        assert torch.isfinite(out).all()
        assert torch.isfinite(dq).all() and torch.isfinite(dkv).all()
        assert_close(out.detach().cpu().double(), exp_out, rtol=2.5e-2, atol=2.5e-2, name="tied_out")
        assert_close(dq.detach().cpu().double(), exp_dq, rtol=3e-2, atol=3e-2, name="tied_dq")
        assert_close(dkv.detach().cpu().double(), exp_dkv, rtol=3e-2, atol=4e-2, name="tied_dkv")
    finally:
        if compiled:
            torch._dynamo.reset()


@pytest.mark.api("functions.swa", "functions.swa_infer")
@pytest.mark.accuracy
def test_swa_extreme_softcap_overflow_free(accuracy_backend):
    implementation, _, device = accuracy_backend
    selected = check_swa_case(
        accuracy_backend, dtype=torch.bfloat16, dim=256, output_f32=True, windows=(128, 0)
    )
    _require_a5_or_torch(accuracy_backend, selected)

    torch.manual_seed(2718)
    tokens, q_heads, kv_heads, dim = 129, 4, 2, 256
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    # 500x scale drives |2 * score * scale / softcap| >> 88.7 (FP32 exp overflow threshold).
    q = (torch.randn(tokens, q_heads, dim, device=device, dtype=torch.bfloat16) * 500.0).requires_grad_()
    k = (torch.randn(tokens, kv_heads, dim, device=device, dtype=torch.bfloat16) * 10.0).requires_grad_()
    v = torch.randn(tokens, kv_heads, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn_like(q)

    out = F.swa(
        q, k, v, cu, cu,
        local_window_size=128, global_window_size=0, output_f32=True, softcap=5.0,
        implementation=implementation,
    )
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
    out_inf = F.swa_infer(
        q.detach(), k.detach(), v.detach(), cu, cu,
        local_window_size=128, global_window_size=0, softcap=5.0,
        implementation=implementation,
    )
    exp_out, exp_dq, exp_dk, exp_dv = _fp64_swa_oracle(
        q, k, v, [(tokens, tokens)],
        local_window=128, global_window=0, interleave=False,
        softmax_scale=dim**-0.5, softcap=5.0, grad_out=dout,
    )
    assert torch.isfinite(out).all() and torch.isfinite(out_inf).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()
    assert_close(out.detach().cpu().double(), exp_out, rtol=2.5e-2, atol=2.5e-2, name="extreme_out")
    assert_close(out_inf.detach().cpu().double(), exp_out, rtol=2.5e-2, atol=2.5e-2, name="extreme_inf")
    assert_close(dq.detach().cpu().double(), exp_dq, rtol=2.5e-2, atol=2.5e-2, name="extreme_dq")
    assert_close(dk.detach().cpu().double(), exp_dk, rtol=2.5e-2, atol=2.5e-2, name="extreme_dk")
    assert_close(dv.detach().cpu().double(), exp_dv, rtol=2.5e-2, atol=2.5e-2, name="extreme_dv")


@pytest.mark.api("functions.swa")
@pytest.mark.accuracy
@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("tokens", [65, 127, 129])
def test_swa_backward_kv_tail_canary_no_oob(accuracy_backend, dim, tokens):
    implementation, _, device = accuracy_backend
    selected = check_swa_case(
        accuracy_backend, dtype=torch.bfloat16, dim=dim, output_f32=True, windows=(128, 0)
    )
    _require_a5_or_torch(accuracy_backend, selected)

    torch.manual_seed(2718 + dim + tokens)
    q_heads, kv_heads = 4, 2
    canary_rows = 128
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=device)

    def _alloc_with_nan_canary(rows: int, heads: int, scale: float = 1.0, requires_grad: bool = True):
        buf = torch.full(
            (rows + canary_rows, heads, dim),
            float("nan"),
            device=device,
            dtype=torch.bfloat16,
        )
        buf[:rows].copy_(torch.randn(rows, heads, dim, device=device, dtype=torch.bfloat16) * scale)
        return buf.narrow(0, 0, rows).detach().requires_grad_(requires_grad)

    q = _alloc_with_nan_canary(tokens, q_heads)
    k = _alloc_with_nan_canary(tokens, kv_heads)
    v = _alloc_with_nan_canary(tokens, kv_heads)
    dout = _alloc_with_nan_canary(tokens, q_heads, requires_grad=False)

    out = F.swa(
        q, k, v, cu, cu,
        local_window_size=128, global_window_size=0, output_f32=True, softcap=5.0,
        implementation=implementation,
    )
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
    exp_out, exp_dq, exp_dk, exp_dv = _fp64_swa_oracle(
        q, k, v, [(tokens, tokens)],
        local_window=128, global_window=0, interleave=False,
        softmax_scale=dim**-0.5, softcap=5.0, grad_out=dout,
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()
    assert_close(out.detach().cpu().double(), exp_out, rtol=2.5e-2, atol=2.5e-2, name="canary_out")
    assert_close(dq.detach().cpu().double(), exp_dq, rtol=2.5e-2, atol=2.5e-2, name="canary_dq")
    assert_close(dk.detach().cpu().double(), exp_dk, rtol=2.5e-2, atol=2.5e-2, name="canary_dk")
    assert_close(dv.detach().cpu().double(), exp_dv, rtol=2.5e-2, atol=2.5e-2, name="canary_dv")


@pytest.mark.api("functions.swa", "functions.swa_infer")
@pytest.mark.accuracy
def test_swa_empty_tokens(accuracy_backend):
    implementation, _, device = accuracy_backend
    selected = check_swa_case(
        accuracy_backend, dtype=torch.bfloat16, dim=256, output_f32=True, windows=(128, 0)
    )
    _require_a5_or_torch(accuracy_backend, selected)

    cu = torch.tensor([0, 0], dtype=torch.int32, device=device)
    q = torch.empty(0, 4, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.empty(0, 2, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.empty(0, 2, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    out = F.swa(
        q, k, v, cu, cu, local_window_size=128, global_window_size=0, softcap=50.0, implementation=implementation
    )
    assert out.shape == (0, 4, 256)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), torch.empty_like(out))
    assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape

    out_inf = F.swa_infer(
        q.detach(), k.detach(), v.detach(), cu, cu,
        local_window_size=128, global_window_size=0, softcap=50.0, implementation=implementation,
    )
    assert out_inf.shape == (0, 4, 256)


@pytest.mark.api("functions.swa_infer")
@pytest.mark.accuracy
@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("heads", [(4, 2), (2, 1), (1, 1)])
@pytest.mark.parametrize("softcap", [0.0, 2.0, 50.0])
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ([129, 257], [129, 257]),
        ([1, 1, 1], [1, 64, 515]),
        ([65, 1], [320, 1025]),
    ],
)
def test_swa_infer_prefill_and_decode(
    accuracy_backend, operator_test, dim, heads, softcap, q_lens, kv_lens
):
    implementation, _, device = accuracy_backend
    _require_a5_or_torch(accuracy_backend, operator_test["swa_infer"])

    torch.manual_seed(99 + dim)
    q_heads, kv_heads = heads
    cq = torch.tensor([0, *q_lens], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    ck = torch.tensor([0, *kv_lens], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    q = torch.randn(sum(q_lens), q_heads, dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(sum(kv_lens), kv_heads, dim, device=device, dtype=torch.bfloat16)
    v = torch.randn(sum(kv_lens), kv_heads, dim, device=device, dtype=torch.bfloat16)

    options = dict(
        local_window_size=256,
        global_window_size=0,
        softmax_scale=dim**-0.5,
        softcap=softcap,
    )
    check_dual_reference(
        partial(F.swa_infer, **options),
        (q, k, v, cq, ck),
        implementation=implementation,
        tier=2,
        backward=False,
    )


@pytest.mark.api("functions.swa")
@pytest.mark.bitwise
@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("heads", [(4, 2), (2, 1), (1, 1)])
@pytest.mark.parametrize("global_window", [0, 4])
def test_swa_bitwise_repeatable(accuracy_backend, dim, heads, global_window):
    implementation, _, device = accuracy_backend
    selected = check_swa_case(
        accuracy_backend, dtype=torch.bfloat16, dim=dim, output_f32=True, windows=(256, global_window)
    )
    _require_a5_or_torch(accuracy_backend, selected)

    q_heads, kv_heads = heads
    cq = torch.tensor([0, 129, 320], dtype=torch.int32, device=device)
    ck = torch.tensor([0, 193, 450], dtype=torch.int32, device=device)
    inputs = tuple(
        torch.randn(tokens, h, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
        for tokens, h in ((320, q_heads), (450, kv_heads), (450, kv_heads))
    )
    kwargs = dict(
        is_causal=True,
        local_window_size=256,
        global_window_size=global_window,
        output_f32=True,
        softcap=50.0,
    )
    assert_repeatable(partial(F.swa, implementation=implementation, **kwargs), (*inputs, cq, ck))
