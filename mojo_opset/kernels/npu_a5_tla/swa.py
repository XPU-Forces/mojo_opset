"""A5 TLA training SWA. Keep device code out of preload and FakeTensor execution."""

import math
import threading
import weakref

from collections import OrderedDict
from contextlib import nullcontext
from itertools import groupby

import torch

_layouts = threading.local()


def _plan(cu_q_lens, cu_k_lens, tokens):
    """Coalesce adjacent equal-length sequences. An empty sequence consumes no rows."""
    offsets = cu_q_lens.tolist()
    if not offsets or offsets[0] != 0 or offsets[-1] != tokens:
        raise ValueError("SWA cumulative lengths must start at zero and end at the packed token count")
    if cu_k_lens is not cu_q_lens and cu_k_lens.tolist() != offsets:
        raise NotImplementedError("TLA SWA requires matching query and KV lengths for every sequence")
    result = []
    start = 0
    for length, group in groupby(b - a for a, b in zip(offsets, offsets[1:])):
        if length < 0:
            raise ValueError("SWA cumulative lengths must be nondecreasing")
        if length:
            batch = sum(1 for _ in group)
            end = start + batch * length
            result.append((start, end, batch))
            start = end
    return tuple(result)


def _layout(cq, ck, tokens):
    # Offset tensors are reused across layers. Cache the host plan, never device
    # tensors or activations. A weak identity check also guards against id reuse.
    if cq.is_inference() or ck.is_inference():
        return _plan(cq, ck, tokens)
    cache = getattr(_layouts, "cache", None)
    if cache is None:
        cache = _layouts.cache = OrderedDict()
    key = (id(cq), id(ck))
    version = (cq._version, ck._version, tokens)
    hit = cache.get(key)
    if hit is not None and hit[0]() is cq and hit[1]() is ck and hit[2] == version:
        cache.move_to_end(key)
        return hit[3]
    plan = _plan(cq, ck, tokens)
    if len(plan) <= 1024:
        cache[key] = (weakref.ref(cq), weakref.ref(ck), version, plan)
        cache.move_to_end(key)
        if len(cache) > 8:
            cache.popitem(last=False)
    return plan


def _device(q):
    if q.device.type != "npu":
        raise ValueError("TLA SWA expects q on an NPU")
    return nullcontext() if q.device.index == torch.npu.current_device() else torch.npu.device(q.device)


def _prepare(q, k, v, cq, ck):
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape or q.shape[0] != k.shape[0]:
        raise ValueError("TLA SWA expects packed TND self-attention with matching K and V")
    if q.shape[-1] != 128 or k.shape[-1] != 128 or not q.shape[1] or not k.shape[1] or q.shape[1] % k.shape[1]:
        raise ValueError("TLA SWA requires D=128 and Hq divisible by Hkv")
    if any(x.device != q.device or x.dtype != torch.bfloat16 or not x.is_contiguous() for x in (q, k, v)):
        raise ValueError("TLA SWA requires contiguous BF16 q, k, v on the same NPU")
    if cq.ndim != 1 or cq.shape != ck.shape or any(x.device != q.device or x.dtype != torch.int32 for x in (cq, ck)):
        raise ValueError("TLA SWA expects equal-sized 1D int32 cumulative lengths on the query device")
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("SWA requires host inspection of packed offsets and cannot replay an NPU graph")
    plan = _layout(cq, ck, q.shape[0])
    width = max(q.shape[1], 2 * k.shape[1]) * 128
    for start, end, batch in plan:
        length = (end - start) // batch
        if batch * ((length + 127) // 128) * 128 * width >= 2**31:
            raise ValueError("Padded SWA offsets must fit in int32")
    return plan


def _options(causal, window, prefix, scale, dropout_p, softcap):
    if not causal or prefix != 4 or not math.isclose(scale, 128**-0.5, rel_tol=1e-7):
        raise NotImplementedError("TLA SWA requires causal attention, four global keys and scale 1/sqrt(128)")
    if type(window) is not int or not 0 <= window < 2**30:
        raise ValueError("TLA SWA requires an explicit nonnegative local radius below 2**30")
    if dropout_p or softcap:
        raise NotImplementedError("TLA SWA does not support dropout or softcap")


def _swa_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cq: torch.Tensor,
    ck: torch.Tensor,
    window: int,
    interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    with _device(q):
        plan = _prepare(q, k, v, cq, ck)
        if not plan:
            return torch.empty_like(q), q.new_empty((q.shape[1], 0), dtype=torch.float32)
        from ._swa_kernel import forward

        if len(plan) == 1:
            return forward(q, k, v, plan[0][2], window, interleave)
        parts = [forward(q[i:j], k[i:j], v[i:j], b, window, interleave) for i, j, b in plan]
        outputs, stats = zip(*parts)
        return torch.cat(outputs), torch.cat(stats, dim=1)


_swa_fwd = torch.library.custom_op("mojo_npu_tla_a5::swa_fwd", mutates_args=())(_swa_fwd_impl)


@_swa_fwd.register_fake
def _swa_fwd_fake(q, k, v, cq, ck, window, interleave):
    return torch.empty_like(q), q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32)


def _swa_bwd_impl(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cq: torch.Tensor,
    ck: torch.Tensor,
    window: int,
    interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    with _device(q):
        plan = _prepare(q, k, v, cq, ck)
        if any(x.shape != q.shape or x.device != q.device or x.dtype != q.dtype for x in (do, out)):
            raise ValueError("Invalid output or upstream gradient")
        if (
            not out.is_contiguous()
            or not lse.is_contiguous()
            or lse.shape != (q.shape[1], q.shape[0])
            or lse.dtype != torch.float32
            or lse.device != q.device
        ):
            raise ValueError("Expected FP32 softmax_lse in [Hq,T] layout on the query device")
        if not plan:
            return torch.empty_like(q), k.new_empty((2, *k.shape))
        from ._swa_kernel import backward

        if len(plan) == 1:
            return backward(do, q, k, v, out, lse, plan[0][2], window, interleave)
        parts = [
            backward(do[i:j], q[i:j], k[i:j], v[i:j], out[i:j], lse[:, i:j].contiguous(), b, window, interleave)
            for i, j, b in plan
        ]
        dq, dkv = zip(*parts)
        return torch.cat(dq), torch.cat(dkv, dim=1)


_swa_bwd = torch.library.custom_op("mojo_npu_tla_a5::swa_bwd", mutates_args=())(_swa_bwd_impl)


@_swa_bwd.register_fake
def _swa_bwd_fake(do, q, k, v, out, lse, cq, ck, window, interleave):
    return torch.empty_like(q), k.new_empty((2, *k.shape))


def swa_fwd(
    q,
    k,
    v,
    cu_q_lens,
    cu_k_lens,
    is_causal,
    local_window_size,
    global_window_size,
    softmax_scale,
    gqa_interleave,
    output_f32=False,
    dropout_p=0.0,
    dropout_mask=None,
    softcap=0.0,
    return_lse=False,
):
    _options(is_causal, local_window_size, global_window_size, softmax_scale, dropout_p, softcap)
    if output_f32 or return_lse:
        raise NotImplementedError("TLA SWA does not support an FP32 output cache or differentiable LSE")
    # Graphs and tensor subclasses use the registered operator. In eager mode
    # call the same implementation directly to avoid a second dispatcher hop.
    op = _swa_fwd if torch.compiler.is_compiling() or type(q) is not torch.Tensor else _swa_fwd_impl
    out, lse = op(q, k, v, cu_q_lens, cu_k_lens, local_window_size, gqa_interleave)
    return out, lse, None


def swa_bwd(
    grad_output,
    q,
    k,
    v,
    output,
    softmax_lse,
    cu_q_lens,
    cu_k_lens,
    is_causal,
    local_window_size,
    global_window_size,
    softmax_scale,
    gqa_interleave,
    dropout_p=0.0,
    dropout_mask=None,
    softcap=0.0,
    dlse=None,
):
    _options(is_causal, local_window_size, global_window_size, softmax_scale, dropout_p, softcap)
    if dlse is not None:
        raise NotImplementedError("TLA SWA does not support an LSE gradient")
    op = _swa_bwd if torch.compiler.is_compiling() or type(q) is not torch.Tensor else _swa_bwd_impl
    dq, dkv = op(grad_output, q, k, v, output, softmax_lse, cu_q_lens, cu_k_lens, local_window_size, gqa_interleave)
    # Keeping dK and dV packed across the custom-op boundary avoids output aliasing.
    return dq, *dkv.unbind()
