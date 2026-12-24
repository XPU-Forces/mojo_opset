"""A5 TLA declarations, graph metadata, and packed-sequence cache contracts."""

import sys
import weakref

import pytest
import torch

from torch._subclasses.fake_tensor import FakeTensorMode

from mojo_opset import preload
from mojo_opset.functions._dispatch import load_impl
from mojo_opset.kernels.npu_a5_tla import swa


def test_swa_tla_preload_and_fake():
    with pytest.raises(LookupError, match="no exact binding"):
        preload("swa", implementation="tla", target="npu.a2")
    preload("swa", implementation="tla", target="npu.a5.950pr")
    forward, backward = load_impl("swa", "tla", target="npu.a5.950pr", require_backward=True)
    assert (forward, backward) == (swa.swa_fwd, swa.swa_bwd)
    with FakeTensorMode():
        q = torch.empty(8, 4, 128, dtype=torch.bfloat16)
        k = torch.empty(8, 2, 128, dtype=q.dtype)
        cu = torch.empty(3, dtype=torch.int32)
        options = (cu, cu, True, 31, 4, 128**-0.5, True)
        out, lse, cache = forward(q, k, k, *options)
        assert cache is None and out.shape == q.shape and out.dtype == q.dtype
        assert lse.shape == (4, 8) and lse.dtype == torch.float32
        grads = backward(q, q, k, k, out, lse, *options)
        assert [x.shape for x in grads] == [q.shape, k.shape, k.shape]
    assert "mojo_opset.kernels.npu_a5_tla._swa_kernel" not in sys.modules


def test_swa_tla_layout_identity_version_and_eviction(monkeypatch):
    from collections import OrderedDict

    cache = OrderedDict()
    monkeypatch.setattr(swa._layouts, "cache", cache, raising=False)
    cq = torch.tensor([0, 3, 3, 8, 13], dtype=torch.int32)
    ck = cq.clone()
    plan = swa._layout(cq, ck, 13)
    assert plan == ((0, 3, 1), (3, 13, 2))
    assert swa._layout(cq, ck, 13) is plan
    with pytest.raises(ValueError):
        swa._layout(cq, ck, 14)
    ck.view(-1)[1] = 1
    with pytest.raises(NotImplementedError):
        swa._layout(cq, ck, 13)
    cq[1] = 1
    assert swa._layout(cq, ck, 13) == ((0, 1, 1), (1, 3, 1), (3, 13, 2))
    ref = weakref.ref(ck)
    del ck
    assert ref() is None
    others = [cq.clone() for _ in range(10)]
    for cu in others:
        swa._layout(cu, cu, 13)
    assert len(cache) == 8
    with torch.inference_mode():
        cu = torch.tensor([0, 2, 4], dtype=torch.int32)
        assert swa._layout(cu, cu, 4) == ((0, 4, 2),)
        cu[1] = 5
        with pytest.raises(ValueError, match="nondecreasing"):
            swa._layout(cu, cu, 4)


@pytest.mark.parametrize(
    "options",
    [
        dict(is_causal=False),
        dict(global_window_size=0),
        dict(softmax_scale=float("nan")),
        dict(output_f32=True),
        dict(return_lse=True),
        dict(softcap=1.0),
        dict(dropout_p=0.5),
    ],
)
def test_swa_tla_options(options):
    kwargs = dict(
        is_causal=True, local_window_size=31, global_window_size=4, softmax_scale=128**-0.5, gqa_interleave=True
    )
    kwargs.update(options)
    with pytest.raises(NotImplementedError):
        swa.swa_fwd(None, None, None, None, None, **kwargs)
