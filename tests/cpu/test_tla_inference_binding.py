"""Public binding discovery and output metadata must work without installing TLA."""

import sys

import pytest
import torch

from torch._subclasses.fake_tensor import FakeTensorMode

from mojo_opset import preload
from mojo_opset.functions._dispatch import load_impl


def _binding(name):
    with pytest.raises(LookupError, match="no exact binding"):
        preload(name, implementation="tla", target="npu.a2")
    preload(name, implementation="tla", target="npu.a5.950pr")
    fwd, bwd = load_impl(name, "tla", target="npu.a5.950pr")
    assert bwd is None
    return fwd


@pytest.mark.parametrize("name", ["gemm", "mxfp4_gemm", "mxfp8_dequant_gemm"])
def test_dense_tla_fake(name):
    fn = _binding(name)
    with FakeTensorMode():
        a = b = torch.empty((256, 256), dtype=torch.bfloat16)
        scale = None
        if name != "gemm":
            b = torch.empty((256, 128), dtype=torch.int8)
            a = b if name == "mxfp4_gemm" else a.to(torch.float8_e4m3fn)
            scale = torch.empty((256, 8))
        out = fn(a, b, scale, scale, False, True, torch.bfloat16, None, None, 1, 1, "")
        assert out.shape == (256, 256) and out.dtype == torch.bfloat16
    for module in ("_gemm_bf16", "_gemm_mx"):
        assert "mojo_opset.kernels.npu_a5_tla." + module not in sys.modules


@pytest.mark.parametrize("fp,values,k", [(False, True, 513), (False, False, 512), (True, True, 20)])
def test_topk_tla_fake(fp, values, k):
    fn = _binding("topk_infer")
    with FakeTensorMode():
        x = torch.empty(8, 65536, dtype=torch.float32 if fp else torch.bfloat16)
        dtype = torch.int64 if fp else torch.int32
        v, i = fn(x, k, fp, None, dtype, False, None, None, 0, 0.0, values, True)
        assert i.shape == (8, k) and i.dtype == dtype and i.stride(0) * i.element_size() % 32 == 0
        assert (v is not None) == values
        if values:
            assert v.dtype == x.dtype and v.shape == i.shape and v.stride(0) * v.element_size() % 32 == 0
    assert "mojo_opset.kernels.npu_a5_tla._topk_radix" not in sys.modules
