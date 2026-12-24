"""A5 public API, random E8M0 exponents and in-place weight changes."""

import pytest
import torch

from mojo_opset import functions
from tests.functions.test_dense_gemm import inputs

OPS = ("gemm", "mxfp4_gemm", "mxfp8_dequant_gemm")


def _device(backend):
    impl, target, device = backend
    if impl != "tla" or not target.startswith("npu.a5"):
        pytest.skip("requires A5 TLA")
    return device


@pytest.mark.api(*(f"functions.{name}" for name in OPS))
@pytest.mark.accuracy
@pytest.mark.parametrize(
    "name,packed", [(name, packed) for name in OPS for packed in ((False,) if name == "gemm" else (True, False))]
)
def test_dense_gemm_tla(accuracy_backend, name, packed):
    device = _device(accuracy_backend)
    args = inputs(name, 256, 256, 256, False, True, device, packed_sf=packed)
    op = getattr(functions, name)
    for step in range(3):
        if step == 1:
            args[1].zero_()
        if step == 2:
            args[1].fill_(1)
            if packed:
                args[3].fill_(0x7F7F)
            elif len(args) > 2:
                args[3].fill_(1)
        out = op(*args, trans_weight=True, implementation="tla")
        ref = op(*(x.cpu() for x in args), trans_weight=True, implementation="torch")
        torch.testing.assert_close(out.cpu(), ref, rtol=0.008, atol=0.001)


@pytest.mark.api("functions.gemm")
def test_gemm_tla_unsupported(accuracy_backend):
    x = torch.zeros(256, 256, device=_device(accuracy_backend), dtype=torch.bfloat16)
    for kwargs in ({"alpha": 1.0}, {"output_dtype": torch.float32}, {"c": x}):
        with pytest.raises(NotImplementedError):
            functions.gemm(x, x, trans_weight=True, implementation="tla", **kwargs)
    with pytest.raises(NotImplementedError):
        functions.gemm(x[:16], x, trans_weight=True, implementation="tla")


@pytest.mark.api("functions.mxfp8_dequant_gemm")
def test_mixed_tla_compile(accuracy_backend):
    from mojo_opset import preload
    from tests._compile import compile_fullgraph

    args = inputs("mxfp8_dequant_gemm", 256, 256, 256, False, True, _device(accuracy_backend))
    preload("mxfp8_dequant_gemm", implementation="tla")

    def fn(x, w, sx, sw):
        return functions.mxfp8_dequant_gemm(x, w, sx, sw, trans_weight=True, implementation="tla")

    try:
        compiled = compile_fullgraph(fn)
        before = compiled(*args)
        args[1].zero_()
        assert before.abs().max().item() > 0
        assert compiled(*args).abs().max().item() == 0
    finally:
        torch._dynamo.reset()


@pytest.mark.api("functions.mxfp8_dequant_gemm")
@pytest.mark.accuracy
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("inference", [False, True])
def test_mixed_tla_scale_updates(accuracy_backend, packed, inference):
    device = _device(accuracy_backend)
    with torch.inference_mode(inference):
        x, w, sx, sw = inputs("mxfp8_dequant_gemm", 256, 256, 256, False, True, device, packed_sf=packed)

        def run():
            return functions.mxfp8_dequant_gemm(x, w, sx, sw, trans_weight=True, implementation="tla").cpu()

        sx.fill_(0x7F7F if packed else 1)
        sw.fill_(0x7F7F if packed else 1)
        ref = run()
        assert ref.abs().max().item() > 0
        sw.fill_(-32640 if packed else 2)  # 0x8080 encodes two UE8M0 factors of 2.
        torch.testing.assert_close(run(), 2 * ref, rtol=0, atol=0)
        sx.fill_(0x7E7E if packed else 0.5)
        torch.testing.assert_close(run(), ref, rtol=0, atol=0)


@pytest.mark.api("functions.mxfp4_gemm", "functions.mxfp8_dequant_gemm")
@pytest.mark.accuracy
@pytest.mark.parametrize("name", OPS[1:])
@pytest.mark.parametrize("m,n,k", [(32, 4096, 4096), (1024, 1024, 1024), (4096, 4096, 4096)])
def test_mx_tla_packed_scales(accuracy_backend, name, m, n, k):
    args = inputs(name, m, n, k, False, True, _device(accuracy_backend), packed_sf=True)
    op = getattr(functions, name)
    out = op(*args, trans_weight=True, implementation="tla")
    # Exercise every K group and sample both ends of the tiled M and N axes.
    indices = [0, 1, 15, 16, m // 2, m - 1]
    cols = [0, 1, 15, 16, 159, 160, n // 2, n - 1]
    sample = []
    for tensor, rows in zip(args, (indices, cols, indices, cols)):
        host = tensor.cpu()
        sample.append(torch.stack([host[row] for row in rows]))
    ref = op(*sample, trans_weight=True, implementation="torch")
    torch.testing.assert_close(out.cpu()[indices][:, cols], ref, rtol=0.008, atol=0.001)


@pytest.mark.api("functions.mxfp4_gemm")
@pytest.mark.accuracy
@pytest.mark.parametrize("packed_input", [True, False])
def test_mx_tla_mixed_scale_layouts(accuracy_backend, packed_input):
    args = list(inputs("mxfp4_gemm", 256, 256, 256, False, True, _device(accuracy_backend), packed_sf=True))
    args[3 if packed_input else 2] = torch.ones(256, 8, device=args[0].device)
    out = functions.mxfp4_gemm(*args, trans_weight=True, implementation="tla")
    ref = functions.mxfp4_gemm(*(x.cpu() for x in args), trans_weight=True, implementation="torch")
    torch.testing.assert_close(out.cpu(), ref, rtol=0.008, atol=0.001)
