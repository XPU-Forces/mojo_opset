"""950PR TLA GEMM workloads and prepared weight invalidation."""

import pytest
import torch

from mojo_opset import functions

OPS = ("gemm", "mxfp4_gemm", "mxfp8_dequant_gemm")
pytestmark = [pytest.mark.accuracy, pytest.mark.api(*(f"functions.{name}" for name in OPS))]


@pytest.mark.parametrize("m,n", [(256, 256), (1024, 1024), (32, 4096), (4096, 4096)])
@pytest.mark.parametrize(
    "op,packed", [(OPS[0], False), (OPS[1], False), (OPS[1], True), (OPS[2], False), (OPS[2], True)]
)
def test_gemm_tla(accuracy_backend, m, n, op, packed):
    impl, target, device = accuracy_backend
    if impl != "tla" or not target.startswith("npu.a5"):
        pytest.skip("requires A5 TLA")

    def operand(rows, fp4):
        if fp4:
            return torch.randint(-128, 128, (rows, n // 2), dtype=torch.int8)
        return torch.randn(rows, n).to(torch.bfloat16 if op == "gemm" else torch.float8_e4m3fn)

    def scale(rows):
        exp = torch.randint(123, 128, (rows, n // 32))
        if packed:
            return (exp[:, ::2] | (exp[:, 1::2] << 8)).short().t().contiguous().t()
        return torch.exp2((exp - 127).float())

    args = [operand(m, op == "mxfp4_gemm"), operand(n, op != "gemm")]
    if op != "gemm":
        args.extend([scale(m), scale(n)])
    inputs = [x.to(device) for x in args]
    fn = getattr(functions, op)
    out = fn(*inputs, trans_weight=True, implementation="tla")
    # Sample tile boundaries while retaining the complete reduction axis.
    rows, cols = [0, 15, 16, m - 1], [0, 159, 160, n - 1]
    sample = [torch.stack([x[i] for i in ids]) for x, ids in zip(args, (rows, cols, rows, cols))]
    ref = fn(*sample, trans_weight=True, implementation="torch")
    torch.testing.assert_close(out.cpu()[rows][:, cols], ref, rtol=0.008, atol=0.001)
    if op == "mxfp8_dequant_gemm" and m == 256:
        if not packed:
            inputs[3].mul_(2)
            torch.testing.assert_close(fn(*inputs, trans_weight=True, implementation="tla"), out * 2)
        inputs[1].zero_()
        assert fn(*inputs, trans_weight=True, implementation="tla").abs().max().item() == 0
