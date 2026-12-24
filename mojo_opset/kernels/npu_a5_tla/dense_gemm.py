"""A5 NT inference GEMM. Shared public checks own the logical shapes and dtypes."""

from typing import Optional

import torch

from mojo_opset.kernels._dense_gemm import logical_shape

from ._device import check_schedule

_TILES = ((256, 256, 256), (1024, 1024, 1024), (32, 4096, 4096), (4096, 4096, 4096))


def _run(a: torch.Tensor, b: torch.Tensor, sa: Optional[torch.Tensor], sb: Optional[torch.Tensor]) -> torch.Tensor:
    if a.device.type != "npu":
        raise NotImplementedError("TLA dense GEMM requires an Ascend NPU")
    with torch.npu.device(a.device):
        check_schedule(a.device, "gemm" if sa is None else "mx")
        if sa is None:
            from ._gemm_bf16 import gemm

            return gemm(a, b)
        from ._gemm_mx import gemm

        return gemm(a, b, sa, sb)


_dense = torch.library.custom_op("mojo_npu_tla_a5::dense_gemm", mutates_args=())(_run)


@_dense.register_fake
def _fake(a, b, sa, sb):
    return a.new_empty((a.shape[0], b.shape[0]), dtype=torch.bfloat16)


def gemm_fwd(
    input,
    weight,
    input_scale,
    weight_scale,
    trans_input,
    trans_weight,
    output_dtype,
    c,
    alpha,
    gran_m,
    gran_n,
    compiled_dims,
):
    a = input.t() if trans_input else input
    b = weight if trans_weight else weight.t()
    m, k = logical_shape(a)
    n = logical_shape(b)[0]
    if (m, n, k) not in _TILES or not a.is_contiguous() or not b.is_contiguous():
        raise NotImplementedError("TLA dense GEMM requires a tuned contiguous [M,K] by [N,K] layout")
    if c is not None or alpha is not None or output_dtype != torch.bfloat16:
        raise NotImplementedError("TLA dense GEMM supports BF16 output without an epilogue")
    if gran_m != 1 or gran_n != 1:
        raise NotImplementedError("TLA microscaling requires recipe (1,1,32)")
    for scale in (input_scale, weight_scale):
        if scale is not None:
            physical = scale.t() if scale.dtype == torch.int16 else scale
            if not physical.is_contiguous():
                raise NotImplementedError("TLA requires contiguous FP32 scales or transposed contiguous UE8M0 pairs")
    call = _dense if torch.compiler.is_compiling() or type(a) is not torch.Tensor else _run
    return call(a, b, input_scale, weight_scale)


mxfp8_dequant_gemm_fwd = gemm_fwd
mxfp4_gemm_fwd = gemm_fwd
