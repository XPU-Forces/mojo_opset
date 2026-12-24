"""Forward-only A5 TopK provider for dense, NaN-free inputs."""

from typing import Optional

import torch

from ._device import check_schedule


def _run(x: torch.Tensor, k: int, order: bool, values: bool) -> tuple[Optional[torch.Tensor], torch.Tensor]:
    if x.device.type != "npu":
        raise NotImplementedError("TLA TopK requires an Ascend NPU")
    with torch.npu.device(x.device):
        check_schedule(x.device, "topk")
        if not x.shape[0]:
            return _fake(x, k, order, values)
        if x.dtype == torch.float32 and x.shape[1] == 640 and k == 8 and x.shape[0] >= 4:
            from ._topk_rescan import run

            return run(x)
        from ._topk_radix import topk

        return topk(x, k, order, values)


_select = torch.library.custom_op(
    "mojo_npu_tla_a5::topk_infer",
    schema="(Tensor x, int k, bool order, bool values) -> (Tensor?, Tensor)",
    mutates_args=(),
)(_run)


@_select.register_fake
def _fake(x, k, order, values):
    def output(dtype):
        align = 32 // dtype.itemsize
        return x.new_empty_strided((x.shape[0], k), ((k + align - 1) // align * align, 1), dtype=dtype)

    idx = output(torch.int64 if x.dtype == torch.float32 else torch.int32)
    return output(x.dtype) if values else None, idx


def topk_infer_fwd(
    input,
    topk,
    sorted,
    end,
    indices_type,
    sorted_index,
    output_idx,
    output_idx_offset,
    idx_oob_fill_value,
    value_oob_fill_value,
    return_value,
    abort_when_nan_found,
):
    if input.ndim != 2 or input.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("TLA TopK requires a BF16 or FP32 matrix")
    rows, n = input.shape
    if not 1 <= topk <= min(n, 4096) or n >= 2**21:
        raise ValueError("TLA TopK requires 1<=K<=min(N,4096) and N<2**21")
    if end is not None or output_idx is not None or output_idx_offset is not None or not abort_when_nan_found:
        raise NotImplementedError("TLA TopK requires complete rows without offsets, output buffers or sentinel mode")
    fp = input.dtype == torch.float32
    if fp and not (sorted and return_value and indices_type == torch.int64):
        raise NotImplementedError("TLA FP32 TopK requires sorted values and int64 indices")
    if not input.is_contiguous() or rows * n >= 2**31:
        raise NotImplementedError("TLA TopK requires contiguous input within the signed 32-bit index range")
    if not (fp and n <= 1024 and topk <= 32) and input.stride(0) * input.element_size() % 32:
        raise ValueError("Expected a 32-byte-aligned input row stride")
    chunk = 4096 if fp else 8192
    if (n > chunk and (topk == chunk or 0 < n % chunk < topk)) or (fp and topk > 512):
        raise NotImplementedError("TLA TopK requires at least K valid entries per tile and FP32 K<=512")
    if sorted_index and n <= chunk:
        raise NotImplementedError("Index ordering is supported on merged rows")
    call = _select if torch.compiler.is_compiling() or type(input) is not torch.Tensor else _run
    return call(input, topk, sorted_index, return_value)
