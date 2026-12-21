"""Small shared checks for public function contracts."""

from typing import Optional

import torch


def _require_inference(op, *tensors):
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        raise RuntimeError(f"{op} does not support autograd; use torch.no_grad()")


def _storage_byte_range(t: torch.Tensor) -> Optional[tuple[int, int, int]]:
    if t.numel() == 0:
        return None
    try:
        storage_id = t.untyped_storage()._cdata
    except Exception:
        return None
    elem_size = t.element_size()
    start = int(t.storage_offset()) * elem_size
    min_off = 0
    max_off = 0
    for size, stride in zip(t.shape, t.stride()):
        if size > 1:
            span = (size - 1) * stride * elem_size
            if span < 0:
                min_off += span
            else:
                max_off += span
    return storage_id, start + min_off, start + max_off + elem_size


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return False
    ra = _storage_byte_range(a)
    rb = _storage_byte_range(b)
    if ra is None or rb is None or ra[0] != rb[0]:
        return False
    return ra[1] < rb[2] and rb[1] < ra[2]


def _is_exact_inplace(out: torch.Tensor, inp: torch.Tensor) -> bool:
    if out is inp:
        return out.is_contiguous()
    if torch.compiler.is_compiling():
        return False
    if (
        out.device != inp.device
        or out.dtype != inp.dtype
        or out.shape != inp.shape
        or out.stride() != inp.stride()
        or not out.is_contiguous()
        or not inp.is_contiguous()
    ):
        return False
    if out.numel() == 0:
        return False
    try:
        return (
            out.untyped_storage()._cdata == inp.untyped_storage()._cdata
            and int(out.storage_offset()) == int(inp.storage_offset())
        )
    except Exception:
        return False
