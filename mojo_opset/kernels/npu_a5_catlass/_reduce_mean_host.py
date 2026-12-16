"""Host-side planning, compile cache and launch for batch-invariant ``reduce_mean``.

Ported from the CATLASS Python example ``reduce_mean_batch_invariant.py`` with
three deliberate changes:

* the private ``catlass.tla.runtime._Tensor`` / fast-launch path is dropped, so
  the code only depends on the public ``from_dlpack`` and ``tla.compile``;
* the compiled cache key carries the device index (derived from the input) and
  the ``--npu-arch`` option comes from the shared ``_toolchain`` helper;
* the host never imports ``catlass`` at module import time; the kernel module is
  imported on the first compile, which keeps ``preload`` free of the toolchain.

This module owns ``reduce_mean``'s own plan/cache; it deliberately does not
reuse the GEMM ``_host`` because the shape semantics differ (only the outermost
extent is dynamic and the reduction axis is part of the compile key).
"""

import torch

from ._toolchain import npu_arch
from ._toolchain import toolchain

_BLOCK_CAP = 48
_TILE_ROWS = 32
_TILE_MAX = 64
_ROW_CAP = 16384
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

_COMPILE_HINT = (
    "CATLASS Python reduce_mean compilation failed. Verify that the compiler artifacts and "
    "the BC templates are ready (`python -m catlass.bc_compile`) and that CANN/torch_npu match "
    "the target, then retry outside any graph capture."
)

_PLANS = {}
_COMPILED = {}


def _validate(x, axis):
    if x.ndim != 3:
        raise ValueError("reduce_mean expects x with shape [batch, m, n]")
    if axis not in (1, 2):
        raise ValueError("reduce_mean supports axis 1 or 2; the batch axis is never reduced")
    if any(int(dim) <= 0 for dim in x.shape):
        raise ValueError("reduce_mean requires every dimension of x to be non-empty")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"reduce_mean supports float16, bfloat16 and float32, got {x.dtype}")
    if x.device.type != "npu":
        raise ValueError("the CATLASS reduce_mean kernel requires an NPU tensor")
    return int(axis)


def _build_plan(x, axis):
    """Resolve the kernel variant, GM view shapes, scalars and grid once per shape."""
    batch, m, n = (int(dim) for dim in x.shape)
    rows = batch * m

    if axis == 2:
        if n > _ROW_CAP:
            raise ValueError(f"n={n} exceeds the staged row capacity {_ROW_CAP}")
        out_shape = (batch, m)
        x_view = (rows, n)
        z_view = (rows, 1)
        # The staged tile gets a UB row stride rounded up to 32 B, so a tile of
        # ``row_tile`` rows needs ``row_tile * align_up(n)`` elements; sizing the
        # tile by the compact width overflows the UB buffer for unaligned ``n``.
        align = 32 // (4 if x.dtype == torch.float32 else 2)
        padded_n = (n + align - 1) // align * align
        row_tile = max(1, min(_TILE_MAX, _ROW_CAP // padded_n))
        full_rows = rows - rows % row_tile
        scalars = (1.0 / n, row_tile, full_rows)
        blocks = min(_BLOCK_CAP, max(1, full_rows // row_tile))
    else:
        out_shape = (batch, n)
        x_view = (rows, n)
        z_view = (batch, n)
        scalars = (1.0 / m, m, m - m % _TILE_ROWS)
        chunk = 64 if x.dtype == torch.float32 else 128
        blocks = min(_BLOCK_CAP, batch * ((n + chunk - 1) // chunk))
    return axis, x_view, z_view, out_shape, scalars, blocks


def _plan(x, axis):
    key = (tuple(x.shape), x.dtype, int(axis))
    plan = _PLANS.get(key)
    if plan is None:
        if len(_PLANS) > 256:
            _PLANS.clear()
        plan = _build_plan(x, axis)
        _PLANS[key] = plan
    return plan


def _bind(tensor, shape):
    """Bind a contiguous tensor as a 2-D row-major view with a dynamic outer extent."""
    api = toolchain()
    view = api.from_dlpack(tensor.reshape(shape), layout_tag=api.tla.arch.RowMajor)
    view.mark_compact_shape_dynamic(mode=0)
    return view


def _compiled(axis, x, out, x_view, z_view, scalars):
    """Compile one kernel per (axis, reduced length, dtype, device)."""
    key = (axis, int(x_view[1]), x.dtype, x.device.index)
    compiled = _COMPILED.get(key)
    if compiled is None:
        from . import _reduce_mean_kernels

        api = toolchain()
        try:
            compiled = api.tla.compile(
                _reduce_mean_kernels.reduce_mean_kernel,
                _bind(x, x_view),
                _bind(out, z_view),
                *scalars,
                axis,
                x.dtype != torch.float32,
                options=f"--npu-arch {npu_arch()}",
            )
        except Exception as error:
            raise RuntimeError(_COMPILE_HINT) from error
        if len(_COMPILED) > 64:
            _COMPILED.clear()
        _COMPILED[key] = compiled
    return compiled


def run(x, axis):
    """Return the batch-invariant mean of ``x`` over ``axis`` with the batch axis preserved."""
    axis = _validate(x, axis)
    if not x.is_contiguous():
        x = x.contiguous()
    axis, x_view, z_view, out_shape, scalars, blocks = _plan(x, axis)
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    compiled = _compiled(axis, x, out, x_view, z_view, scalars)
    compiled(_bind(x, x_view), _bind(out, z_view), *scalars, block_num=blocks)
    return out
