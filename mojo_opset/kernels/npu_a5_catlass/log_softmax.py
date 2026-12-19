"""``log_softmax`` compiled from a batch-invariant CATLASS Python kernel.

Both custom ops run the same row-per-core kernels: no cross-core reduction and
no atomics, so a row's result depends only on its own values. The forward keeps
the input dtype and the backward consumes the saved output ``y`` because
``dx = g - exp(y) * sum(g)`` needs no input values.
"""

from functools import lru_cache

import torch

from ._log_softmax_tiling import pad_align
from ._log_softmax_tiling import pick_g
from ._log_softmax_tiling import whole_row_limit
from ._toolchain import npu_arch
from ._toolchain import toolchain

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_COMPILE_HINT = (
    "CATLASS Python compilation failed. Verify that the compiler artifacts and the BC "
    "templates are ready (`python -m catlass.bc_compile`) and that CANN/torch_npu match the "
    "target, then retry outside any graph capture."
)


def _tla_dtype(tla, dtype: torch.dtype):
    return {torch.float16: tla.Float16, torch.bfloat16: tla.BFloat16, torch.float32: tla.Float32}[dtype]


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


@lru_cache(maxsize=8)
def _core_count(device_index: int) -> int:
    try:
        cores = torch.npu.get_device_properties(int(device_index)).vector_core_num
    except Exception:  # noqa: BLE001  -- property names differ across driver versions
        cores = 1
    return max(1, int(cores))


def _block_num(n_rows: int, device_index: int) -> int:
    return max(1, min(_core_count(device_index), int(n_rows)))


def _fake(api, dtype: torch.dtype, n_rows: int, n_cols: int):
    return api.make_fake_tensor(
        _tla_dtype(api.tla, dtype),
        (n_rows, n_cols),
        (n_cols, 1),
        layout_tag=api.tla.arch.RowMajor,
        origin_shape=(n_rows, n_cols),
    )


# Compile keys cover every attribute that changes the artifact: flattened rows
# (they feed ``pick_g``), padded width (path and slice geometry), dtype, device.
# ``dim`` never reaches the kernels: the public API accepts the last dimension
# only, which is the kernel's row layout.
@lru_cache(maxsize=128)
def _compiled_fwd(n_rows: int, n_cols: int, stream: bool, dtype: torch.dtype, device_index: int):
    api = toolchain()
    from . import _log_softmax_kernels as kernels

    if stream:
        if dtype is torch.float32:
            kernel = kernels.FwdStream(n_cols).kernel
        else:
            kernel = kernels.FwdStreamH(n_cols, _tla_dtype(api.tla, dtype)).kernel
    else:
        per_row = 8 if dtype is torch.float32 else 12
        kernel = kernels.FwdBatch(n_cols, pick_g(n_rows, n_cols, per_row), _tla_dtype(api.tla, dtype)).kernel
    try:
        return api.tla.compile(
            kernel,
            _fake(api, dtype, n_rows, n_cols),
            _fake(api, dtype, n_rows, n_cols),
            options=f"--npu-arch {npu_arch()}",
        )
    except Exception as error:
        raise RuntimeError(_COMPILE_HINT) from error


@lru_cache(maxsize=128)
def _compiled_bwd(n_rows: int, n_cols: int, stream: bool, dtype: torch.dtype, device_index: int):
    api = toolchain()
    from . import _log_softmax_kernels as kernels

    if stream:
        if dtype is torch.float32:
            kernel = kernels.BwdStream(n_cols).kernel
        else:
            kernel = kernels.BwdStreamH(n_cols, _tla_dtype(api.tla, dtype)).kernel
    else:
        kernel = kernels.BwdBatch(n_cols, pick_g(n_rows, n_cols, 12), _tla_dtype(api.tla, dtype)).kernel
    try:
        return api.tla.compile(
            kernel,
            _fake(api, dtype, n_rows, n_cols),
            _fake(api, dtype, n_rows, n_cols),
            _fake(api, dtype, n_rows, n_cols),
            options=f"--npu-arch {npu_arch()}",
        )
    except Exception as error:
        raise RuntimeError(_COMPILE_HINT) from error


def _launch(art, inputs, out: torch.Tensor, n_rows: int, device_index: int) -> None:
    """Bind tensors as row-major TLA views, launch on the input device and wait."""
    api = toolchain()
    tla = api.tla
    with torch.npu.device(device_index):
        art(
            *[api.from_dlpack(tensor.detach(), layout_tag=tla.arch.RowMajor) for tensor in inputs],
            api.from_dlpack(out.detach(), layout_tag=tla.arch.RowMajor),
            block_num=_block_num(n_rows, device_index),
        )
        torch.npu.synchronize()


def _pad_last_dim(rows: torch.Tensor, n_cols: int, dtype: torch.dtype, fill: float) -> torch.Tensor:
    pad = (-n_cols) % pad_align(dtype)
    return torch.nn.functional.pad(rows, (0, pad), value=fill) if pad else rows


@torch.library.custom_op("mojo_npu_catlass_a5::log_softmax_fwd", mutates_args=())
def log_softmax_fwd(x: torch.Tensor) -> torch.Tensor:
    if x.dim() < 1:
        raise ValueError("log_softmax expects at least one dimension")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError("log_softmax supports float16, bfloat16, and float32")
    if x.shape[-1] == 0:
        raise ValueError("log_softmax requires a non-empty last dimension")

    source = x.device
    x_npu = x if source.type == "npu" else x.to("npu")
    x_npu = x_npu.contiguous()
    orig_shape = x_npu.shape
    rows = x_npu.view(-1, orig_shape[-1])
    n_rows, n_cols = rows.shape
    if n_rows == 0:
        out = torch.empty(orig_shape, dtype=x.dtype, device=x_npu.device)
        return out if source.type == "npu" else out.to(source)

    # Padding keeps the packed half-precision cast path aligned; the padded
    # columns are sliced off after the launch.
    rows = _pad_last_dim(rows, n_cols, x.dtype, float("-inf"))
    padded_cols = rows.shape[1]
    out_rows = torch.empty_like(rows)
    device_index = _device_index(x_npu.device)
    art = _compiled_fwd(n_rows, padded_cols, padded_cols > whole_row_limit(x.dtype), x.dtype, device_index)
    _launch(art, (rows,), out_rows, n_rows, device_index)
    if padded_cols != n_cols:
        out_rows = out_rows[:, :n_cols].contiguous()
    out = out_rows.view(orig_shape)
    return out if source.type == "npu" else out.to(source)


@log_softmax_fwd.register_fake
def _log_softmax_fwd_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("mojo_npu_catlass_a5::log_softmax_bwd", mutates_args=())
def log_softmax_bwd(y: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    if y.dim() < 1:
        raise ValueError("log_softmax backward expects at least one dimension")
    if y.dtype not in SUPPORTED_DTYPES or grad.dtype != y.dtype:
        raise ValueError("y and grad must share float16, bfloat16, or float32")
    if grad.shape != y.shape:
        raise ValueError("grad must have the same shape as y")

    source = y.device
    y_npu = y if source.type == "npu" else y.to("npu")
    grad_npu = grad if source.type == "npu" else grad.to("npu")
    y_npu = y_npu.contiguous()
    grad_npu = grad_npu.contiguous()
    orig_shape = y_npu.shape
    y_rows = y_npu.view(-1, orig_shape[-1])
    g_rows = grad_npu.view(-1, orig_shape[-1])
    n_rows, n_cols = y_rows.shape
    if n_rows == 0:
        out = torch.empty(orig_shape, dtype=y.dtype, device=y_npu.device)
        return out if source.type == "npu" else out.to(source)

    y_rows = _pad_last_dim(y_rows, n_cols, y.dtype, float("-inf"))
    g_rows = _pad_last_dim(g_rows, n_cols, y.dtype, 0.0)
    padded_cols = y_rows.shape[1]
    out_rows = torch.empty_like(y_rows)
    device_index = _device_index(y_npu.device)
    art = _compiled_bwd(n_rows, padded_cols, padded_cols > whole_row_limit(y.dtype), y.dtype, device_index)
    _launch(art, (y_rows, g_rows), out_rows, n_rows, device_index)
    if padded_cols != n_cols:
        out_rows = out_rows[:, :n_cols].contiguous()
    out = out_rows.view(orig_shape)
    return out if source.type == "npu" else out.to(source)


@log_softmax_bwd.register_fake
def _log_softmax_bwd_fake(y: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    return torch.empty(y.shape, dtype=y.dtype, device=y.device)
