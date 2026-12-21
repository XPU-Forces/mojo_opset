"""Lazy loading of A2 C++ dispatcher registrations."""

from importlib import import_module
import threading

import torch

from torch.utils._pytree import tree_flatten

_LIBRARY = torch.library.Library("mojo_npu_native_a2", "FRAGMENT")
_CUSTOM_OP_TAGS = (torch.Tag.pt2_compliant_tag, torch.Tag.needs_fixed_stride_order)
_DISPATCH_DEVICES = {"PrivateUse1": ("npu", "privateuseone"), "CPU": ("cpu",)}
_ACTIVE = threading.local()


def define(schema: str) -> str:
    return _LIBRARY.define(schema, tags=_CUSTOM_OP_TAGS)


def _check_dispatch_device(qualname: str, dispatch_key: str, args, kwargs) -> None:
    expected = _DISPATCH_DEVICES.get(dispatch_key)
    if expected is None:
        return
    tensors = [arg for arg in tree_flatten((args, kwargs))[0] if isinstance(arg, torch.Tensor)]
    if tensors and all(arg.layout == torch.strided for arg in tensors):
        devices = [arg.device.type for arg in tensors]
        if dispatch_key == "PrivateUse1":
            if any(dev in expected for dev in devices):
                return
        elif all(dev in expected for dev in devices):
            return
    backend = next(
        (
            f"{arg.device.type}/{arg.layout}" if arg.layout != torch.strided else arg.device.type
            for arg in tensors
            if arg.layout != torch.strided or arg.device.type not in expected
        ),
        "none",
    )
    raise NotImplementedError(
        f"Could not run '{qualname}' with arguments from the '{backend}' backend; "
        f"expected dispatch key '{dispatch_key}'."
    )


def load_ops(symbols=(), dispatch_key: str = "PrivateUse1"):
    import torch_npu  # noqa: F401 -- load dependent runtime libraries first

    if isinstance(symbols, str):
        symbols = (symbols,)
    module = "mojo_opset_lib.npu_a2._native"
    try:
        import_module(module)
        ops = torch.ops.mojo_npu_native_a2
        for symbol in symbols:
            qualname = f"mojo_npu_native_a2::{symbol}"
            getattr(ops, symbol).default
            if not torch._C._dispatch_has_kernel_for_dispatch_key(qualname, dispatch_key):
                raise AttributeError(qualname)
        return ops
    except (ImportError, AttributeError) as error:
        raise ImportError(
            f"Native extension {module} could not be loaded or does not register "
            f"mojo_npu_native_a2 operators {', '.join(symbols)}. Build and install it: bash build.sh --native npu_a2"
        ) from error


def register_lazy(name: str, *, dispatch_key: str = "PrivateUse1"):
    qualname = f"mojo_npu_native_a2::{name}"

    @torch.library.impl(qualname, "CompositeExplicitAutograd")
    def _lazy(*args, **kwargs):
        active = getattr(_ACTIVE, "ops", None)
        if active is None:
            active = _ACTIVE.ops = set()
        if qualname in active:
            raise NotImplementedError(
                f"Could not dispatch '{qualname}' to registered '{dispatch_key}' kernel."
            )
        ops = load_ops((name,), dispatch_key=dispatch_key)
        _check_dispatch_device(qualname, dispatch_key, args, kwargs)
        active.add(qualname)
        try:
            return getattr(ops, name).default(*args, **kwargs)
        finally:
            active.discard(qualname)

    return getattr(torch.ops.mojo_npu_native_a2, name).default
