"""Lazy loading of A5 C++ dispatcher registrations."""

from importlib import import_module
import threading

import torch

from torch.utils._pytree import tree_flatten

_LIBRARY = torch.library.Library("mojo_npu_native_a5", "FRAGMENT")
_LIBRARY_950PR = torch.library.Library("mojo_npu_native_a5_950pr", "FRAGMENT")
_CUSTOM_OP_TAGS = (torch.Tag.pt2_compliant_tag, torch.Tag.needs_fixed_stride_order)
_DISPATCH_DEVICES = {"PrivateUse1": ("npu", "privateuseone"), "CPU": ("cpu",)}
_ACTIVE = threading.local()


def define(schema: str, *, tags=_CUSTOM_OP_TAGS) -> str:
    return _LIBRARY.define(schema, tags=tags)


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


def load_ops(
    provider="npu_a5",
    namespace="mojo_npu_native_a5",
    symbols=(),
    dispatch_key: str = "PrivateUse1",
):
    import torch_npu  # noqa: F401 -- load dependent runtime libraries first

    if isinstance(symbols, str):
        symbols = (symbols,)
    module = "mojo_opset_lib." + provider.replace("/", ".") + "._native"
    try:
        import_module(module)
        ops = getattr(torch.ops, namespace)
        for symbol in symbols:
            qualname = f"{namespace}::{symbol}"
            getattr(ops, symbol).default
            if not torch._C._dispatch_has_kernel_for_dispatch_key(qualname, dispatch_key):
                raise AttributeError(qualname)
        return ops
    except (ImportError, AttributeError) as error:
        raise ImportError(
            f"Native extension {module} could not be loaded or does not register "
            f"{namespace} operators {', '.join(symbols)}. Build and install it: bash build.sh --native {provider}"
        ) from error


def register_lazy(
    name: str,
    *,
    provider: str = "npu_a5",
    namespace: str = "mojo_npu_native_a5",
    dispatch_key: str = "PrivateUse1",
):
    qualname = f"{namespace}::{name}"

    @torch.library.impl(qualname, "CompositeExplicitAutograd")
    def _lazy(*args, **kwargs):
        active = getattr(_ACTIVE, "ops", None)
        if active is None:
            active = _ACTIVE.ops = set()
        if qualname in active:
            raise NotImplementedError(
                f"Could not dispatch '{qualname}' to registered '{dispatch_key}' kernel."
            )
        ops = load_ops(provider, namespace, (name,), dispatch_key=dispatch_key)
        _check_dispatch_device(qualname, dispatch_key, args, kwargs)
        active.add(qualname)
        try:
            return getattr(ops, name).default(*args, **kwargs)
        finally:
            active.discard(qualname)

    return getattr(getattr(torch.ops, namespace), name).default
