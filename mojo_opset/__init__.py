"""Mojo operator APIs with lazy, exact provider dispatch."""

from importlib import import_module as _import_module

from . import config
from . import functions
from . import kernels
from . import modules
from .functions._dispatch import preload
from .utils.target import Target


def __getattr__(name: str):
    if name == "comm":
        try:
            return _import_module(".comm", __name__)
        except ModuleNotFoundError as exc:
            if exc.name == f"{__name__}.comm":
                raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
            raise
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Target",
    "preload",
    "config",
    "functions",
    "kernels",
    "modules",
]
