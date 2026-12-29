"""Ascend A2 HCCL collective provider wrappers."""

from mojo_opset.utils._exports import extend_bindings as _extend_bindings

OPS = {}

_extend_bindings(__name__, OPS)
del _extend_bindings
