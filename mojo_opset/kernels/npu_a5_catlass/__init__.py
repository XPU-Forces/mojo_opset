"""CATLASS Python provider for the Ascend A5 generation."""

from mojo_opset.utils._exports import extend_bindings as _extend_bindings

OPS = {"matmul": "matmul", "mm": "mm"}

_extend_bindings(__name__, OPS)
del _extend_bindings
