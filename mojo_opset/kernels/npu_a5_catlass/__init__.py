"""CATLASS Python provider for the Ascend A5 generation."""

from mojo_opset.utils._exports import extend_bindings as _extend_bindings

OPS = {
    "flash_attention_score": "flash_attention_score",
    "flash_attention_score_grad": "flash_attention_score_grad",
    "log_softmax": "log_softmax",
    "matmul": "matmul",
    "mm": "mm",
    "reduce_mean": "reduce_mean",
}

_extend_bindings(__name__, OPS)
del _extend_bindings
