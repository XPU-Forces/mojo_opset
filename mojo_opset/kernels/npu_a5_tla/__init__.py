"""Optional A5 TLA kernels. Importing declarations does not load Triton."""

from mojo_opset.utils._exports import extend_bindings as _extend_bindings

OPS = {
    "gemm": "dense_gemm",
    "mxfp8_dequant_gemm": "dense_gemm",
    "mxfp4_gemm": "dense_gemm",
    "swa": "swa",
    "topk_infer": "topk",
}

_extend_bindings(__name__, OPS)
del _extend_bindings


def _core_counts(device):
    """The runtime caches hardware counts by device and applies the current core limit."""
    from triton.runtime import driver

    props = driver.active.utils.get_device_properties(device.index)
    return props["num_aicore"], props["num_vectorcore"]
