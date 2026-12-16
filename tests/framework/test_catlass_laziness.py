"""Verify the CATLASS provider does not load its toolchain on import or preload."""

import subprocess
import sys


def test_provider_import_and_preload_do_not_import_catlass():
    script = """
import sys

import mojo_opset
import mojo_opset.kernels.npu_a5_catlass as provider
import mojo_opset.kernels.npu_a5_catlass.flash_attention_score  # noqa: F401  -- registers the custom op
import mojo_opset.kernels.npu_a5_catlass.flash_attention_score_grad  # noqa: F401  -- registers the custom op
import mojo_opset.kernels.npu_a5_catlass.log_softmax  # noqa: F401  -- registers the custom op
import mojo_opset.kernels.npu_a5_catlass.matmul  # noqa: F401  -- registers the custom op
import mojo_opset.kernels.npu_a5_catlass.mm  # noqa: F401  -- registers the custom op
import mojo_opset.kernels.npu_a5_catlass.reduce_mean  # noqa: F401  -- registers the custom op

assert provider.OPS == {
    "flash_attention_score": "flash_attention_score",
    "flash_attention_score_grad": "flash_attention_score_grad",
    "log_softmax": "log_softmax",
    "matmul": "matmul",
    "mm": "mm",
    "reduce_mean": "reduce_mean",
}
assert not hasattr(provider, "prepare")
assert "catlass" not in sys.modules

mojo_opset.preload(
    "flash_attention_score",
    "flash_attention_score_grad",
    "log_softmax",
    "mm",
    "matmul",
    "reduce_mean",
    implementation="catlass",
    target="npu.a5",
)
assert "catlass" not in sys.modules
assert "mojo_opset.kernels.npu_a5_catlass._kernels" not in sys.modules
assert "mojo_opset.kernels.npu_a5_catlass._log_softmax_kernels" not in sys.modules
assert "mojo_opset.kernels.npu_a5_catlass._reduce_mean_kernels" not in sys.modules
assert "mojo_opset.kernels.npu_a5_catlass._fa_fwd_kernels" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)
