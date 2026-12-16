"""Verify the CATLASS provider does not load its toolchain on import or preload."""

import subprocess
import sys


def test_provider_import_and_preload_do_not_import_catlass():
    script = """
import sys

import mojo_opset
import mojo_opset.kernels.npu_a5_catlass as provider
import mojo_opset.kernels.npu_a5_catlass.flash_attention_score  # noqa: F401  -- registers the custom op
import mojo_opset.kernels.npu_a5_catlass.matmul  # noqa: F401  -- registers the custom op
import mojo_opset.kernels.npu_a5_catlass.mm  # noqa: F401  -- registers the custom op

assert provider.OPS == {
    "flash_attention_score": "flash_attention_score",
    "matmul": "matmul",
    "mm": "mm",
}
assert not hasattr(provider, "prepare")
assert "catlass" not in sys.modules

mojo_opset.preload("flash_attention_score", "mm", "matmul", implementation="catlass", target="npu.a5")
assert "catlass" not in sys.modules
assert "mojo_opset.kernels.npu_a5_catlass._kernels" not in sys.modules
assert "mojo_opset.kernels.npu_a5_catlass._fa_fwd_kernels" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)
