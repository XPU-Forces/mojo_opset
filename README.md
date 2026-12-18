# Mojo Opset

PyTorch operators with config-based implementation selection. Public APIs are
exposed through `functions` and `modules`; `kernels` contains their implementations.

```text
modules/    torch.nn.Module wrappers
    ↓
functions/  ordinary functions, autograd orchestration and dispatch
    ↓
kernels/    kernel implementations and Python/custom-op wrappers
```

## Quick start

Requires Python 3.10 or newer and a matching accelerator PyTorch environment.
For NPU, install the main package with its compiler and native library dependencies:

```sh
python -m pip install 'mojo-opset[npu]'
```

For Python/Triton source development:

```sh
python -m pip install -e .
```

```python
import torch
from mojo_opset import functions, modules

x = torch.randn(8, 1024, device="npu", dtype=torch.bfloat16)
y = functions.silu(x)  # Uses configuration for the detected target.
y_ref = functions.silu(x, implementation="torch")
norm = modules.RMSNorm(1024, implementation="triton").npu()
y = norm(x)
```

The main package contains Python/Triton code. The `npu` extra installs the 910B
and 950PR native lib packages; runtime dispatch loads only the matching provider.
Both lib packages must provide wheels for the installation's Python/CPU platform.

After an editable install, compile and install the required native lib with
`bash build.sh --native npu_a2` in the matching toolchain environment. Python/Triton-only
development does not require compiling native code.
See the [native build guide](native/README.md) for build and release commands.

For `vision_pos_embed_interp`, `bash build.sh npu_a2` or
`bash build.sh npu_a5/sku_950pr` installs precompiled vector functions for
BF16 interpolation. Triton uses its portable interpolation path when the
matching provider library is absent. On A3 devices such as `Ascend910_9382`,
set `MOJO_ASCEND_ARCH=a2` before importing Mojo Opset if automatic detection fails.

## Operator support

See [operator support](docs/operator_support.md) for available implementations.

## Targets and configuration

Target identity is `platform.arch[.sku]`, for example `npu.a2`,
`npu.a2.910b4`, `npu.a5.950pr` or `npu.a5.950dt`.

Defaults live in [mojo_opset/config](mojo_opset/config): `npu_a2.yaml`,
`npu_a5.yaml`, `ilu.yaml` and `mlu.yaml`. Selection precedence is:

```text
explicit implementation= → exact SKU config → architecture config
```

This is configuration inheritance, not execution fallback. Use exact
implementation names from the support table, or `torch`.

An external YAML file can override just a few entries:

```yaml
npu.a2:
  rms_norm_infer: torch_npu
```

Load it explicitly before calling operators or compiling a model:

```python
from mojo_opset import config

config.reload_config("/path/to/overrides.yaml")
# Also accepts a directory of YAML files.
```

Alternatively, set the environment variable before the first configuration
read (normally the first operator call that needs configured dispatch):

```sh
export MOJO_OPS_CONFIG_PATH=/path/to/overrides.yaml
# A directory of YAML files is accepted here too.
```

Both methods overlay only the specified entries on packaged defaults.
Each reload starts fresh; earlier overrides do not accumulate.

`reload_config(path)` uses the explicit path; `reload_config()` reads
`MOJO_OPS_CONFIG_PATH`, or restores defaults if unset. Call it after changing
the environment variable to refresh cached configuration.

Configuration and kernel implementations load on first use and are cached;
importing `mojo_opset` does not load them.

Before a cold fullgraph capture, preload the selected implementation or perform
an eager call:

```python
from mojo_opset import preload

preload("silu", implementation="triton")
compiled = torch.compile(
    lambda x: functions.silu(x, implementation="triton"), fullgraph=True
)
```

`preload` imports wrappers without executing kernels. Config/API changes can
trigger recompilation; a backward keeps the implementation selected by its
forward. Reload configuration between calls, not during graph capture.

## Testing

Run in the matching accelerator environment. Target and implementation default
to device detection and config; override with `--mojo-target npu.a2` and
`--mojo-implementation triton` when needed.

```sh
# Framework and operator CPU contract tests (no accelerator required).
pytest tests/framework tests/cpu

# Accuracy and training bitwise checks (inference runs accuracy only).
pytest tests/functions tests/modules

# Run either check separately.
pytest tests/functions tests/modules --check accuracy
pytest tests/functions tests/modules --check bitwise

# Multi-NPU sharded runner (auto-shards large test groups, caps CPU threads, and reuses CPU dual-reference cache).
python -m tests._runner --implementation triton --cards 8
python -m tests._runner --target npu.a5.950pr --implementation native --devices 0,1,2,3

# Incremental run against a base ref, or local fast single-reference debugging on device (not for CI).
python -m tests._runner --implementation triton --cards 8 --base-ref origin/master
pytest tests/functions/test_gemm.py --mojo-implementation triton --mojo-ref-device device

# Performance: device time, end-to-end time and allocator memory.
pytest tests/performance
```

Performance tests use rotating inputs and exclude warmup. Run them on an idle
device; ordinary `pytest` does not collect them. Results are saved to
`tests/performance/results/current.json` (git-ignored).

See [performance testing](docs/performance_test.md) for options and report comparison.

## Contributing

Commit subjects and PR titles must use `[Feat]`, `[Fix]`, `[Refactor]`, or `[Doc]`,
followed by a space and a description starting with a lowercase letter and ending
with a single period. For example:

```text
[Feat] add 910b community operator checks.
```

Keep PR history linear: rebase your branch onto `master` instead of merging
`master` into it. PR branches must not contain merge commits.

The [910B CI workflow](.github/workflows/npu-910b.yml) checks commit/PR titles and
accuracy test declarations, then runs accuracy and bitwise tests for `triton`,
`torch_npu` and `native` on Ascend 910B3. The NPU jobs use Python 3.11,
CANN 9.2.0, PyTorch 2.12.0 and `torch-npu==2.12.0.post3`.

To match the 910B CI workflow's `triton` job, install Triton Ascend locally.

```sh
python -m pip install triton-ascend==3.6.1.dev2 -i https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly
```

Incremental CI selects NPU devices and test files from declarative rules in
[tests/ci/test_selection_public.yaml](tests/ci/test_selection_public.yaml).
When adding, modifying or removing an operator, backend implementation, helper
module, native source directory or test file, update
`tests/ci/test_selection_public.yaml` so every path maps to the affected
`<910b|950>/<triton|torch_npu|native|performance>` jobs and complete test files
(use `[]` when an operator has no performance benchmark yet). When deleting
files, remove the deleted paths from `rules` (delete the rule or operator entry
if no paths remain, and remove retired `<hardware>/<impl>` jobs or deleted test
files from `jobs`).

