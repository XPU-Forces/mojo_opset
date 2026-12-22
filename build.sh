#!/usr/bin/env bash
# Build pure Python, native lib, or distributed packages for development or release.
set -euo pipefail

usage() {
    printf 'Usage: bash build.sh [--wheel]\n       bash build.sh --native <provider> [--ops op1,op2 | --wheel]\n       bash build.sh --dist <provider> [--ops op1,op2 | --wheel]\n       bash build.sh --native <provider> [--native <provider>...] [--dist <provider>...]\nWithout --wheel, install the pure Python main package (default) or compile and editable-install the requested native/dist provider(s).\nWith --wheel, build exactly one distribution wheel into dist/ (main Python, one --native provider, or one --dist provider).\nNative and dist builds require a configured Python/vendor toolchain and source dependencies.\n'
}

build_wheel=0
ops=""
native_providers=()
dist_providers=()

while (($#)); do
    arg="$1"
    shift
    case "$arg" in
        --help|-h) usage; exit 0 ;;
        --wheel) build_wheel=1 ;;
        --native)
            if [[ -z "${1:-}" || "$1" == -* ]]; then usage >&2; exit 2; fi
            native_providers+=("$1")
            shift
            ;;
        --dist)
            if [[ -z "${1:-}" || "$1" == -* ]]; then usage >&2; exit 2; fi
            dist_providers+=("$1")
            shift
            ;;
        --ops)
            if [[ -n "$ops" || -z "${1:-}" || "$1" == -* ]]; then usage >&2; exit 2; fi
            ops="$1"
            shift
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
done

total_targets=$((${#native_providers[@]} + ${#dist_providers[@]}))
if ((build_wheel)) && [[ -n "$ops" ]]; then
    printf 'Release wheels require a complete provider. Omit --ops.\n' >&2
    exit 2
fi
if ((build_wheel)) && ((total_targets > 1)); then
    printf 'Release --wheel builds one distribution at a time.\n' >&2
    exit 2
fi
if [[ -n "$ops" ]] && ((total_targets != 1)); then
    printf '--ops requires a single --native or --dist provider.\n' >&2
    exit 2
fi

cd "$(dirname "$0")"

# The publishing service uploads every artifact in dist/. Do not mix releases.
if ((build_wheel)); then
    shopt -s nullglob
    existing=(dist/*.whl dist/*.tar.gz)
    if ((${#existing[@]})); then
        printf 'dist/ already contains release artifacts; move them out before building.\n' >&2
        exit 1
    fi
fi

if ((total_targets == 0)); then
    if ((build_wheel)); then
        python -m pip wheel . --no-build-isolation --no-deps -w dist
    else
        python -m pip install --no-build-isolation --no-deps -e .
    fi
    exit 0
fi

for provider in "${native_providers[@]}"; do
    export MOJO_NATIVE_PROVIDER="$provider"
    python - <<'PY'
from pathlib import Path
from _packaging import native_provider

native_provider(Path.cwd())
PY
    bash native/build.sh "$provider" ${ops:+"$ops"}
    if ((build_wheel)); then
        python -m pip wheel ./native --no-build-isolation --no-deps -w dist
    else
        python -m pip install --no-build-isolation --no-deps -e ./native
    fi
done

for provider in "${dist_providers[@]}"; do
    if [[ ! -d distributed ]]; then
        printf 'Distributed package sources are not present in this checkout.\n' >&2
        exit 2
    fi
    export MOJO_DIST_PROVIDER="$provider"
    python - <<'PY'
from pathlib import Path
from _packaging import dist_provider

dist_provider(Path.cwd())
PY
    bash distributed/build.sh "$provider" ${ops:+"$ops"}
    if ((build_wheel)); then
        python -m pip wheel ./distributed --no-build-isolation --no-deps -w dist
    else
        python -m pip install --no-build-isolation --no-deps -e ./distributed
    fi
done
