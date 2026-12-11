#!/usr/bin/env bash
# Build one native provider for development, or one distribution for release.
set -euo pipefail

usage() {
    printf 'Usage: bash build.sh [--dist] <provider> [--ops op1,op2 | --wheel]\n       bash build.sh --wheel\nWithout --wheel, compile and install one editable lib (or dist) package.\nWith --wheel, build only the selected lib/dist wheel, or the Python main wheel if no provider is given.\nNative builds require a configured Python/vendor toolchain and source dependencies.\n'
}
build_wheel=0
build_dist=0
provider=""
ops=""
while (($#)); do
    arg="$1"
    shift
    case "$arg" in
        --help|-h) usage; exit 0 ;;
        --wheel) build_wheel=1 ;;
        --ops)
            if [[ -n "$ops" || -z "${1:-}" || "$1" == -* ]]; then usage >&2; exit 2; fi
            ops="$1"
            shift
            ;;
        --dist) build_dist=1 ;;
        *)
            if [[ -n "$provider" || "$arg" == -* ]]; then usage >&2; exit 2; fi
            provider="$arg"
            ;;
    esac
done
if [[ -z "$provider" ]] && ((!build_wheel || build_dist)); then usage >&2; exit 2; fi
if ((build_wheel)) && [[ -n "$ops" ]]; then
    printf 'Release wheels require a complete provider. Omit --ops.\n' >&2
    exit 2
fi
if ((build_dist)) && [[ -n "$ops" ]]; then
    printf 'Distributed builds do not support --ops. Omit --ops.\n' >&2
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

if [[ -n "$provider" ]]; then
    if ((build_dist)); then
        export MOJO_DIST_PROVIDER="$provider"
        python - <<'PY'
from pathlib import Path
from _packaging import dist_provider

dist_provider(Path.cwd())
PY
        bash distributed/build.sh "$provider"
        if ((build_wheel)); then
            python -m pip wheel ./distributed --no-build-isolation --no-deps -w dist
        else
            python -m pip install --no-build-isolation --no-deps -e ./distributed
        fi
    else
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
    fi
else
    python -m pip wheel . --no-build-isolation --no-deps -w dist
fi
