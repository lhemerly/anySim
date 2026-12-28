#!/usr/bin/env bash
# Optional comparison environments for Linux x86-64 and the RX 6600 XT.
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${ANYSIM_BENCH_HOME:-$HOME/.cache/anysim/comparison}
base=${PYTHON:-python3.12}
amd=https://stable.repo.amd.com/rocm/whl-next/
"$base" -c 'import sys; assert sys.version_info[:2]==(3,12)'
for name in py312 mjx; do
    envdir="$cache/$name"
    if [[ ! -e "$envdir" ]]; then
        "$base" -m venv "$envdir"
    fi
    [[ -f "$envdir/pyvenv.cfg" ]] || { echo "Not a venv at $envdir" >&2; exit 1; }
    py="$envdir/bin/python"
    "$py" -m pip install --extra-index-url "$amd" -r "benchmarks/env/$name.txt"
    "$py" -m pip check
done
"$cache/py312/bin/python" -m rocm_sdk init
