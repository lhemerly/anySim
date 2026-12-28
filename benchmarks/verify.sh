#!/usr/bin/env bash
# Offline integrity and consistency checks for the measured release. Never times a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${ANYSIM_BENCH_HOME:-$HOME/.cache/anysim/comparison}
if [[ -n ${PYTHON:-} ]]; then
    py=$PYTHON
elif [[ -x "$cache/report-only/bin/python" ]]; then
    py="$cache/report-only/bin/python"
elif [[ -x "$cache/py312/bin/python" ]]; then
    py="$cache/py312/bin/python"
else
    py=python3.12
fi
if [[ ! -f benchmarks/results/SHA256SUMS || ! -d build/comparison/data ]]; then
    echo "This check needs the comparison archive with raw measurements." >&2
    exit 1
fi
sha256sum --quiet --check benchmarks/results/BUILD-SHA256SUMS
sha256sum --quiet --check benchmarks/colab/results/EXECUTION-SHA256SUMS
(
    cd build/comparison
    sha256sum --quiet --check ../../benchmarks/results/SHA256SUMS
    sha256sum --quiet --check ../../benchmarks/results/mjx-stock/SHA256SUMS
    cd colab
    sha256sum --quiet --check ../../../benchmarks/colab/results/SHA256SUMS
    sha256sum --quiet --check ../../../benchmarks/colab/results/DIAGNOSTIC-SHA256SUMS
)
for file in benchmarks/results/mjx-stock/*.json; do
    cmp "$file" "build/comparison/diagnostics/mjx-stock/${file##*/}"
done
echo "Verified source, executable, fixture, measurement and diagnostic hashes."
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export OPENBLAS_NUM_THREADS=1
"$py" benchmarks/adapters/analyze.py --raw build/comparison --out "$scratch"
"$py" benchmarks/colab/report.py --raw build/comparison/colab --out "$scratch/colab"
"$py" benchmarks/crosscheck.py --out "$scratch/colab/cross-device.csv"
"$py" benchmarks/colab/test_report.py
cmp benchmarks/results/refinement.csv "$scratch/refinement.csv"
for name in throughput.csv accuracy.csv SHA256SUMS samples.json summary.json tables.md; do
    cmp "benchmarks/results/$name" "$scratch/$name"
    cmp "benchmarks/colab/results/$name" "$scratch/colab/$name"
done
for name in DIAGNOSTIC-SHA256SUMS diagnostic-samples.json diagnostics.md diagnostics.csv cross-device.csv; do
    cmp "benchmarks/colab/results/$name" "$scratch/colab/$name"
done
cmp benchmarks/dashboard.html "$scratch/dashboard.html"
cmp benchmarks/colab/dashboard.html "$scratch/colab/dashboard.html"
echo "Both sets of recomputed data, tables and dashboards match byte for byte."
