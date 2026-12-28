#!/usr/bin/env bash
# Reproduce one complete NVIDIA comparison in the current Colab VM.
# Timing starts within each backend, after initialization and warmup.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="/content/venv/bin:$PATH" WORKERS=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
run=benchmarks/colab/run.sh
export OUTPUT=results/data

primary() {
    "$run" anysim --worlds 4096 1024 128 1
    for backend in performance mjwarp mujoco genesis; do
        "$run" "$backend" --worlds 4096
    done
}

scaling() {
    for backend in mjwarp mujoco performance genesis; do
        "$run" "$backend" --worlds 1024 128 1
    done
}

secondary() {
    python benchmarks/colab/warp_engine.py --profile default --out results/default
    python benchmarks/colab/warp_engine.py --profile inactive --cases cart stabilize --out results/inactive
    for profile in unordered stock; do
        python benchmarks/colab/warp_engine.py --profile "$profile" --cases stack walker gait --out "results/diagnostics/$profile"
    done
    "$run" anysim-f1 --worlds 4096
    for pair in 4-16 8-32 16-8; do
        opts=(--substeps "${pair%-*}" --iterations "${pair#*-}" --worlds 4096 --resume --out "results/sweep/$pair")
        python benchmarks/adapters/compare.py --engine anysim "${opts[@]}" --cases cart arm drop stack walker
        python benchmarks/adapters/compare.py --engine anysim "${opts[@]}" --cases gait --steps 128
    done
    python benchmarks/adapters/refine.py --threads "$WORKERS" --out results/refined
}

replicate() {
    for backend in genesis mujoco mjwarp performance anysim; do
        OUTPUT=results/repeat/data "$run" "$backend" --worlds 4096
    done
}

case "${1:-all}" in
    primary|scaling|secondary|replicate) "$1" ;;
    all) primary; secondary; scaling; replicate ;;
    *) echo "Expected primary, scaling, secondary, replicate or all" >&2; exit 2 ;;
esac
