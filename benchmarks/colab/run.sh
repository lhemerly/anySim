#!/usr/bin/env bash
# Run in the uncompressed payload root of a fresh NVIDIA Colab VM.
set -euo pipefail
cd "$(dirname "$0")/../.."
command=${1:?Supply anysim, mujoco, genesis, performance or mjwarp}
shift
: "${WORKERS:?Set WORKERS to the number of available CPU workers}"
: "${OUTPUT:=results/data}"
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS="$WORKERS" RAYON_NUM_THREADS="$WORKERS" QD_NUM_THREADS="$WORKERS"
ulimit -c 0
mkdir -p "$OUTPUT"
exec 9>.bench.lock
flock -n 9 || { echo 'Another benchmark is running.' >&2; exit 1; }
options=()
case "$command" in
    mjwarp)
        exec python benchmarks/colab/warp_engine.py --out "$OUTPUT" --resume "$@"
        ;;
    performance)
        options=(--performance)
        command=genesis
        OUTPUT=${OUTPUT%/data}/performance
        ;;
    anysim|anysim-f1|mujoco|genesis) ;;
    *) echo "Unknown engine $command" >&2; exit 1 ;;
esac
common=(--engine "$command" --out "$OUTPUT" --threads "$WORKERS" --resume "${options[@]}" "$@")
python benchmarks/adapters/compare.py "${common[@]}" --cases cart arm drop stack walker --steps 32
python benchmarks/adapters/compare.py "${common[@]}" --cases stabilize gait --steps 128
