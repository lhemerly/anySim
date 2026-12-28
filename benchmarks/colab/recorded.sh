#!/usr/bin/env bash
# Replay just the 68 groups represented in the published Tesla T4 results.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="/content/venv/bin:$PATH" WORKERS=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
bash benchmarks/colab/suite.sh primary
python benchmarks/colab/warp_engine.py --profile default --out results/default
python benchmarks/colab/warp_engine.py --profile inactive --cases cart stabilize --out results/inactive
python benchmarks/colab/warp_engine.py --profile unordered --cases stack walker gait --out results/diagnostics/unordered
