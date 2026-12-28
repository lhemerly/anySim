#!/usr/bin/env bash
# Runs *only* the external measurement clients. No Python runtime is linked to anySim.
set -euo pipefail
cd "$(dirname "$0")/.."
runner="$PWD/benchmarks/run.sh"
cache=${ANYSIM_BENCH_HOME:-$HOME/.cache/anysim/comparison}
out=${ANYSIM_BENCH_OUT:-build/comparison}
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=4 QD_NUM_THREADS=6
ulimit -c 0
client=${1:?Usage: benchmarks/run.sh ENGINE [options] or benchmarks/run.sh suite}
shift
mkdir -p "$out"

suite() {
    local engine
    make build/matchbench
    "$runner" models
    # Sequential execution. Include the full reference population in each replay.
    for engine in anysim mujoco genesis mjx; do
        if [[ "$engine" == mjx ]]; then
            "$runner" "$engine" --cases cart arm drop stack --resume
            "$runner" mjx-ordered --cases walker --resume
            "$runner" mjx-ordered --cases gait --steps 128 --resume
        else
            "$runner" "$engine" --resume
            "$runner" "$engine" --cases gait --steps 128 --resume
        fi
        "$runner" "$engine" --cases stabilize --steps 128 --resume
    done
    for engine in anysim-step anysim-f1 anysim-compact; do
        "$runner" "$engine" --resume
        if [[ $engine != anysim-step ]]; then
            "$runner" "$engine" --cases stabilize gait --steps 128 --resume
        fi
    done
    "$runner" mujoco-numpy --cases stabilize --steps 128 --out "$out/feedback_numpy" --resume
    "$runner" crossover
    "$runner" sweep
    "$runner" refine
    "$runner" performance
    "$runner" scale
    "$runner" replicate
    "$runner" report
}

replicate() {
    local engine
    local opts=(--worlds 4096 --out "$out/replicate" --resume)
    for engine in anysim mujoco genesis; do
        "$runner" "$engine" "${opts[@]}"
        "$runner" "$engine" "${opts[@]}" --steps 128 --cases stabilize gait
    done
    opts=(--worlds 4096 --out "$out/replicate/performance" --performance --resume)
    "$runner" genesis "${opts[@]}"
    "$runner" genesis "${opts[@]}" --steps 128 --cases stabilize gait
}

scale() {
    local engine
    for engine in anysim genesis mjx mujoco; do
        "$runner" "$engine" --cases stabilize --steps 128 --worlds 16384 65536 --resume
    done
    "$runner" genesis --cases stabilize --steps 128 --worlds 16384 65536 --performance --out "$out/performance" --resume
}

crossover() {
    local engine
    for engine in anysim mujoco anysim-step; do
        "$runner" "$engine" --worlds 2 4 8 16 32 64 256 512 --out "$out/crossover" --resume
    done
    for engine in anysim mujoco; do
        "$runner" "$engine" --cases stabilize gait --steps 128 --worlds 2 4 8 16 32 64 256 512 --out "$out/crossover" --resume
    done
}

sweep() {
    local pair sub it
    local -a opts
    for pair in 4-4 4-16 4-32 8-8 8-16 16-8 8-32 16-16 16-32; do
        sub=${pair%-*}
        it=${pair#*-}
        opts=(--substeps "$sub" --iterations "$it" --worlds 4096 --resume --out "$out/sweep/$pair")
        "$runner" anysim "${opts[@]}" --cases cart arm drop stack walker
        "$runner" anysim "${opts[@]}" --cases gait --steps 128
    done
}

performance() {
    local opts=(--performance --out "$out/performance" --resume)
    "$runner" genesis "${opts[@]}"
    "$runner" genesis "${opts[@]}" --cases stabilize gait --steps 128
}

diagnostics() {
    "$runner" mjx-stock --cases walker --worlds 1024 4096 --out "$out/diagnostics"
    "$runner" mjx-stock --cases gait --steps 128 --worlds 4096 --out "$out/diagnostics"
}

case "$client" in
    suite|sweep|performance|crossover|scale|replicate|diagnostics)
        "$client"
        exit 0;;
esac
envname=py312
[[ $client == mjx* ]] && envname=mjx
export VIRTUAL_ENV="$cache/$envname"
export PATH="$VIRTUAL_ENV/bin:$PATH"
if ! [[ -x "$VIRTUAL_ENV/bin/python" ]]; then
    echo "Missing $VIRTUAL_ENV/bin/python. See benchmarks/README.md." >&2
    exit 1
fi
case "$client" in
    models) exec python benchmarks/adapters/models.py "$@";;
    report) exec python benchmarks/adapters/analyze.py --raw "$out" "$@";;
    check) exec python -m unittest discover -s benchmarks/adapters -p 'test_*.py' "$@";;
esac
# Prevent a second suite in this cache from timing another engine concurrently.
exec 9>"$cache/measurement.lock"
flock -x 9
case "$client" in
    refine) exec python benchmarks/adapters/refine.py --out "$out/refined" "$@";;
    mjx|mjx-stock|mjx-ordered|mjx-check)
        export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.24
        export JAX_COMPILATION_CACHE_DIR="$cache/jax-cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
        # Only use this process-local workaround on the tested Navi 23 system.
        if [[ ${ANYSIM_RX6600XT:-auto} == 1 ]] ||
           { [[ ${ANYSIM_RX6600XT:-auto} == auto ]] && grep -qsx 0x73ff /sys/class/drm/card[0-9]/device/device; }; then
            export HSA_OVERRIDE_GFX_VERSION=10.3.0 JAX_PLATFORMS=rocm
            export XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_gemm_rewrite_size_threshold=1000000000'
        fi
        if [[ -n ${ANYSIM_JAX_FLAGS:-} ]]; then
            export XLA_FLAGS="${XLA_FLAGS:-} $ANYSIM_JAX_FLAGS"
        fi
        if [[ $client == mjx-check ]]; then
            exec python benchmarks/adapters/check_ordered.py
        fi;;
    genesis|genesis-cpu)
        if [[ $client == genesis ]] && python -c 'import rocm_sdk' 2>/dev/null; then
            ROCM_PATH=$(python -m rocm_sdk path --root)
            export ROCM_PATH HIP_PATH="$ROCM_PATH"
            export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH"
        fi
        export QD_OFFLINE_CACHE_FILE_PATH="$cache/qd-cache" GS_CACHE_DIR="$cache/gs-cache" PYOPENGL_PLATFORM=egl;;
    anysim*) make -s build/matchbench;;
esac
exec python benchmarks/adapters/compare.py --engine "$client" --out "$out/data" "$@"
