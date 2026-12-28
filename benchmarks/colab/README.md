# Reproducing the Colab comparison

[Measurements](REPORT.md) · [Interactive results](dashboard.html) · [Full tables](results/tables.md) · [Timing CSV](results/throughput.csv) · [Pose errors](results/accuracy.csv) · [Execution order checks](results/diagnostics.md) · [Radeon comparison](../REPORT.md)

This experiment runs anySim, native MuJoCo, MuJoCo Warp and Genesis in one fresh Google Colab runtime with an NVIDIA Tesla T4. The separate [Radeon study](../README.md) uses MJX on ROCm. The two studies have independent timing tables. The simulator remains Blood and Vulkan throughout. Python, Warp and native MuJoCo clients are external measurement tools.

## Inspect the evidence offline

Use the comparison archive or the source tree with `build/comparison/colab` present. A CPU and Python 3.12 with [two packages](../env/report.txt) are sufficient. Run these commands from the project root.

```sh
python3.12 -m venv /tmp/anysim-check
/tmp/anysim-check/bin/python -m pip install -r benchmarks/env/report.txt
PYTHON=/tmp/anysim-check/bin/python benchmarks/verify.sh
```

[Recorded software](results/platform.json), [device and loader output](results/runtime.txt) and [the isolated environment](results/packages.txt) identify the experiment. The environment inherits the image’s PyTorch 2.14.1+cu130. The package list covers its virtual environment additions. The [execution hashes](results/EXECUTION-SHA256SUMS) identify the executables, SPIR-V, clients and fixtures. The [main manifest](results/SHA256SUMS) and [diagnostic manifest](results/DIAGNOSTIC-SHA256SUMS) are relative to `build/comparison/colab`. All nine measured times appear in [samples.json](results/samples.json). [Cross-device checks](results/cross-device.csv) compare positions and rotations for common backends, with no cross-machine speed ratios.

The [report generator](report.py) uses the same [validation, trajectory metrics and dashboard](../adapters/analyze.py) as the desktop experiment. It requires the expected GPU name, driver, CPU worker count, software versions, inputs, iteration and substep counts. It checks the duration of every completed rollout, reads pose arrays without pickle and verifies their dimensions, finiteness, initial conditions and quaternion norms. [An independent arithmetic check](../crosscheck.py) recomputes all timing medians and the primary motion errors directly from the archived files.

## Workloads and timing

See the [shared model definitions](../README.md#shared-physics), [feedback equations](../README.md#feedback-equations) and [timing protocol](../README.md#timing-and-accuracy). The five-way comparison uses 4,096 independent worlds. Only anySim has additional T4 measurements at 1, 128 and 1,024 worlds. All five primary configurations use the same 60 Hz step, four 1/240 s semi-implicit Euler substeps and a solver iteration limit of eight. The 32-step sequences and 128-step feedback tasks have different horizons. The same 101 distinct inputs repeat in larger batches. Renderer, policy learning and reading back an observation tensor every step are outside this experiment.

Each reported rate is `worlds × intervals × 1e9 / median(wall_ns)` for nine timed, synchronized rollouts following three warmups. Reset, initial upload, compilation and instrumented trajectory capture are separate. Native worker-local state initialization is included in the native loop. Each engine runs separately. Each T4 configuration has one group of nine timed rollouts. Independent repeats and solver sweeps are available on the Radeon only. [All timings](results/throughput.csv) include p10 and p90 sample rates, elapsed time, and Vulkan timestamps where available.

- **anySim** runs the unmodified [Blood benchmark client](../blood/main.blood), with the same release ELF and shaders as the desktop experiment. The [launcher](blood.sh) selects its own dynamic loader and glibc because the executable needs a newer glibc than the VM supplies. The VM’s Vulkan loader and headless NVIDIA EGL library drive the T4. No kernel driver is installed. The main runs use interval fusion. The offline dashboard presents throughput for the smaller sizes in its batch scaling view.
- **Native MuJoCo 4.2.0** uses FP64. The virtual machine exposes two logical processors sharing a single virtual Xeon core. The C++ rollout pool and OpenMP feedback client use two workers where the batch permits. This is a same-VM reference, with limited CPU resources.
- **[MuJoCo Warp 4.2.0](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html)** uses the public CUDA implementation, Warp 1.20.1, FP32, and the same MJCF as the CPU. The [client](warp_engine.py) materializes the kernels, captures one full interval in a CUDA graph and replays it 32 or 128 times. Commands, feedback, scores and terminal flags stay on-device. No Python control callback runs inside a substep. There is one completion wait per timed rollout.
- **Genesis 1.7.0** uses `gs.cuda` and FP32, with both default and performance modes. The [client](../adapters/genesis_engine.py) checks the imported joint order, link masses, actuator ranges, damping, armature and final link transforms. It calls `scene.step` for each control interval and uses CUDA Torch tensors for feedback. Timing includes CPU dispatch through each engine’s API. The CPU resources available to a VM can affect these rates.

No throughput ratio implies equal physical accuracy. anySim uses maximal coordinates with projected impulses. The other engines use joint coordinates, Newton solvers and different contact and friction implementations. Eight sweeps and a cap of eight Newton iterations need different amounts of work. The position metric covers each moving body after every interval in the first 101 worlds. The native four-substep trajectory is the common reference. Only the [Radeon analysis](../REPORT.md) has separate fine-step references.

## Warp controls

The MJCF requests `tolerance=1e-8` and 20 line search iterations. The installed Warp importer raises tolerance to 1e−6. The matched client restores 1e−8 and verifies it, the integrator, solver, warm start flag, timestep, friction cone, impedance ratio and line search settings before timing. The `default` control leaves the importer tolerance unchanged. It retains the primary execution order, isolating the tolerance change.

The stack and quadruped models can have multiple simultaneous contacts. The main runs use `DeterminismType.ALL` on those scenes, including the feedback gait. The other models use the unmodified execution order. An [additional diagnostic pass](results/diagnostics.md) disables the ordering flags on the multi-contact scenes at 1e−8. It compares final positions, velocities and returns on every world after each timed rollout. Results are shown even when the replay differs. A preliminary unordered stack run failed the endpoint check and motivated logging these differences. The first three Warp pilot timings were repeated with full endpoint diagnostics before the main run.

The Warp contact pools allow one sphere contact, 32 contacts per world on average for the stack and 16 for the quadruped. Constraint capacities are 3, 96 and 48 rows respectively. The arm has no colliding pairs or stops. The cart has one row for the slider stops at ±100 m. An extra cart control with zero rows checks the cost of reserving this inactive capacity. The client rejects overflow flags, early termination, nonfinite states and incorrect integration time. A matched Warp run also requires every timed final position, velocity and accumulated reward component to match the replay within 1e−4 in its native units. The trajectory and timing checks for the other backends are in [the common protocol](../README.md#timing-and-accuracy).

The [independent CPU check](check_dynamics.py) steps Warp without a CUDA graph on three input patterns for each full horizon and compares with native MuJoCo. The [smoke test results](results/cpu-smoke.txt) come from the desktop CPU and are excluded from the T4 performance tables. They check the adapter before and after contact.

## Run on another T4

Use the comparison bundle on the build host. Keep `build/anysim`, `build/matchbench` and the SPIR-V modules together. The [payload script](payload.sh) copies only the benchmark code and fixtures, the release executables, kernels and three host compatibility libraries into an ephemeral transfer archive. The compatibility libraries are excluded from both release bundles. Use an x86-64 host whose glibc can run these executables. The original setup used Google Colab CLI 0.8.0, an authenticated account with T4 availability, and the Ubuntu 24.04 image in the platform record. A new session consumes compute units until stopped.

```sh
bash benchmarks/colab/payload.sh
colab new -s anysim-run --gpu T4
colab upload -s anysim-run build/comparison/payload.tar.gz /content/payload.tar.gz
colab exec -s anysim-run --timeout 0 <<'PY'
import subprocess
from pathlib import Path
p = Path("/content/anysim")
p.mkdir(exist_ok=False)
subprocess.run(["tar", "xzf", "/content/payload.tar.gz"], cwd=p, check=True)
subprocess.run(["bash", "benchmarks/colab/prepare.sh"], cwd=p, check=True)
subprocess.run(["bash", "benchmarks/colab/recorded.sh"], cwd=p, check=True)
PY
benchmarks/colab/fetch.sh anysim-run build/comparison/colab-rerun
colab stop -s anysim-run
colab sessions
```

Stop the session even if a run fails. The [recorded script](recorded.sh) selects the 68 published configurations. The original [suite](suite.sh) contains additional optional experiments outside this report. The first calls on a new VM spend time compiling CUDA kernels. The initial measurements used the same per-backend commands in stages so the driver and imported solver settings could be checked. Set `WORKERS=2` and put `/content/venv/bin` on `PATH` before calling [a single backend](run.sh). Use a fresh output folder for a new experiment. `--resume` only skips existing pairs after matching the workload and checking the requested profile.

To analyze compatible reruns, use `python benchmarks/colab/report.py --raw build/comparison/colab-rerun --out build/comparison/recomputed-t4`. Different images, driver revisions or GPU models need a separate platform manifest and report. The included checks intentionally bind the archived results to the recorded hardware. [Warp policy and import tests](test_warp.py) also run on CPU with `mujoco-warp==4.2.0`, `mujoco-core==4.2.0`, `warp-lang==1.20.1` and `numpy==2.5.5` installed in a separate environment.
