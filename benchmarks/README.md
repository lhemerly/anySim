# Reproducing the physics comparison

This page covers the Radeon RX 6600 XT study and the shared physics protocol. The separate [Tesla T4 study](colab/REPORT.md) has [Colab instructions](colab/README.md) and an [interactive comparison with MuJoCo Warp](colab/dashboard.html).

See the [Radeon measurements](REPORT.md), [full tables](results/tables.md), [interactive charts](dashboard.html), [individual timed samples](results/samples.json), [rates](results/throughput.csv) and [trajectory checks](results/accuracy.csv). Each throughput number comes from the wall clock on its own machine. Use the source tree or the companion `anysim-comparison.tar.gz` for the linked adapters and replay files. The smaller engine archive includes the Blood client source, shaders and reports.

## Boundary between the simulator and the benchmark

The [anySim client](blood/main.blood) is a separate Blood workspace member. It uses the same public `Batch` operations as an application. [Cart-pole](blood/task.glsl) and [quadruped](blood/gait/task.glsl) feedback run in the existing Vulkan environment interface. The client loads a JSON request and a binary stimulus file, then emits measurements and independent pose samples.

The `adapters` directory is an external test rig. Python generates paired inputs, invokes the Blood executable as a separate process, calls competing engines through their own APIs and checks measurements. A small [MuJoCo C client](adapters/mujoco_feedback.c) runs the two CPU feedback loops in native code with OpenMP. Neither adapter code nor third-party physics libraries are part of anySim. The engine, shaders, examples, CLI and native test suite still build and run without Python, MuJoCo, ROCm or Genesis.

## Inspect saved runs without a GPU

Open [dashboard.html](dashboard.html) directly in a browser. All data for the charts and motion viewer are inside the file. On the original workstation, run [`benchmarks/verify.sh`](verify.sh) from the project root to check the recorded digests and reproduce the tables and dashboard in a temporary directory.

Use the **comparison archive** for the raw arrays and adapters. To regenerate the tables and dashboard on a CPU, run these commands from its extracted `anysim` folder. The tested CPython 3.12 environment contains only [NumPy and MuJoCo Core](env/report.txt). You can skip this step when using a full comparison environment.

```sh
(cd build/comparison && sha256sum --check --quiet ../../benchmarks/results/SHA256SUMS)
(cd build/comparison && sha256sum --check --quiet ../../benchmarks/results/mjx-stock/SHA256SUMS)
report_env="$HOME/.cache/anysim/comparison/report-only"
python3.12 -m venv "$report_env"
"$report_env/bin/python" -m pip install -r benchmarks/env/report.txt
"$report_env/bin/python" benchmarks/adapters/analyze.py --out build/recomputed
cmp benchmarks/results/throughput.csv build/recomputed/throughput.csv
cmp benchmarks/results/accuracy.csv build/recomputed/accuracy.csv
cmp benchmarks/dashboard.html build/recomputed/dashboard.html
```

After installing the two dependencies, `PYTHON="$report_env/bin/python" benchmarks/verify.sh` performs the complete check. The first manifest covers the verified runs and fine references. The second covers the excluded stock MJX diagnostics. From the companion archive root, `sha256sum --check --quiet benchmarks/results/BUILD-SHA256SUMS` also checks the archived executable files, shader modules, fixtures, adapter sources and dependency lists against the measured release. New wall-clock measurements require the corresponding simulator.

## Machine and setup

The [recorded platform](results/platform.json) used one AMD Radeon RX 6600 XT with 8 GiB, an Intel i7-8700K with six online physical cores and one thread per core, Linux 7.3.8-1-cachyos and automatic device clocks. The desktop remained active. The Vulkan driver was RADV, Mesa 26.3.2. See [native build prerequisites](../README.md#run-it). Use the project root for the commands below.

```sh
make build/matchbench
make check
blood test --timeout 120
```

For the optional comparison tools, the tested platform is x86-64 Linux with CPython 3.12.16, GCC with OpenMP, a working Vulkan compute driver and a working AMD compute device. [AMD's ROCm packages](https://github.com/ROCm/TheRock/blob/main/RELEASES.md) are large. The script uses two dedicated virtual environments under `~/.cache/anysim/comparison`. Set `ANYSIM_BENCH_HOME` to change this location. The [CPU and Genesis packages](env/py312.txt) and [MJX packages](env/mjx.txt) are pinned to the versions on this machine. No root privileges or driver installation are needed on an already configured system.

```sh
PYTHON=python3.12 benchmarks/setup.sh
benchmarks/run.sh check
benchmarks/run.sh mjx-check
benchmarks/run.sh suite
```

[Genesis](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/genesis/__init__.py) runs on its experimental AMD GPU backend with Torch 2.14.0+rocm10.2.0 and Quadrants 1.6.0, targeting gfx1032. [MuJoCo MJX](https://mujoco.readthedocs.io/en/latest/mjx.html) uses JAX 0.11.2 with ROCm 10.2.0. For this Navi 23 device, the MJX process uses `HSA_OVERRIDE_GFX_VERSION=10.3.0`, disables Triton GEMM and raises the XLA GEMM rewrite threshold to 1,000,000,000. Without the compatibility settings, these JAX builds could not compile all fixtures on this GPU. They affect only the MJX subprocess. The script detects PCI device 0x73ff. Set `ANYSIM_RX6600XT=0` to disable the workaround. [MuJoCo Warp](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html) is a separate backend. No CUDA or Warp result is implied here.

### MJX on the quadruped

The regular five fixtures use standard JAX indexed additions. For both quadruped cases, every scale uses a separately named `mjx-ordered` adapter. Ordinary full-width JAX on this ROCm configuration produced different contact trajectories between calls. Attempts to use built-in deterministic compilation sometimes produced nonfinite values. See [run notes and unranked timings](results/run-notes.md). [OpenXLA documents GPU execution determinism](https://openxla.org/xla/determinism), including addition order in parallel scatter operations.

For these two cases a [process-local compiler rule](adapters/mjx_ordered.py) implements small, single-axis FP32 scatter additions with a mask and a reduction over the update axis. Contributions to the same destination are summed together, and out-of-range indices drop. Remaining operations use the original JAX lowering. This changes arithmetic order and potentially throughput. The MJX package, equations, solver, batch width and simulation parameters remain the same. The rule uses a private compiler function in JAX 0.11.2. The [GPU test](adapters/check_ordered.py) checks the selected compiled operations and results against explicit additions for six rewritten and two fallback shapes. These results apply to the named adapter. They should not be quoted as standard MJX performance.

All worlds run in one vectorized JAX batch. On quadrupeds an on-device Boolean enables replay sampling in the same compiled function. Each of the nine measured final coordinate arrays is checked against the replay. The run must also pass another identical call and the maximum component range across calls must be below 0.0001. The components have different units, including meters, unit quaternion components and radians. This test checks repeatability within a backend. Position error between backends is reported separately in millimeters.

## Selected reruns

Run one engine at a time. The wrapper imports the appropriate environment and accepts flags from [compare.py](adapters/compare.py). A complete sweep can take a while, particularly the large MJX stacks. Use a new output directory for custom trials. The full suite uses `--resume` to reuse complete rows with matching settings and inputs. Change the output directory after a software, hardware or driver change.

```sh
export ANYSIM_BENCH_OUT=build/check-run
benchmarks/run.sh models
for engine in anysim mujoco genesis
do
    benchmarks/run.sh "$engine" --worlds 4096 --cases walker
    benchmarks/run.sh "$engine" --worlds 4096 --steps 128 --cases stabilize gait
done
benchmarks/run.sh mjx --cases stabilize --worlds 4096 --steps 128
benchmarks/run.sh mjx-ordered --cases walker --worlds 4096
benchmarks/run.sh mjx-ordered --cases gait --worlds 4096 --steps 128
```

`benchmarks/run.sh crossover` adds eight CPU and Vulkan batch sizes to the main four. `benchmarks/run.sh sweep` changes individual solver budgets in anySim. `benchmarks/run.sh refine` produces untimed native FP64 references. `benchmarks/run.sh performance` tests Genesis's optional performance mode at all four primary world counts (1, 128, 1,024 and 4,096). `benchmarks/run.sh scale` runs closed-loop cart balance at 16,384 and 65,536 worlds. `benchmarks/run.sh replicate` repeats anySim, native MuJoCo and both Genesis modes at 4,096 worlds. `benchmarks/run.sh diagnostics` separately measures the stock JAX path on the two quadruped fixtures and saves run-to-run variation. Diagnostic records are excluded from the comparison. The [suite script](run.sh) has the full command list. Linux `flock` keeps measured processes using one cache from running concurrently.

With a full comparison environment, the following commands use the same analyzer on the provided runs under `build/comparison`.

```sh
unset ANYSIM_BENCH_OUT
benchmarks/run.sh report --out build/recomputed
cmp benchmarks/results/throughput.csv build/recomputed/throughput.csv
cmp benchmarks/results/accuracy.csv build/recomputed/accuracy.csv
```

The [offline viewer](dashboard.html) includes side projections for world indices 0, 50 and 100 from the 4,096-world checks. It also includes the world with the largest body position difference between the matched anySim and native MuJoCo runs, and the 64-substep native reference. **Jump to peak vs MuJoCo** selects the measured frame, world and settings of that peak. The viewer stores a float32 copy of these poses for display and computes 3D frame distances for the selected world. Full statistics use the original arrays, all 101 probes and all post-integration intervals.

The verifier checks the recorded operating system kernel, Vulkan driver, engine builds and JAX settings against the [platform record](results/platform.json). It rejects missing groups, wrong counts, changed input hashes, software fallbacks, incomplete intervals, nonfinite data, replay discrepancies and mismatched initial states. It verifies this specific six-core Radeon experiment. The `--partial` option is for diagnostics only. Recorded poses are in `.npz` files with one array `poses[frame, world, dynamic_body, component]`. Components are x, y, z in meters and the unit quaternion w, x, y, z. Frame zero is the starting state.

## Shared physics

[One description](adapters/models.py) generates every [MJCF and anySim JSON pair](fixtures/). Body frames coincide with centers of mass. The generator computes the analytic inertia of each homogeneous box, sphere or solid capsule including the hemispheres. The adapters check masses, inertia, active gear ratios, gravity, friction, actuator channels and zero passive damping. The Genesis adapter maps the native joint order, checks link masses, damping, armature and the final link transforms against a separate forward kinematics pass.

| Setting | Value |
|---|---|
| Units | m, kg, s, radians, N and N·m |
| Control interval | 1/60 s |
| Integrator | Semi-implicit Euler, 4 discrete substeps at 1/240 s |
| Solver | 8 sweeps or maximum Newton iterations per substep |
| Gravity | (0, 0, −9.81) m/s² |
| Contact | Sliding friction 0.8, no explicit bounce, zero geometric margin, no CCD |
| Input | Deterministic float32 phases, widened for native MuJoCo |
| Exclusions | Renderer, training, random resets, sleep-based acceleration, early episode exits |

**Limits of the match.** The equations solved are different. anySim uses maximal 3D coordinates, FP32 and graph-colored projected impulses, with discrete contact correction and zero slop. Native MuJoCo uses FP64. MJX and Genesis use FP32. All three competitors use articulated coordinates and Newton solves with an eight-iteration cap, tolerance 1e−8, line-search cap 20 and line-search tolerance 0.01. A Newton solve can finish early. Eight iterations do not guarantee equal work or equal accuracy. Contacts use elliptic friction and MuJoCo-style compliance (`solref="0.01 1"`, `solimp="0.9 0.95 0.001"`). Models without ground contacts use the pyramidal setting. The MJCF disables warm starts and anySim sets `warm_start=0`. Genesis uses its own solver history behavior with MuJoCo compatibility enabled, hibernation disabled and dense solving. Contact manifold construction, joint stabilization, limit handling and arithmetic differ. The untimed accuracy tests quantify the consequences.

| Scene | Physical model and command |
|---|---|
| `cart` | 1 kg cart on an x slider with stops at ±100 m, 0.1 kg upright pole with COM 0.5 m from pivot and transverse inertia m/12. Sinusoidal force of amplitude 0.90 N. |
| `arm` | Two 0.42 kg capsules, cylinder half-length 0.20 m, radius 0.045 m. Two y hinges, distal torque up to 0.54 N·m. |
| `drop` | 1 kg sphere of radius 0.10 m starting at 0.70 m plus a height offset over a plane. |
| `stack` | Five 1 kg boxes of half extents (0.22, 0.22, 0.20) m over a plane with small initial gaps. All ten dynamic pairs enabled. |
| `walker` | 3.2 kg free torso and eight 0.42 kg capsules on y hinges. Eight small, time-varying torques. Parts collide only with the ground. A short contact sensitivity test. |
| `stabilize` | The cart with 10 N peak force, per-world nonzero position and velocity, state feedback and reward. |
| `gait` | The same nine-body quadruped. Eight 60 Hz torque servos, ±8 N·m each, a ramp and diagonal targets over four 32-tick cycles. |

The open-loop cases last 32 intervals (0.533 s). The feedback cases last 128 intervals (2.133 s). Index `w` has phase `((37*w+11) % 101) / 101`. Floating scenes add `0.004 * phase` m to every dynamic body. The first 101 worlds cover every distinct combination, repeated across the wider batch. There is no data sharing between simulated worlds. Repetition controls for changes in workload as batch size grows. These tests measure copies of one topology per batch.

### Feedback equations

Cart state is displacement x, angle θ, speed v and angular speed ω. Start coordinates are four different modular sequences on [−0.05, 0.05]. At every tick the normalized action is `tanh(0.35 x + 4.6 θ + 1.25 v + 2 ω)`. The force is `10u` N. After integration, reward is `1 − x² − θ² − 0.01(v²+ω²) − 0.001 u²`. Failure is |x| > 2.4 m or |θ| > π/15.

For the gait, `gait_targets` defines the diagonal triangles using exact binary fractions. Each hip uses gains (24, 0.5625) and each knee uses (14, 0.15625). The normalized action is `clip((kp*(target−angle)−kd*rate)/8, −1, 1)`. The GPU environment derives relative hinge angles and projected speeds from body orientations and spins. The other engines use their joint coordinates directly. Reward is `1 − vx − (z−0.56)² − y² − 0.001 sum(u²)` after integration, with forward defined as negative x. Failure is torso height below 0.28 m. All engines must complete every step without failure for the feedback timing to qualify.

## Timing and accuracy

Each sample starts from the same state. Creation, compilation, three warmups, input generation, uploading prerecorded sequences, downloading results and separate trajectory replay are outside the timed region. Native worker-local state initialization remains inside its batch loop. Nine timed wall durations are saved for every group. Throughput is `worlds × intervals / median(seconds)`. The CSV includes the 10th and 90th percentiles of the nine rates for each group, descriptive spread within this run. A world-step includes all four substeps. A fused batch's amortized time per interval does not describe a synchronous call's latency.

- **anySim** uses the general 3D kernel with full persistent outputs, including on the cart and arm. It records and submits a sequence, then waits for GPU completion. The `anysim-step` control uploads actions and waits every interval, without downloading observations. The [scheduling table](results/tables.md#parallel-work-in-anysim) reconstructs dispatch counts from the [Blood scheduler](../src/batch.blood). Vulkan timestamps span all pieces of a rollout. Buffer sizes cover the simulation arena, excluding driver, compiler and staging memory. `anysim-f1` uses one dispatch per interval with a final fence. `anysim-compact` omits persistent observation and wrench buffers.
- **Native MuJoCo** uses [the compiled rollout loop](https://mujoco.readthedocs.io/en/latest/python.html#rollout) with one worker per available world up to six. Timed open-loop trials omit optional trajectory output. Feedback uses one private `mjData` per worker in a native OpenMP loop. The separately labeled NumPy control experiment synchronizes each interval.
- **MJX** uses `impl="jax"` with JIT, a vectorized batch, a four-substep loop and a scan across control intervals. The timer includes waiting on final device arrays. Sampling is disabled during timing. The two quadruped workloads use the ordered reduction described above.
- **Genesis** uses explicit `gs.amdgpu` with GPU-resident commands, `scene.step(update_visualizer=False)` and synchronization at the timing boundaries. The feedback case uses Torch tensors for state, action, score and failure flags. This measures the supported end-to-end control API, including dispatch overhead.

An untimed replay samples positions and orientations after every complete interval for every dynamic body of the first min(101, N) worlds. The verifier checks endpoint replay against the timed path. Native open-loop workers retain the last world assigned to each thread, so their final poses are checked against the distinct replay population. Initial poses are excluded from the error means. Position RMS is the square root of the mean squared 3D Euclidean distance. Orientation uses the shortest rotation angle between normalized quaternions, treating q and −q as identical.

[Quality checks](adapters/quality.py) also measure hinge anchor separation, transverse slider separation, overlap with the plane at sampled instants and exact free-fall error at 250 ms. Short impact peaks between samples can be missed. [Refinement](adapters/refine.py) repeats native MuJoCo at 16 and 64 substeps with up to 32 Newton iterations and tolerance 1e−11, preserving controls at 60 Hz. This measures timestep sensitivity within one contact model. No engine is treated as physical ground truth.
