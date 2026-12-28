# Run notes and exclusions

All results were measured locally on the [recorded Radeon and six-core CPU](platform.json). The comparisons cover MuJoCo 4.2.0, its MJX/JAX backend, Genesis 1.7.0 and this build of anySim. Isaac Gym was omitted by request. No results were extrapolated to other hardware, a different solver or a training loop.

## How to interpret the figures

- All timed processes run separately. Automatic GPU clocks and ordinary desktop activity can change rates. The main table always uses the first accepted measurement set. [Repeat measurements](tables.md#repeatability-at-4096-worlds) are independent processes. Each reuses the same inputs, while clocks, thermal conditions, cache state and desktop load can differ.
- Throughput counts complete **world-steps**, including all four physics substeps in the matched cases. A closed-loop step computes the action and reward as well. Each device runs its own state feedback, so once states differ, torques also differ. The open-loop runs hold the command sequence fixed across engines.
- The scenes have at most nine moving bodies. They omit vision, policy-network training, domain randomization, resets and rendering. The controllers are deterministic mathematical functions. Faster rollouts of these fixtures cannot establish a universal ranking, convergence to the same policy or transfer to real robots.
- The comparison uses one native C++ rollout per batch for open-loop MuJoCo. The feedback comparator is a compiled C loop with one private MuJoCo state per worker. An earlier NumPy cart controller had a lower and more variable rate. The [timing CSV](throughput.csv) keeps the additional `mujoco-numpy` measurements separate. Neither controller is part of anySim.
- Both Genesis modes use `gs.amdgpu`. In the optimized runs `performance_mode=True` selects a different storage path. Quadrants warned that a tuple was unsuitable as a weak cache key on some calls. This did not stop the runs. The verifier checks backend identity, pose replay and the consistency of the final link transforms. The default mode was faster for the five-box stack at 4,096 worlds.

## Shared desktop load

The second native feedback run was slower. Cart balance fell from 992,310 to 586,454 world-steps/s and gait from 185,867 to 120,197. During the gait repeat at 23:23:42 UTC, the one-minute Linux load average was 9.72 on six logical CPUs. The six-thread process averaged 358% CPU at that check. The nominal clock readings were near 4.3 GHz. This is consistent with contention. These spot readings do not quantify its effect on every sample. Background applications continued running.

Rates in the report use the first qualified set throughout. The repeatability table includes the slower measurements. The additional conservative ratio takes the lower of the two anySim medians divided by the highest other measured median from either set. This avoids rewarding anySim for a slower second CPU run. The repeated rate differences should not be interpreted as an effect of a changed solver.

## MJX compatibility and excluded runs

All JAX jobs on this host used the same process-local gfx1030 compatibility override for the physical gfx1032 card and the GEMM options in the [run script](../run.sh). The JAX plugin otherwise failed to compile several fixtures. Missing optional Warp imports do not affect the explicit `impl="jax"` path. No CPU fallback is included.

The [OpenXLA documentation](https://openxla.org/xla/determinism) describes how floating-point order in parallel operations can affect repeatability. This benchmark checks maximum absolute endpoint differences below `1e-4` between a timed run and an independent replay. The quadruped runs also check repeat calls. A replay discrepancy is distinct from the physical position differences between engines.

### Standard JAX indexed additions

The following diagnostics kept the full population vectorized, with three warmups and nine synchronized timed calls. They used default indexed additions and no custom compiler rule. Each timed run completed with finite state. The diagnostic records the range of each final coordinate over the nine calls. The last column counts worlds where any component reached or exceeded 0.0001. In addition to positions and joint angles, the check includes quaternion components.

| Stock MJX task | Worlds | World-steps/s | Peak change in one base coordinate (mm) | Peak joint angle range (rad) | Worlds over limit |
|---|---:|---:|---:|---:|---:|
| [Quadruped](mjx-stock/walker-1024.json) | 1,024 | 23,024 | 1.6474 | 0.008120 | 40 |
| [Quadruped](mjx-stock/walker-4096.json) | 4,096 | 29,374 | 1.6475 | 0.008120 | 165 |
| [Feedback gait](mjx-stock/gait-4096.json) | 4,096 | 25,973 | 17.1117 | 0.056085 | 2,203 |

The independent replay failed the repeatability criterion. These observations are excluded from the verified timing groups and all ratios. They are provided to show how much the additional compiler rule changes throughput on this system. To collect new records under a separate output directory, run this from the project root.

```sh
ANYSIM_BENCH_OUT=build/stock-rerun benchmarks/run.sh diagnostics
```

### Other attempts

- Compiling a separate replay and then switching to a single JIT function with a device-side recording flag both showed variation on the ordinary quadruped. At 128 worlds a repeated call to the identical function could differ by about 0.0063 in a generalized coordinate.
- Enabling `--xla_gpu_deterministic_ops=true` gave reproducible small pilots at one and 128 worlds. A 1,024-world run produced nonfinite values during the first control interval, before ground contact. The scatter expander and exclusion flags also produced nonfinite values on this stack. Dividing the population into 512-world groups still gave nonfinite output. Group sizes 256 and 128 exceeded the repeatability tolerance. None of these attempts supplies a primary result.
- Float64 MJX failed compilation in the GPU matrix multiplication path, including with the alternative GEMM options tested. All accepted MJX rows use FP32. Native MuJoCo uses FP64.

### Ordered JAX indexed additions

The ranked `walker` and `gait` MJX runs use the [documented compiler change](../README.md#mjx-on-the-quadruped). Each submits one JIT program at the full batch width. The adapters do not change installed packages. The `mjx-ordered` process registers an additional JAX compiler rule. The [eight compiled tests](../adapters/check_ordered.py) check ordinary and repeated indices, invalid indices, actual legged-scene array dimensions, and two cases that must use the unmodified fallback.

The largest component range across all eight ordered runs was 0. The largest discrepancy between timed endpoints and replay was 0. The two 4,096-world rates were 31,381 for the quadruped and 26,490 for the feedback gait. Both use the same settings and inputs as the stock diagnostics.

These are empirical results on a specific ROCm stack. They do not establish a general failure of MuJoCo or JAX elsewhere. [Individual ranked records](samples.json) retain the compiler flags, version, batch width, device, precision, endpoint counts and maximum errors for the ordered runs.
