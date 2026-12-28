# Parallel physics on a Tesla T4

[Interactive comparison](https://lhemerly.github.io/anySim/) · [All measurements](results/tables.md) · [Reproduce](README.md) · [Timing CSV](results/throughput.csv) · [Error CSV](results/accuracy.csv) · [Radeon study](../REPORT.md)

At 4,096 worlds, anySim ran the feedback gait at **4.98 million world-steps/s**. Genesis in performance mode reached 327,000 on the same T4. That 15.23× throughput ratio comes with a visible difference in how the legs contact the floor. In 2.13 seconds of simulated time, the torso traveled 15.78 cm in anySim and 19.95 cm in native MuJoCo.

## Throughput at 4,096 worlds

Rates are median world-steps per second from nine synchronized rollouts after three warmups. The ratio uses the fastest other primary configuration in each row. The last column is the 3D position RMS in mm for anySim relative to native MuJoCo.

| Scene | anySim | MuJoCo CPU | MuJoCo Warp | Genesis | Genesis perf. | Ratio | RMS mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cart-pole | 26,924,496 | 121,418 | 3,942,137 | 1,077,062 | 3,816,001 | 6.83× | 0.0013 |
| Two-link arm | 38,496,071 | 117,852 | 4,700,525 | 1,152,145 | 3,936,823 | 8.19× | 0.415 |
| Sphere drop | 199,710,807 | 116,561 | 2,267,346 | 527,504 | 3,234,317 | 61.75× | 0.333 |
| Five-box stack | 2,657,177 | 13,664 | 109,058 | 63,129 | 68,671 | 24.36× | 0.209 |
| Quadruped | 5,060,301 | 31,128 | 181,510 | 199,401 | 317,075 | 15.96× | 9.049 |
| Cart balance | 27,382,173 | 128,686 | 4,239,751 | 1,016,892 | 1,986,035 | 6.46× | 0.021 |
| Feedback gait | 4,980,756 | 21,869 | 158,001 | 157,707 | 327,000 | 15.23× | 55.355 |

The Colab VM provided one 15 GiB Tesla T4 and two logical Xeon processors sharing one virtual core. Every backend ran separately on that VM. The CPU allocation limits native MuJoCo and can affect GPU dispatch. Only anySim has T4 results at 1, 128 and 1,024 worlds. See the [batch sizes](results/tables.md#anysim-batch-sizes) and [wall times](results/samples.json). The [desktop study](../REPORT.md) includes the full batch sweep and repeated processes.

## What changed in motion

The comparison measures all moving bodies after each control interval, across 101 distinct inputs. The reference is FP64 native MuJoCo 4.2.0 at the same four substeps. It is a common trajectory for comparison, with its own integration and contact errors. Displayed replays are sampled separately from the timed rollouts.

- **Gait** reached 170.09 mm peak body separation and 8.55° rotation RMS in anySim. MuJoCo Warp and both Genesis modes stayed below 0.001 mm position RMS in this scene. Average score was 137.417 in anySim and 139.846 in native MuJoCo. No rollout terminated early.
- **Cart balance** stayed within 0.063 mm peak position difference in anySim. All five configurations averaged 127.690 when rounded to three decimals.
- **Across machines**, the anySim gait trajectories differed by 7.09 mm RMS and up to 141.61 mm. The two native MuJoCo gait replays were byte-identical. See the [cross-device checks](results/cross-device.csv). All 28 shared inputs had identical scene and stimulus hashes.

## Interpreting the ratios

Each world-step advances 1/60 s with four substeps and a solver iteration cap of eight. The first five scenes use 32 steps. Cart balance and gait each run 128 steps, including feedback actions, rewards and termination checks. The clocks include dispatch and final synchronization. They exclude compilation, reset, rendering, instrumentation and policy training.

anySim uses a specialized, batched maximal-coordinate solver with projected impulses and can fuse multiple intervals per dispatch. The other engines use joint coordinates and Newton solvers. The same nominal budget produces different work and contact behavior. The numbers describe these seven workloads, with their recorded accuracy and dispatch patterns.

For the stack and both quadruped runs, the main Warp profile uses deterministic reductions. The [unordered control](results/diagnostics.md) reached 441,933 world-steps/s on the gait and 752,089 on the passive quadruped. In those two runs at least one timed endpoint differed from replay by 1e−4 or more in 3,675 and 561 worlds respectively. Relative to those unordered rates the anySim ratios are **11.27×** and **6.73×**. The [other controls](results/tables.md#mujoco-warp-import-settings) measure the importer’s tolerance change and the cost of one inactive cart constraint.

The primary report covers 56 groups, with nine additional solver controls and three separately documented ordering diagnostics. Each has nine timed samples and a pose file. The published T4 data contain one run per configuration. No missing sizes or independent repeats have been inferred.
