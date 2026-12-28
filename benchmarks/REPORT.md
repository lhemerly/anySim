# Parallel physics on a Radeon RX 6600 XT

The [separate Tesla T4 comparison](colab/REPORT.md) runs the same workloads on Colab with MuJoCo Warp, native MuJoCo and both Genesis modes. [Open the T4 dashboard](colab/dashboard.html).

**anySim led all seven workloads at 4,096 worlds on this machine. Native MuJoCo led at one world.** The lead at 4,096 worlds ranged from 12.3× to 58.4× over the fastest other measured backend. Cart balance agreed closely. After foot contact, the quadruped traveled about one fifth less far in anySim than in native MuJoCo.

[Explore the measurements](https://lhemerly.github.io/anySim/?gpu=radeon) · [Offline dashboard](dashboard.html) · [Full tables](results/tables.md) · [Reproduce](README.md) · [Timing CSV](results/throughput.csv) · [Error CSV](results/accuracy.csv)

## Throughput at 4,096 worlds

Each number is a median in **world-steps per second**. A step advances a world by 1/60 s using four physics substeps. The first five scenes replay recorded commands or passive dynamics for 32 steps. The last two compute actions from state, advance the physics and score the result on every one of 128 steps. All use anySim’s general 3D solver. The dedicated cart-pole equations and million-world demo have different workloads.

| Scene | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Cart-pole | 59,563,535 | 998,340 | 635,170 | 1,100,830 | 4,858,116 | 12.3× |
| Two-link arm | 63,767,411 | 968,038 | 2,617,035 | 1,120,850 | 4,685,602 | 13.6× |
| Sphere drop | 153,043,007 | 930,242 | 493,232 | 504,381 | 2,619,159 | 58.4× |
| Five-box stack | 3,328,282 | 126,305 | 6,463 | 52,875 | 25,677 | 26.4× |
| Quadruped | 7,799,220 | 243,895 | 31,381 | 157,813 | 262,727 | 29.7× |
| Cart balance | 67,410,345 | 992,310 | 652,984 | 1,075,026 | 4,291,337 | 15.7× |
| Feedback gait | 7,840,108 | 185,867 | 26,490 | 129,638 | 297,779 | 26.3× |

Both Genesis 1.7.0 modes are shown because their relative performance changes with the scene. The ratio uses the fastest other result in that row. The native MuJoCo 4.2.0 column uses six physical CPU cores. All GPU columns use the same Radeon in separate runs. The timing includes synchronization, with compilation, setup and output downloads excluded.

† The two MJX quadruped rows use a [fixed-order addition rule in the JAX compiler](README.md#mjx-on-the-quadruped). All worlds remain vectorized together. Standard JAX reached 29,374 world-steps/s on the quadruped and 25,973 on the feedback gait. Those runs exceeded the endpoint repeatability limit and appear only in the [diagnostics](results/run-notes.md). The other five MJX rows use standard JAX additions. All MJX runs use the recorded ROCm compatibility settings.

## How motion compared

The native FP64 MuJoCo run provides a common reference, with separate checks against analytic free fall and finer integration. Each trajectory comparison covers all moving bodies after every control interval, across the 101 distinct input patterns. Position RMS measures the size of 3D position differences, in millimeters.

| Scene | anySim RMS | anySim peak | MJX RMS† | Genesis RMS | Genesis perf. RMS | anySim rotation RMS |
|---|---:|---:|---:|---:|---:|---:|
| Cart-pole | <0.001 | 0.002 | <0.001 | <0.001 | <0.001 | <0.001° |
| Two-link arm | 0.415 | 1.486 | <0.001 | <0.001 | <0.001 | 0.142° |
| Sphere drop | 0.333 | 2.078 | <0.001 | <0.001 | <0.001 | <0.001° |
| Five-box stack | 0.210 | 3.596 | <0.001 | 0.128 | 0.125 | 0.005° |
| Quadruped | 9.044 | 119.443 | 0.037 | 1.606 | 1.604 | 3.460° |
| Cart balance | <0.001 | 0.002 | <0.001 | <0.001 | <0.001 | <0.001° |
| Feedback gait | 55.922 | 168.430 | 1.165 | <0.001 | 0.239 | 8.686° |

- **Cart balance** averaged 127.6902 of 128 for all backends, with no falls. The first anySim run took 7.78 ms for 524,288 world-steps. The native comparator computes the controller inside a compiled MuJoCo loop with one worker per core.
- **The feedback gait** ran 2.13 simulated seconds. The torso traveled 15.90 cm in anySim and 19.95 cm in native MuJoCo. Genesis traveled 19.95 cm. All completed every interval without falling. The anySim mean return was 137.49 versus 139.85 in native MuJoCo. Similar rewards conceal a difference in displacement.
- **In the shorter quadruped test** the anySim position gap was approximately 0.001 mm RMS during the first 50 ms of flight. Across the full trajectory it was 9.04 mm RMS with a 119.44 mm peak. The largest measured separation between joint anchors was 6.07 mm. These differences appear after foot contact.
- **All backends shared an integration error** on the falling sphere. At 250 ms their positions were about 5.11 mm below the continuous solution. The semi-implicit Euler offset at that time is ½ × 9.81 × 0.25 × (1/240) m. Near-perfect agreement across engines can coexist with a meaningful error against the analytic trajectory.

The [motion viewer](dashboard.html) overlays the measured body poses. In the feedback gait, **Jump to peak vs MuJoCo** selects world 81 at step 128. The center of the lower part of leg 3 was 168.43 mm away from its native MuJoCo position. Frame differences include out-of-plane motion.

## How accuracy changes with solver work

The following anySim replays use the same starting states, controller, geometry and 60 Hz interval for the feedback gait. Only the first row uses the primary solver budget. These trials measure how speed and motion change together. They are excluded from the matched speedups.

| Substeps × sweeps | World-steps/s | RMS vs 4¹ | RMS vs 64¹ | Peak joint gap¹ | Travel cm |
|---|---:|---:|---:|---:|---:|
| 4 × 8 | 7,840,108 | 55.922 | 47.716 | 4.961 | 15.90 |
| 4 × 16 | 4,473,207 | 26.809 | 12.051 | 2.575 | 13.15 |
| 8 × 8 | 4,050,301 | 19.021 | 18.164 | 1.716 | 14.69 |
| 8 × 16 | 2,294,646 | 10.530 | 26.349 | 0.757 | 18.54 |
| 8 × 32 | 1,221,300 | 7.626 | 25.096 | 0.363 | 19.19 |
| 16 × 8 | 2,075,017 | 8.314 | 20.766 | 0.489 | 18.14 |
| 16 × 32 | 605,317 | 52.817 | 52.263 | 0.117 | 18.18 |

¹ Millimeters. The RMS columns use native MuJoCo with 4 and 64 substeps respectively.

**For this gait, 16 substeps and 8 sweeps are a useful starting point for a more accurate run.** This reduced RMS separation from 55.92 to 8.31 mm and kept peak joint separation under 0.5 mm. At 8 substeps and 32 sweeps the position difference was the smallest of the tested settings at 7.63 mm, at 1.22 million world-steps/s. With 16 substeps and 32 sweeps the local constraints were tighter, yet the overall trajectory diverged again. Contact timing and friction can alter later foot placement.

Changing the reference also matters. Native MuJoCo traveled 19.95 cm at 4 substeps and 14.64 cm at 64 substeps. Its own 4-to-64-substep position difference was 25.91 mm RMS. At 16 versus 64 it was 5.59 mm. Using the 64-substep trajectory as a reference would favor a different anySim budget. For example, 4 × 16 gave 12.05 mm RMS against that finer trajectory and 26.81 mm against the four-substep run. The finer model still uses MuJoCo’s contact law. These comparisons cannot establish real-world accuracy or policy transfer.

## What changes with batch size

Native MuJoCo won every measured single-world scene. For preloaded action sequences, the first sampled lead for anySim occurred at 16 worlds on the sphere and quadruped, and 32 worlds on the cart, arm and stack. Uploading an action vector and waiting every interval moved the first win to between 32 and 256 worlds. The exact crossover can lie between samples.

The [Vulkan scheduling table](results/tables.md#parallel-work-in-anysim) shows how much work each dispatch performs. At 4,096 worlds the gait uses seven worlds per 128-thread workgroup and eight dispatches per 128-step rollout. The simulation arena used 5.41 MiB. Median Vulkan time was 66.76 ms versus 66.87 ms wall time. The timestamps measure elapsed time. They do not measure occupancy.

A second configuration issued one physics dispatch per control interval, with the controller still on the GPU and one final wait. At 4,096 worlds it gave 7.44 million world-steps/s on the gait instead of 7.84 million and 57.78 million on balance instead of 67.41 million. The sampled poses and mean rewards were identical. The timing advantage on this machine therefore extends to the one-dispatch-per-step configuration. Different equations, data layouts and API overhead still prevent isolating a single cause.

At 4,096 worlds a host call each step reduced cart throughput from 59.56 to 11.29 million world-steps/s, and the quadruped from 7.80 to 5.12 million. Those calls did not download observations. A learner that reads back and transfers a full training batch should budget for that separately.

### Closed-loop quadruped

At one world native MuJoCo completed 33,804 steps/s and anySim 22,256. The first sampled anySim lead was at 8 worlds on the gait and 32 on cart balance. The [full table](results/tables.md#small-batches) lists all seven crossover points.

| Worlds | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 22,256 | 33,804 | 32 | 176 | 256 | 0.7× |
| 128 | 2,723,170 | 182,950 | 3,356 | 18,462 | 18,654 | 14.9× |
| 1,024 | 6,908,578 | 178,798 | 22,415 | 86,779 | 122,861 | 38.6× |
| 4,096 | 7,840,108 | 185,867 | 26,490 | 129,638 | 297,779 | 26.3× |

### Closed-loop cart balance

| Worlds | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 44,529 | 155,041 | 296 | 367 | 1,143 | 0.3× |
| 128 | 4,690,317 | 481,172 | 24,491 | 46,962 | 126,788 | 9.7× |
| 1,024 | 39,895,574 | 868,456 | 173,822 | 353,384 | 1,151,137 | 34.7× |
| 4,096 | 67,410,345 | 992,310 | 652,984 | 1,075,026 | 4,291,337 | 15.7× |
| 16,384 | 101,135,998 | 1,010,823 | 1,172,452 | 1,928,492 | 13,724,840 | 7.4× |
| 65,536 | 103,533,114 | 1,001,703 | 1,442,265 | 2,395,327 | 14,771,854 | 7.0× |

anySim reached 97.7% of its highest measured throughput with 16,384 worlds. Increasing the batch fourfold to 65,536 increased throughput by only 2.4%. At 16,384 worlds the 128-step rollout took 20.74 ms, compared with 81.02 ms at 65,536 worlds. At 65,536 all five backends averaged 127.69056 reward, with zero terminations. For an on-device controller on this GPU, that is a useful tradeoff between throughput and waiting for a new batch.

## Scope and evidence

The [paired fixtures and methods](README.md#shared-physics) match dimensions, mass, inertia, inputs, gravity, friction, collision pairs, nominal integrator, substeps and solver iteration limits. anySim uses maximal coordinates and projected impulses. The other engines use joint coordinates and Newton solves, which can stop early. Contact compliance, manifold construction, arithmetic and solver convergence differ. This is a test of specific physics workloads and control paths on [one machine](results/platform.json), with no rendering, observation history, learning update or policy-training comparison. It does not establish a general state-of-the-art ranking.

The verifier accepted 464 timing groups with 4,176 measured wall durations after three warmups per group. A fresh build reproduced the three executables and every SPIR-V module byte-for-byte. All 67 simulator tests passed normally and with Vulkan synchronization validation. All 16 benchmark tests and eight JAX compiler checks passed, including independent reproductions of the two native feedback loops.

A separate anySim run at 4,096 worlds reproduced all sampled body poses exactly. Gait throughput changed by less than 0.1%. The shortest workload, the sphere drop, varied by 23.9%. The first run remains in the comparison.

At 4,096 worlds a second set of nine trials repeated each anySim, native MuJoCo and Genesis configuration. In 28 of 28 repeats the entire recorded pose array was identical to the first run. All seven anySim replays were identical. As a sensitivity check, using the slower anySim median and the fastest other median from either run gave a minimum ratio of 12.26× across scenes, and 26.33× on the gait. MJX contributes its single qualified set. These ratios describe the measured runs on a shared desktop with automatic clocks.

Run [`benchmarks/verify.sh`](verify.sh) from the project or comparison archive root to regenerate and compare the results locally. The [archive manifest](results/SHA256SUMS) covers the individual JSON timing records and compressed pose arrays distributed in the comparison bundle. The [sample data](results/samples.json) retain all measured wall durations. The [full tables](results/tables.md) include scheduling variants, solver budgets and both native reference resolutions. See [run notes](results/run-notes.md) for excluded attempts and hardware-specific workarounds.
