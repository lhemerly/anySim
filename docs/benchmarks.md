# Measurements and validation

## What was measured

For the matched cross-engine benchmarks, see [Tesla T4 with MuJoCo Warp and Genesis](../benchmarks/colab/REPORT.md) or [Radeon RX 6600 XT with MJX and Genesis](../benchmarks/REPORT.md). Both include native MuJoCo and use their own paired fixtures and timing protocol.

Measurements are local to one [AMD Radeon RX 6600 XT](../results/device.json) on Linux, RADV Mesa 26.3.2, Vulkan loader 1.4.363, Intel i7-8700K, Blood 0.0.25 release, glslc 2026.4 with `-O` targeting Vulkan 1.1. The device selected compute family 1 with 64-bit timestamps at 10 ns per tick. GPU power management was automatic. Other desktop activity could affect timings.

**One world-step is one complete control interval in one world.** Each step includes action selection, the specified physics substeps, reward, termination and automatic episode handling. The three reduced-coordinate models have dedicated equations. Their rates are a separate category from contact-rich rigid-body simulation.

The [measurement code](../src/report.blood) warms each configuration for about 125 ms, with a minimum of two and maximum of 4,096 rollouts. It then resets to the requested seed, advances continuously through fixed replay counts, and records raw wall and Vulkan timestamp intervals. The wall clock includes queue submission, fences and timestamp retrieval. Device times bracket the compute commands, with host-visible copies outside those timestamps in host modes. Creation, compilation, initial model upload, diagnostics and file output are excluded.

Each trial rate is `worlds × steps × replays / median(sample wall time)`. Each primary run used 15 samples, except for 32,768 walkers which used 9. Six additional complete rounds reversed case order on alternating rounds. Tables in the next two sections use the median of the seven trial rates and include the slowest and fastest of the seven. The links point to the primary runs. All six [repeat runs](../results/rounds) are retained per configuration. Every repeated case had one distinct final state checksum and zero worlds with sticky fault flags. A checksum is only a quick consistency check. The separate tests compare full arrays.

## Repeated throughput

| Workload | Worlds | Median world-steps/s | Trial range | GPU arena |
|---|---:|---:|---:|---:|
| [CartPole, 256 steps](../results/million.json) | 1,048,576 | **17.76 billion** | 17.60–18.16 billion | 156.0 MiB |
| [CartPole, 256 steps](../results/cartpole.json) | 65,536 | 15.87 billion | 14.55–16.93 billion | 9.75 MiB |
| [CartPole, one step per dispatch](../results/cartpole-single.json) | 65,536 | 2.509 billion | 2.463–2.518 billion | 9.75 MiB |
| [Walker, 32 random-action steps](../results/walker-large.json) | 32,768 | **6.910 million** | 6.906–6.923 million | 72.51 MiB |
| [Walker, 32 random-action steps](../results/walker.json) | 4,096 | 6.612 million | 6.566–6.635 million | 9.07 MiB |
| [Walker, one step per dispatch](../results/walker-single.json) | 4,096 | 6.135 million | 6.128–6.166 million | 9.07 MiB |
| [Speed tracking, inline gait](../results/pace.json) | 4,096 | **8.071 million** | 8.035–8.110 million | 5.72 MiB |
| [Speed tracking, inline, one step per dispatch](../results/pace-single.json) | 4,096 | 7.208 million | 7.188–7.228 million | 5.72 MiB |
| [Speed tracking, separate compute controller](../results/pace-external.json) | 4,096 | 7.109 million | 7.103–7.123 million | 5.72 MiB |

The arena is the explicit device buffer. Driver allocations, pipelines, command buffers and host staging consume additional memory. All large resident runs in this table used 4 KiB of host staging before the final diagnostic downloads.

CartPole uses one RK4 substep per 20 ms interval. The walker has nine moving bodies, a plane, eight powered hinges, nine ground pairs, five solver colors, four substeps per interval and eight constraint iterations per substep. Leg-to-leg collision is excluded by masks. The random walker workload includes falls and resets. The pace workload walks under a hand-designed feedback controller and exposes fewer observation channels. Compare variants within a workload.

Holding the physics and control inputs fixed, time fusion increased the ratio of median rates by 6.33× for the 65,536-cart case and 1.08× for the 4,096-walker case. The inline gait reached 1.14× the rate of the separate controller. Those ratios are specific to the test machine, driver and batch sizes. [All 16 walker tuning trials](../results/tuning.json) matched the baseline state, episode bits and totals exactly. Group size 128 and fusion 32 were the fastest settings in that tuning run, about 1% ahead of the default.

## Transfer and recording costs

The following runs use 4,096 CartPoles, 64 steps, eight replays per sample and zero input. All five modes ended with checksum `600.6936730803691`. The 4,096-world timings are sensitive to dispatch latency, queue scheduling and clocks. Resident and recording ranges overlap significantly.

| Mode | Median world-steps/s | Trial range | Host interaction |
|---|---:|---:|---|
| [Resident](../results/resident.json) | 2.533 billion | 0.990–2.906 billion | One fence per 64-step rollout |
| [Resident, fusion 1](../results/unfused.json) | 613.2 million | 564.1–791.9 million | 64 physics dispatches in one submission |
| [Record](../results/record.json) | 2.044 billion | 0.775–2.679 billion | Writes a dense GPU trace, no disk I/O in timing |
| [Upload](../results/upload.json) | 32.56 million | 20.82–33.74 million | Validate, upload and wait every step |
| [Host frame](../results/host.json) | **6.892 million** | 5.790–7.148 million | Upload and read observations, final observations, results and details every step |

The host benchmark includes no policy learning. It uses a reused Blood frame and a full synchronous control interface. In particular, the million-world throughput is only applicable when control can remain on the device.

## Million-world tests

These separate scale checks use one trial per layout. CartPole used 15 samples of 256 control steps. Each random-action walker run used nine samples of four steps, with the same four substeps and eight constraint iterations as the smaller walker trials. The walker runs use compact storage with an estimated 16,777,216 work units per submission.

| Workload | Worlds | Median wall world-steps/s | Arena | Submissions per rollout |
|---|---:|---:|---:|---:|
| [CartPole](../results/scale/cartpole-max.json) | 4,194,304 | 17.73 billion | 624.00 MiB | 4 |
| [Walker](../results/scale/walker-65536.json) | 65,536 | 7.723 million | 48.51 MiB | 12 |
| [Walker](../results/scale/walker-262144.json) | 262,144 | 7.723 million | 194.01 MiB | 40 |
| [Walker](../results/scale/walker-524288.json) | 524,288 | 7.741 million | 388.01 MiB | 76 |
| [Walker](../results/scale/walker-1048576.json) | 1,048,576 | 7.743 million | 776.01 MiB | 148 |
| [Feedback gait](../results/scale/pace.json) | 1,048,576 | 7.835 million | 776.00 MiB | 37 |

The [workgroup comparison](../results/scale/exact.json) used three samples of four steps each after warmup and reset. At 1,048,576 walkers, group sizes 32, 64, 128 and 256 agreed bit for bit on the full state, episode and totals arrays. The random controller can fall. The largest random batch restarted 60 episodes during its 36 steps.

The long gait run used 99 timed samples of six consecutive one-step requests with the hand-designed inline controller. Each of the 1,048,576 walkers remained in its first episode at step 594, or 9.90 simulated seconds. The mean and minimum forward distances were 8.063 and 7.721 m. There were zero sticky numerical failures. Dividing 622,854,144 transitions by the sum of timed wall intervals (79.403 s) gives **7.844 million world-steps/s sustained**. The table reports the median sampled rate. Reward and termination counts in `last_rollout` cover only the last request. The cumulative restart count and elapsed range cover the whole run.

**Stress test notes.** During development, two tuning runs at 1,048,576 walkers with a 2.43 GB full layout triggered AMD compute queue timeouts and automatic GPU resets. A separate slow trial showed substantial host-memory placement. The precise cause of the timeouts is unconfirmed. The release tuner reuses one device arena, splits long queue submissions and limits transfer sizes. The scale targets use compact walker storage. Those targets completed here without further resets. The original full-size tuning workload remains unverified after the changes. Driver settings were unchanged.

Use `make scale-check` for the batch sizes and workgroup comparison and `make scale-pace` for the sustained gait, or `make scale` for both. Allow ample free VRAM above the arena size for the desktop and driver. The diagnostics and exact comparisons also need host memory. Start with smaller batches if sharing the GPU.

## Additional workloads

Each entry below is the median of 15 samples from one benchmark run. These were outside the six extra comparison rounds.

| Scene | Worlds | Substeps × iterations | Wall world-steps/s |
|---|---:|---:|---:|
| [Two-link reacher](../results/reacher.json) | 65,536 | 2 × RK4 | 9.976 billion |
| [Hinge balance](../results/balance.json) | 16,384 | 4 × 8 | 316.37 million |
| [Push](../results/push.json) | 8,192 | 4 × 8 | 48.23 million |
| [Five-box tower](../results/tower.json) | 2,048 | 4 × 16 | 1.964 million |
| [Tower, warm start 1](../results/warm.json) | 2,048 | 2 × 3 | 7.118 million |
| [Rack, 21 bodies and 200 pairs](../results/rack.json) | 512 | 6 × 6 | 1.767 million |

The warm tower has a different solver budget and more cache storage. Treat it as a different quality setting. In the [30-second stability run](../results/stack-30s.json) the top center finished at 1.799218 m against a nominal 1.800000 m.

![Rigid rack after the break](../results/rack.png)

## Control results

### Learned policies

Training used seed 42 and matching starts for the positive and negative perturbations. The saved policies were then evaluated with seed 89173 against zero input, with the same initial conditions in both arms. This is a single training seed and evaluation seed per policy, so it measures these specific checkpoints. The saved training and evaluation reports contain the actual counts.

| Task | Paired starts | Zero input | Learned policy | Artifacts |
|---|---:|---:|---:|---|
| CartPole | 65,536 | 39.71 mean steps | 500.00 mean steps, all survived | [Train](../results/train-cartpole.json) · [Policy](../results/cartpole-policy.json) · [Eval](../results/eval-cartpole.json) |
| Hinge balance | 4,096 | 64.37 mean steps | 400.00 mean steps, all survived | [Train](../results/train-balance.json) · [Policy](../results/balance-policy.json) · [Eval](../results/eval-balance.json) |
| Underactuated swing-up | 4,096 | 0 successes | 2,885 successes, 70.43% | [Train](../results/train-swingup.json) · [Policy](../results/swingup-policy.json) · [Eval](../results/eval-swingup.json) |
| Swing-up, 8 hidden units | 4,096 | 0 successes | 2,826 successes, 68.99% | [Train](../results/train-swingup-neural.json) · [Policy](../results/swingup-neural-policy.json) · [Eval](../results/eval-swingup-neural.json) |

The affine swing-up policy reached the goal in [3,111 of 4,096 trials](../results/eval-swingup-fine.json) at 16 substeps and 16 iterations. Integration settings affect the trajectory and policy outcome. The changed budget is a sensitivity check. Success and timeout flags are independent and can coincide on the final step.

The training reports include actual active transition counts. For example, the CartPole run executed 89,444,863 transitions over 48 generations. The timed search portion excludes setup, holdout comparison and policy serialization. A [neural CartPole training run](../results/train-neural.json) and its [network](../results/neural-policy.json) are also included.

### PPO across five training seeds

The [PPO reports and exported actors](../results/ppo) cover training seeds 42, 188, 2112, 452819 and 971353. Each actor was evaluated deterministically on the same fresh starts at seed 89173. Each training run used 2,097,152 transitions, four full-batch epochs per update and 32 steps per rollout. These settings were developed on the supplied tasks.

- CartPole used 1,024 worlds and 64 updates. Across five policies the mean length ranged from [499.965](../results/ppo/eval-cartpole-188.json) to [500.000](../results/ppo/eval-cartpole-42.json) of 500 on 65,536 starts each. Three policies had no failures. Two recorded 308 and 49 terminations respectively, including those on the horizon.
- Hinge balance used 512 worlds and 128 updates. [Every actor](../results/ppo/eval-balance-42.json) survived all 400 steps on 4,096 starts each. Zero input averaged 64.37.
- The same simple actor has limits. A 512-world, 128-update run on [reacher](../results/ppo/train-reacher-42.json) improved mean return from −208.75 to −194.58 and ended in range once in 512 starts. [Push](../results/ppo/train-push-42.json) had no goal successes. These two checks used the training command's built-in holdout at seed 2147483690. The planning results below use a separate algorithm.

### Feedback gait

The [hand-designed gait](../shaders/gait.glsl) was evaluated for 599 steps, about 9.98 seconds, on three sets of 4,096 randomized walkers with 5% dynamics variation. The mean forward distances were [8.141 m](../results/gait-3618.json), [8.145 m](../results/gait-766613.json) and [8.142 m](../results/gait-23456789.json). There were no falls or reported numerical faults. Mean absolute lateral displacement was below 0.019 m in each set. These are flat-ground tests with no obstacles and no self-collision.

### Model predictive control

The planner evaluated 64 held-action candidates per real world on seed 46279. Lookahead was 12 steps for CartPole, reacher and lift, and 32 steps for pushing. It has access to the simulator, a known reward, a failure penalty, and a CartPole-specific tie-breaking cost. All figures count the committed trajectories.

| Task | Real worlds | Parallel candidate worlds | Outcome |
|---|---:|---:|---|
| [CartPole](../results/plan-cartpole.json) | 256 | 16,384 | All reached 500 steps, zero input averaged 40.71 |
| [Reacher](../results/plan-reacher.json) | 512 | 32,768 | All tips in range on the final step, zero input 0 |
| [Lift](../results/plan-lift.json) | 64 | 4,096 | All reached the goal, mean 41.94 steps, zero input 0 |
| [Push](../results/plan-push.json) | 128 | 8,192 | All reached the goal, mean 62.48 steps, zero input 0 |

## Numerical and implementation checks

- [All 67 native tests](../results/test.txt) passed. The [release run](../results/validate.txt) requested Khronos validation and synchronization checks. All 67 also passed with [ASan and UBSan](../results/sanitize.txt) separately and with [guarded memory](../results/guard.txt). [Static checks](../results/check.txt) reported zero lint findings. The [coloring property](../results/seeded.txt) also passed 31 generated cases.
- [PPO finite differences](../tests/ppo_tests.blood) compare the actor and critic after two Adam epochs against a separate double-precision calculation. The largest absolute parameter error was 0.00000269. [Queue and storage tests](../tests/submission_tests.blood) compare split and single submissions, both memory layouts, warm starts, checkpoint restores, traces and learned policies.
- [Independent FP64 reference equations](../tests/reference_tests.blood) check the three reduced models across 17 worlds and 12 changing actions each. With the finer reference, absolute final coordinate errors were below 0.000015 and rate errors below 0.00003. An independent 64-trajectory FP64 rollout also checks the learned CartPole policy.
- The 3D powered double pendulum was compared with a separate planar solution. Peak angular errors for split drift with 1, 2, 4 and 8 substeps were 0.009151, 0.002156, 0.000562 and 0.000148 rad. Symplectic drift at eight substeps gave 0.005688 rad on this test.
- [Geometry and friction](../tests/geometry_tests.blood) cover 1,021 differently oriented box pairs and 1,021 capsule-box pairs. An incline at 0.23 rad with friction 0.11 gave 2.371534 m/s after two seconds, compared with 2.371553 m/s analytically. The static support case remained at rest.
- [Swept contact tests](../tests/sweep_tests.blood) cover all nine primitive pair types under translation, near misses, multiple rebounds, spinning rods and an analytical rotating capsule impact. The [ricochet run](../results/ricochet.json) gave x = 0.200015 m and vx = −250 m/s after three impacts in 10 ms.
- [Planner checks](../tests/shooting_tests.blood) independently execute only the chosen actions and compare full state, episode bits, results, metrics, forces and cached impulses against committed planner states. [Task checks](../tests/environment_tests.blood) compare both gait implementations through resets. [Trace checks](../tests/output_tests.blood) cover truncated files, wrong seeds, mismatched scenes, corrupted samples and manual padding.

## Reproduce

```sh
make -j4
make check
make test
make validate
make sanitize
blood test --guard --engine native --timeout 120
blood test tests/model_tests.blood --seeds 31
make evidence
make crosscheck
make previews
```

The exact benchmark invocations are in [measurements.mk](../measurements.mk). Run the measurement targets in sequence on one idle GPU. They write under `build/evidence`. Set `OUT` to choose a separate destination. Each crosscheck trial file uses the same base name as its primary run and adds a round suffix from 1 to 6. Sort the seven `timing.median_wall_steps_per_s` values and take the fourth. Raw timings are nanoseconds.

Individual results can vary with graphics load, clocks, thermal behavior, command submission overhead, compiler, device and driver. Same-device replay uses bitwise comparisons. Cross-driver bit identity and physical agreement with hardware experiments have not been established.
