# anySim

[**Watch the tour**](https://lhemerly.github.io/anySim/#film) · [**Jump to speedups**](https://lhemerly.github.io/anySim/#speedups) · [Benchmarks and 3D replays](https://lhemerly.github.io/anySim/) · [Linux build and raw evidence](https://github.com/lhemerly/anySim/releases/tag/v0.1.0) · [Physics](docs/physics.md) · [RL API](docs/rl.md)

A headless simulator for running many independent physics worlds on one Vulkan device. The host, scene compiler, RL API, driver bindings, tests and CLI are written in [Blood](https://github.com/anomalyco/blood). The physics solver, policies, rewards, planning, training and cameras run as Vulkan compute shaders. GLSL is compiled to SPIR-V at build time. The runtime uses the system Vulkan loader directly.

[![Watch anySim in motion. An orange quadruped walks across a grid.](site/media/poster.jpg)](https://lhemerly.github.io/anySim/#film)

[**Play the 1:42 video**](https://lhemerly.github.io/anySim/#film) · [MP4](https://lhemerly.github.io/anySim/media/anysim.mp4) · [Bloodshot source and transcript](film/)

### GPU throughput

On a [Tesla T4 on Colab](benchmarks/colab/REPORT.md), each rollout advanced 4,096 worlds for 128 steps. The video compares median world-steps per second over nine runs with the fastest other primary configuration for each task.

| Task | anySim | Baseline | Baseline rate | Throughput ratio |
| --- | ---: | --- | ---: | ---: |
| Cart balance | 27,382,173 | MuJoCo Warp | 4,239,751 | **6.46×** |
| Quadruped gait | 4,980,756 | Genesis performance mode | 327,000 | **15.23×** |

On a Radeon RX 6600 XT, [1,048,576 articulated walkers](results/scale/pace.json) completed 594 steps each in 79.4 seconds of timed wall time. This separate scale run used a hand-designed feedback gait, with no falls, resets or reported numerical faults.

Throughput depends on batch size and solver. In the [Radeon comparison](benchmarks/REPORT.md), native MuJoCo led at one world and anySim reached 7.84 million world-steps/s on the 4,096-world gait. See [measurement conditions](docs/benchmarks.md) and the [full results](https://lhemerly.github.io/anySim/#results) for solver settings, physics checks and all seven environments. The [benchmarks](benchmarks/README.md) keep external engine adapters separate from the native simulator.

## Run it

Use a little-endian x86-64 Linux system with a Vulkan 1.1 or newer compute driver. Run commands from the project root. The release bundle includes `build/anysim` and the compiled kernels. The prebuilt executables require glibc 2.42 or newer. On older distributions build from source.

```sh
build/anysim device
build/anysim run drop --worlds 256 --steps 120
build/anysim run walker --worlds 4096 --steps 599 --controller build/feedback.spv
build/anysim render walker --controller build/feedback.spv --steps 180 --save build/walk.png
```

A source build needs [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25), GNU Make, a development link for `libvulkan.so`, `glslc` and `spirv-val`. The workspace pins the Blood version. After installing the official toolchain, these commands compile the release and run a second Blood package against the public API.

```sh
blood toolchain use 0.0.25
make -j4
make example
```

The default selects a hardware compute device, favoring discrete GPUs and dedicated compute queues. Use `--device TEXT` to select a case-sensitive part of a device name, or `--device cpu` to request a software Vulkan driver explicitly. Set `ANYSIM_DEVICE` and `ANYSIM_KERNELS` to change the CLI defaults. The kernel directory defaults to `build`. The library uses `Config.device` and `Config.kernel_dir`.

## Simulate, train and plan

Each batch replicates one scene across its worlds. Worlds have independent state, episode counters and random streams. Different scene topologies can run in separate batches. The CLI writes JSON to stdout and diagnostics to stderr.

```sh
# Inspect or edit a scene and run a high-speed collision.
build/anysim scene walker > build/walker.json
build/anysim run build/walker.json --worlds 512 --control hold
build/anysim run examples/ricochet.json --worlds 1 --steps 1

# Learn an affine tanh policy. Evaluate against zero on paired, fresh starts.
build/anysim train cartpole --seed 42 --save build/cart.json
build/anysim eval cartpole --policy build/cart.json --worlds 65536 --seed 89173

# Train with clipped PPO, using trajectories and gradients in device memory.
build/anysim ppo balance --worlds 512 --updates 128 --seed 42 --save build/hinge.json
build/anysim eval balance --policy build/hinge.json --steps 400 --worlds 4096 --seed 89173

# Run a trained articulated policy or train a small neural policy.
build/anysim run swingup --worlds 1024 --policy results/swingup-policy.json --steps 360
build/anysim train cartpole --hidden 8 --generations 64 --save build/mlp.json

# Plan online with 128 parent worlds and 64 futures per parent.
build/anysim plan push --worlds 128 --candidates 64 --lookahead 32 --steps 240

# Fused custom observations, speed reward, termination and gait controller.
build/anysim run walker --env examples/pace/env.json --control inline --worlds 4096 --steps 599

# Record inputs and both sides of every transition, then verify every float.
build/anysim run walker --controller build/feedback.spv --worlds 32 --steps 96 \
  --mode record --save build/walk.bin --seed 77
build/anysim replay walker --trace build/walk.bin --seed 77
```

Use `build/anysim --help` for all flags. Built-in scenes include `cartpole`, `pendulum`, `reacher`, `drop`, `tower`, `push`, `hover`, `balance`, `swingup`, `walker` and `rack`. [A custom lift](examples/lift.json) shows a motorized slider, domain randomization and a reach goal.

## Choose an integration path

- [Physics and scenes](docs/physics.md) explains the JSON and Blood model, units, numerical methods, collision filtering, continuous contact and solver settings.
- [RL with Blood](docs/rl.md) covers batch ownership, async submissions, tensor layouts, resets, device checkpoints, PPO, policy search, model predictive control and sensor access. [The native example](examples/native/main.blood) is a working consumer with its own package manifest.
- [Custom Vulkan tasks](docs/extensions.md) shows how to add user-defined observations, rewards, termination rules and policies. All run in device memory.
- [Measurements](docs/benchmarks.md) links the test evidence, timing distributions, policy files and evaluation runs. Reproduce them with `make evidence` and `make previews`.

## Performance and scope

```sh
build/anysim bench cartpole --worlds 1048576 --steps 256 --samples 15 --replays 1 --seed 618
build/anysim bench walker --worlds 32768 --steps 32 --samples 9 --replays 1 --seed 618
build/anysim bench walker --compact --worlds 65536 --steps 4 --samples 9 --work-limit 16777216
build/anysim tune walker --worlds 2048 --steps 32 --samples 7 --replays 2
```

World-steps count complete control intervals. The three reduced-coordinate tasks use dedicated RK4 dynamics. The general 3D solver supports up to 64 bodies and 512 joint and collision edges per scene, subject to device capacity. It handles spheres, capsules, oriented boxes and static planes. It uses FP32 and finite solver and sweep budgets. Mesh collision, deformable bodies and fluid dynamics are outside this implementation.

For maximum throughput, keep the policy on the GPU, run multiple control steps per request and request only the outputs you need. Use [compact mode](docs/rl.md#large-batches) for a fused controller or feedback-free simulation. The standard layout supports persistent observations, host frames, separate controllers, external forces and contact sensors. See the [matched comparisons](docs/benchmarks.md) before selecting a batch size.

Start small on a GPU shared with a desktop. `--work-limit` controls the scheduler's estimated work per queue submission. Lower the value to split the work more finely. `make evidence`, `make crosscheck` and `make previews` reproduce the main results. The separate `make scale` stress suite needs additional free memory and runs a sustained load. Read the [stress test notes](docs/benchmarks.md#million-world-tests) first.

## Verify a build

```sh
make check
make test
make validate
make sanitize
```

`make test` needs a Vulkan GPU. `make validate` additionally needs the Khronos validation layer and requests synchronization checks. `make sanitize` runs native address and undefined-behavior sanitizers on the host. `make shaders` compiles and validates all shader modules before direct `blood test` runs. `make dist` packages the source, executables, kernels, examples and reference results into `build/anysim-linux-x86_64.tar.gz`.
