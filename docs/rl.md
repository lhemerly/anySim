# Reinforcement learning with Blood

## Open a batch

See [the external consumer](../examples/native/main.blood) for a complete executable. Run it with `make example` from the workspace root. In a different package, set the dependency path relative to that package. This is the example's [manifest](../examples/native/package.blood).

```blood
Package {
    name: "controller"
    version: "0.1.0"
    entry: "controller.main"
    ffi: Ffi {}
    deps: [Dep { name: "anysim", source: .Path { path: "../.." }, allow_ffi: true }]
}
```

A `Batch` owns its Vulkan instance, logical device, compute queue, pipelines, reusable command buffers, device arena and staging buffer. It is a linear value. Close it once with `defer`. Provide `std.sys.Host`, `anysim.vk.Api` and `std.Unsafe` at the application boundary. For another working directory, set `Config.kernel_dir` to the directory containing all compiled modules.

```blood
namespace controller

pub fn evaluate() -> anysim.Diagnostics
    needs { std.sys.Fs, anysim.vk.Api, std.Unsafe } fails { anysim.vk.Error } {
    let cfg = anysim.Config { worlds: 4096, seed: 7 }
    let b = anysim.Batch.open(anysim.cartpole(), cfg)?
    defer b.close()
    let policy = anysim.load_policy("results/cartpole-policy.json")?
    b.install(policy)?
    b.rollout(anysim.Rollout { steps: 500, control: .Policy })?
    b.diagnostics()?
}
```

The previous code transfers the policy once and reads a final report. `b.rollout` itself submits and waits without downloading a trajectory. Use `b.start(request)?` and `b.wait()?` to overlap host work or enqueue another batch on its own queue. Finish the outstanding submission before calling operations on the same batch. Actual overlap between queues is driver-dependent.

`b.plan()` gives the compiled shape, including `worlds`, `observations`, `actions`, `group_size`, `worlds_per_group` and `fusion`. `anysim.compile(scene, cfg)?` can validate and inspect a model without opening a device. At open time the runtime checks the adapter's group and shared memory limits and can reduce an automatic group size.

## Step and reset

For a Blood policy running on the host, allocate the buffers once.

```blood
let p = b.plan()
let frame = anysim.Frame.new(p)
let actions = Vec.filled<f32>(p.worlds.to_u64()*p.actions.to_u64(),0.0)
b.read_into(.Observation,mut frame.observation)?
for _t in 0..100 {
    // For CartPole, channel 2 is the pole angle.
    for w in 0..p.worlds.to_u64() {
        let angle = frame.observation[2*p.worlds.to_u64()+w]
        actions[w] = std.f32.tanh(4.0*angle)
    }
    b.step_into(actions,mut frame)?
}
```

`step_into` checks the inputs, uploads actions, advances physics, and downloads the two observation planes plus result and detail, with one completion fence. `step` uploads and advances without frame readback. `read` allocates a result, while `read_into` reuses the caller's buffer.

`Config.autoreset = true` is the default. After a terminal transition, `frame.observation` contains the reset state for the next decision. `frame.next_value(world, channel)` returns the actual successor of the action, including on the last step of an episode. Use `frame.reward`, `frame.terminated`, `frame.truncated` and `frame.done` for per-world status.

A true task termination ends the value target. For a pure time limit, a learner can bootstrap using the pre-reset successor. Stop an advantage recursion at either boundary to prevent leakage from the next episode. If both flags are true on a step, treat it as terminal.

With `autoreset = false`, finished worlds pause. Their last `Result` and `Detail` remain available. Count newly executed transitions with `Totals` or the trace validity rule below. The [native example](../examples/native/main.blood) immediately resets the selected worlds and refreshes its observation buffer.

| Method | Effect |
|---|---|
| `b.reset(seed)?` | Reinitialize every world and restart episode numbering |
| `b.reset_paired(seed)?` | Repeat the same initial conditions across each contiguous block of `worlds / policies` worlds |
| `b.reset_mask(mask, .Some(seed))?` | Reseed only worlds whose float mask equals 1 |
| `b.reset_mask(mask, .None)?` | Start the next draw in each selected world's existing stream |

External action, policy and controller-memory buffers remain allocated across resets. A recurrent controller should initialize its own memory when `episode.elapsed == 0`. External wrenches and contact caches clear for reset worlds. `write(.State, values)` normalizes rigid rotations, refreshes observations and clears contact caches and previous result fields. It leaves the episode stream, elapsed time and accumulated score intact. Use a checkpoint to restore those as well.

## Device rollouts

`Rollout.steps` ranges from 1 through 65,536. The default is one. For long requests `fusion` sets the maximum number of steps in one physics dispatch. Repeating the same request reuses the recorded command buffers until another operation needs them.

| `Control` | Device action source |
|---|---|
| `.Hold` | Hold the first `Action` slice. Fresh buffers start at zero |
| `.Sequence` | Read a different action slice for each step |
| `.Random` | Uniform control from the episode stream, request seed, tick and channel |
| `.Policy` | Fused affine or single-hidden-layer tanh network in `Weights` |
| `.Shader` | Pre-step Vulkan controller installed with `set_controller` |
| `.Inline` | Fused control supplied by a [custom rigid module](extensions.md) |

The environment seed and `Rollout.seed` are separate in Blood. The CLI assigns both from `--seed`. In the absence of a policy or explicit controller the CLI uses random control for device runs and zero for host-controlled benchmarks.

### Large batches

Set `Config.compact = true` or pass `--compact` when a rollout can compute observations on demand. The four fields `Observation`, `Final`, `Wrenches` and `Contacts` have zero elements in this layout. Physics, inline rewards, contact solving and warm starts are unchanged. A recorded `Trace` still contains both observations. Use `step`, `rollout` or `start` with this layout. `step_into`, host frame mode and separate `.Shader` controllers need the standard layout. A custom fused `.Inline` controller works in either layout.

`Config.work_limit` or `--work-limit` limits estimated work per physics submission. The default is 268,435,456 units. Large rigid batches above 512 MiB of dynamics and persistent observations cap it at 33,554,432. A unit is roughly a reduced-coordinate substep or a rigid solver iteration in one worker lane. The estimate includes padding, sweep budgets, policy and trace costs. It cannot predict the latency of a specific device, a custom shader or memory paging. At least one group must execute. Reduce this limit and the world count on a busy display GPU.

The scheduler can split a request along time and world boundaries. It submits the pieces in order on one queue and waits at the end. `timing.submissions_per_rollout` reports how many pieces were needed. A request exceeding 16,384 pieces fails before submission. Shorten it or use fewer worlds. Initialization, transfers and checkpoint gathers also use bounded ranges. General `read` and `write` operations stream through at most 16 MiB of staging per window. Host frame mode reserves enough space for the whole interaction.

## Tensor reference

Each field is a contiguous array of 32-bit words accessed as `f32`. The rightmost index changes fastest. Let `N` be worlds, `B` bodies, `O` observations, `A` actions, `T` trace capacity, `S` sequence capacity, `P` policies, `D` parameters per network and `C` controller channels. `p.elements(field)` returns the exact number of floats. `write` checks the full length and rejects non-finite inputs.

| Field | Shape | Contents |
|---|---|---|
| `State` | `[4B,N,4]` or `[1,N,4]` | Writable pose and motion. Rigid slots are position, quaternion xyzw, velocity and spin, with padding in vector slots |
| `Episode` | `[N,4]` | Stream, episode number and elapsed steps as raw unsigned bits, then float episode return. Use `.to_bits()` on the first three |
| `Goal` | `[N,4]` | Current target XYZ and padding |
| `Scales` | `[N,4]` | Gravity, mass, friction or damping, actuator |
| `Observation` | `[O,N]` | Inputs for the next decision |
| `Final` | `[O,N]` | Last pre-reset successor, meaningful when this transition ended |
| `Result` | `[N,4]` | Reward, terminated, truncated, cumulative episode return |
| `Detail` | `[N,4]` | Elapsed steps after action, success, contact points, numerical fault |
| `Totals` | `[N,4]` | Sum of reward, terminations, truncations and faults over the latest rollout |
| `Faults` | `[N]` | Sticky fault flag per world until explicit reset, including across automatic resets |
| `Action` | `[S,A,N]` | Writable normalized controls. The simulator clamps to [−1,1] |
| `Mask` | `[N]` | Scratch for selective resets and checkpoint parent selection |
| `Wrenches` | `[2B,N,4]` | Writable external force and torque, each XYZ plus padding |
| `Contacts` | `[B,N,4]` | Net contact impulse over the latest interval divided by dt, dynamic bodies only |
| `ContactCache` | `[pairs × cache_stride,N,4]` | Internal warm-start data, empty when disabled |
| `Weights` | `[P,D]` | Writable policy population used for inference |
| `Policy` | `[D]` | Writable center weights used for parameter search |
| `Scores` | `[4P+8]` | Training reductions and scratch |
| `ControllerMemory` | `[C,N]` | Writable recurrent controller state |
| `Trace` | `[T,2O+A+8,N]` | Recorded transition sequence |
| `RGB`, `Depth`, `Labels` | `[views,height,width]` each | Camera output planes |

A rigid state's X position for body `i` and world `w` is `state[4*(4*i*N+w)]`. Rigid default observations concatenate 13 values per body, in order position, quaternion, linear velocity and angular velocity, then the three goal components. Static bodies are included. A scalar observation is at `obs[channel*N+w]`.

| Reduced task | State | Observation |
|---|---|---|
| CartPole | `x, angle, vx, rate` | `x, vx, angle, rate` |
| Pendulum | `angle, 0, rate, 0` | `cos(angle), sin(angle), rate` |
| Reacher | `q1, q2, v1, v2` | `cos(q1), cos(q2), sin(q1), sin(q2), v1, v2, target_x, target_y, tip_x−target_x, tip_y−target_y` |

### Traces and replay

`trace_steps` reserves trajectory storage. `sequence_steps` reserves action history separately and defaults to `max(trace_steps, 1)`. Set `sequence_steps = 1` if all actions are computed on device. Set only `sequence_steps` to play back a long action sequence without allocating a trace.

`Rollout.record = true` writes the first `steps` time slices. Each contains the prior observation, clamped action, successor observation before any reset, four result components and four detail components. The successor is present even when the horizon falls inside a fused dispatch. In manual mode, slots after a world stops are all zeros. A valid row has elapsed time greater than zero at channel `2*O+A+4`. Index the trace with `p.trace_at(t, channel, w)`. Only the prefix written in the latest recorded rollout is current.

`b.save_trace(path)?` writes that prefix atomically in blocks of up to 4 MiB. The little-endian header is the 8-byte magic `ASIMTR01` followed by six unsigned 32-bit fields for steps, worlds, observations, actions, stride and system ID. The top bit of the system ID indicates manual reset. The remaining bytes are the float tensor in time, channel, world order.

`anysim.replay(path, scene, cfg)?` reads the recorded actions, runs from the same initial reset seed and checks every word. Supply the same scene, seed, environment and solver settings. Traces do not embed those inputs. Replay from disk assumes a fresh seeded start. It cannot restore an arbitrary mid-episode state or changes to external wrenches. Different drivers and floating-point optimizations may give different low bits.

### Checkpoints and branching

Configure `snapshots = true` to reserve one device checkpoint per batch. Its storage is `4 × p.snapshot_words()` bytes. The checkpoint contains the full dynamics buffer, including episode records, goals, scales, result, totals, contact cache and loads. It also saves the observation, final observation, sticky fault flags and controller memory. It leaves policy parameters, external actions, traces and camera images under caller control.

```blood
b.checkpoint()?
b.replicate(1,.None)?         // All worlds start from saved world zero
b.rollout(anysim.Rollout { steps: 30, control: .Sequence })?
let outcomes = b.read(.Totals)?
b.restore()?
```

`replicate(k, seed)` starts world `i` from saved world `i % k`. `branch(parents, seed)` accepts a `[u32]` mapping of length `N`. Only the parent indices are uploaded. Use `.None` to preserve streams for paired comparisons or `.Some(seed)` to give the copies independent future randomness. Restoring the checkpoint itself never requires a state readback. [Snapshot tests](../tests/snapshot_tests.blood) cover warm contacts, rekeying and arbitrary remaps.

### Diagnostics

A numerical failure ends the episode with reward −100. Check `Detail` and `Totals` for the current request and `Faults` for any earlier faults in a long loop. A manual reset clears a world's sticky flag. Contact counts describe the last integration substep, including samples over its time splits. They count manifold points, which can include nearby speculative contacts. Use the force tensor to measure load.

`b.diagnostics()?` downloads state and metrics for a report outside the benchmark timer. It includes a weighted checksum and the first world's packed state. Use a trace or a field-by-field check for exact verification. `restarts_since_seed` sums the current per-world episode numbers. `min_elapsed` and `max_elapsed` bound the number of steps into the current episodes. The benchmark resets just after warmup. Its `reward_sum`, terminations, time limits and `numerical_faults` refer only to `summary_steps` at the end. `faulted_worlds_since_reset` covers the full uninterrupted run.

## Learning

### Clipped PPO

`anysim.fit_ppo(scene, cfg, anysim.PPO {})?` collects rollouts with automatic reset and optimizes a continuous policy. [The Blood host](../src/ppo.blood) records one update and reuses the commands. [One compute module](../shaders/ppo.comp) samples actions, estimates advantages, computes the loss derivatives, reduces gradients and updates parameters. The host waits once per update. Observations, action draws, rewards, return targets, gradients, optimizer moments and weights stay on the GPU throughout the loop.

```sh
build/anysim ppo cartpole --worlds 1024 --steps 32 --updates 64 --epochs 4 --save build/actor.json
build/anysim ppo balance --worlds 512 --steps 32 --updates 128 --save build/hinge.json
build/anysim eval balance --worlds 4096 --steps 400 --policy build/hinge.json --seed 89173
```

Each update advances `worlds × steps` transitions, then performs several full-batch epochs of [clipped PPO](https://arxiv.org/abs/1707.06347). Actions are tanh of an affine mean plus Gaussian noise at fixed `--sigma`. The trainer saves each pre-tanh sample. The Jacobian cancels in the probability ratio at that sample. Evaluation uses the deterministic mean passed through tanh, compatible with `.Policy`. CartPole enforces an odd actor and an even value function to respect reflection symmetry.

The critic uses a bias, bounded features `x/(1+abs(x))` and their squares. [Generalized advantage estimation](https://arxiv.org/abs/1506.02438) bootstraps a pure timeout from the recorded pre-reset successor and assigns zero future value to a true termination. Both events stop recursion. The critic fits the unnormalized return target. The actor uses standardized advantages. Two-stage reductions and [Adam](https://arxiv.org/abs/1412.6980) implement the update. The default clip is 0.2, discount 0.99, lambda 0.95, sigma 0.5, actor rate 0.035 and critic rate 0.08. There is no learned variance or entropy bonus.

PPO uses the standard layout, one affine actor, 1–256 steps, 1–32 epochs and 1–4,096 updates. Its scratch storage uses the controller-memory field. Capacity is 2–1,048,576 transitions and at most 134,217,728 transition-parameter pairs per update, subject to memory limits. The trainer starts from zero and saves only the actor for inference. The timed loop excludes recording commands, loading modules and running the paired evaluation. [Numerical tests](../tests/ppo_tests.blood) compare both actor and critic updates against finite differences.

### Paired policy search

`anysim.learn(scene, cfg, search)` runs paired population search, extracts the learned center weights and evaluates them on new starts. Use `cfg.autoreset = false`, an even number of policies from 2 to 256 and a batch size divisible by the population size. The CLI sets these details for the default command.

```sh
build/anysim train balance --worlds 2048 --steps 400 --generations 64 --save build/balance.json
build/anysim eval balance --policy build/balance.json --worlds 4096 --steps 400 --seed 89173
build/anysim train swingup --worlds 1024 --steps 360 --generations 128 \
  --rate 0.22 --sigma 0.18 --hidden 8 --save build/swingup-mlp.json
```

[The implementation](../shaders/search.comp) uses a form of [Augmented Random Search](https://proceedings.neurips.cc/paper_files/paper/2018/file/7634ea65a4e6d9041cfd3f7de18e334a-Paper.pdf). Each generation perturbs the center policy along positive and negative Gaussian directions. Both signs and all directions see the same set of initial conditions. A fixed reduction tree scores the population. Directions are ranked by their better return and the best `top` pairs contribute to the update, normalized by the standard deviation of their scores. There is no observation whitening. A zero score variance produces a zero update. Symmetric CartPole policies keep biases at zero.

The default is 4,096 training worlds, 128 policies, 16 selected directions, 48 generations, exploration scale 0.25 and learning rate 0.18. A policy is affine followed by tanh. `--hidden H` adds one tanh hidden layer of width 1–128, initialized separately so its units can differentiate. The flat weight vector stores all hidden rows, then output rows, each row with its bias last. Set `Config.hidden` to the saved policy width before `Batch.open`. `b.install` checks task, environment module, shape and single-policy mode. The CLI infers the width. Two custom scenes with the same dimensions and module can still have different physical meanings.

The lower-level `b.train(search, kernel)?` mutates `Field.Policy` on device. To continue a search, supply new generation seeds and set `initialize_hidden = false`. `Weights` contains the candidate population. `Policy` contains the center. Only command recording and a small number of queue submissions involve the host during training. The report's `active_steps` counts transitions actually executed, excluding time spent paused after a terminal step.

`eval` compares zero input to the saved policy in one batch. `--worlds N` means N matched initial conditions per arm, or 2N simulated worlds. Each pauses at termination or truncation. `final_successes` counts the last transition's success flag. For balance and CartPole read `timed_out` and `terminated` to assess survival.

## Online planning

`anysim.predict(scene, cfg, shooting)` evaluates zero input and a receding-horizon planner on matched starting states. The CLI takes the number of real parents. The [lower-level API](../src/shooting.blood) `b.shoot(settings, kernel)?` takes a batch with `parents × candidates` worlds, snapshots enabled and autoreset disabled. Real inputs occupy the first `parents` columns. The call repurposes the resident checkpoint.

```sh
build/anysim plan reacher --worlds 512 --candidates 64 --lookahead 12 --steps 250 --seed 46279
build/anysim plan examples/lift.json --worlds 64 --steps 150 --seed 46279
```

For each decision, the GPU saves the state, [proposes actions](../shaders/shooting.comp), simulates all candidates in parallel, reduces their scores, restores the state and commits one step. Each candidate holds its action over the lookahead. Proposals include zero, the previous action, uniform samples and local perturbations. Limits are 3–128 candidates, 1–1,024 lookahead steps and 1–4,096 real decisions per request.

The planner ranks cumulative task reward, penalizing unsuccessful terminations by the lookahead length. CartPole's constant per-step reward leaves many ties. A bounded quadratic cost of predicted deflection and cart displacement resolves those ties. That cost is used only in planning. The planner uses the simulator's dynamics directly and produces no learned policy. Candidate transitions are excluded from the reported real return.

## Headless cameras

Set `Config.sensor` with `width`, `height` and `views`. Call `b.capture(Camera { ... })?` to trace rays over the selected worlds. `Camera.first` selects the first world. A nonnegative `follow` offsets the camera frame by a body's position. The vertical field of view is in degrees. `samples` is 1–64. Color is averaged over samples. Depth and labels use the center ray.

| Plane | Meaning |
|---|---|
| `RGB` | Exact integer `R + 256 × G + 65536 × B` encoded numerically in one float |
| `Depth` | Ray length in meters, zero for sky |
| `Labels` | Rigid body index plus one, zero for sky, 65535 for a target marker. Reduced models use procedural shape IDs |

The three planes consume `12 × width × height × views` bytes. Images stay on the device until read or exported. A capture is a snapshot of the current physical state, independent of trace recording. `save_png` maps depth and labels to visible colors. Use the raw tensors for learning.

```sh
build/anysim render examples/lift.json --worlds 1 --camera examples/lift-camera.json \
  --steps 20 --save build/lift.png
build/anysim render push --worlds 16 --views 4 --columns 2 --width 320 --height 200 \
  --channel labels --save build/labels.png
```

| Color | Depth preview | Body labels |
|---|---|---|
| ![Color](../results/color.png) | ![Depth](../results/depth.png) | ![Labels](../results/labels.png) |
