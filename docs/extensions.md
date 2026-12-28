# Extending the simulator

The built-in [scene schema](physics.md) is sufficient to change geometry, joints, motors, goals and noise without touching the shaders. For a different control law, add a pre-step controller. For custom rewards, observations and termination on rigid worlds, compile a variant of the simulation kernel.

Both paths execute trusted local SPIR-V. The driver checks for a SPIR-V header, and the build validates modules against Vulkan 1.1. A module can access all batch buffers. Keep indices in range and use modules built for the current layout. A JSON shape check alone cannot prove that code is safe.

## External controller

Each invocation of `control` owns one world. Use `observation(w,i)` for input and `action(w,i,value)` for each output. The helper clamps actions. This example stabilizes CartPole with a linear state-feedback law and tanh output.

```glsl
#version 450
#extension GL_GOOGLE_include_directive : require
#include "controller.glsl"

void control(uint w, Episode episode) {
    float x = observation(w,0u);
    float v = observation(w,1u);
    float angle = observation(w,2u);
    float rate = observation(w,3u);
    action(w,0u,tanh(0.35*x + 1.25*v + 4.6*angle + 2.0*rate));
}
```

Save the example as `build/cart.comp` and run from the project root.

```sh
glslc --target-env=vulkan1.1 -Ishaders -O build/cart.comp -o build/cart.spv
spirv-val --target-env vulkan1.1 build/cart.spv
build/anysim run cartpole --controller build/cart.spv --worlds 4096 --steps 500
```

The host records a controller dispatch, a compute memory dependency and one or more physics dispatches for every control step. A whole request can run without per-step fences. This path uses the standard layout. Use a fused controller for compact batches. The dependency pattern is described in the [Khronos synchronization examples](https://docs.vulkan.org/guide/latest/synchronization_examples.html).

Allocate private recurrent state with `--channels C` or `Config.controller_channels`. `channelCount()` returns C. Read and write with `recalled(w,c)` and `remember(w,c,value)`. Reinitialize on `episode.elapsed == 0u`. A masked reset can affect just one world. The [feedback example](../shaders/feedback.comp) includes a per-episode counter and the quadruped gait.

```blood
let code = anysim.vk.Kernel.load("build/feedback.spv")?
b.set_controller(code)?
b.rollout(anysim.Rollout { control: .Shader, steps: 256 })?
```

## Fused rigid environment

[The pace example](../examples/pace/task.glsl) changes the walker to a speed-tracking problem. It exposes 26 features. Three local up components, three local velocities and three angular velocities describe the chassis. Channel 9 is desired speed. Eight angle and rate pairs describe the hinges. The desired forward speed is `clamp(0.8 + goal.x, 0.3, 1.1)` in m/s. Set `noise.target` on a copy of the walker scene to vary commands across episodes.

The [descriptor](../examples/pace/env.json) binds a compiled module to expected task, body count, action count and observation width.

```json
{
  "module": "pace.spv",
  "task": "run",
  "bodies": 10,
  "actions": 8,
  "observations": 26
}
```

The module is loaded from `Config.kernel_dir`. Ensure the scene's body ordering, axes and joint conventions match the module. Custom rigid modules define the three functions below in a file named `task.glsl`. [The extension header](../shaders/environment.glsl) supplies accessors.

| Function | When it runs | Return value |
|---|---|---|
| `float feature(World w, uint channel)` | Reset, inference, recording, terminal and final observation writes | The requested observation channel |
| `float controller(World w, uint elapsed, uint channel)` | Before physics, once per action, for `.Inline` control | Normalized action |
| `Outcome objective(World w, uint elapsed, float effort)` | After the last substep, once per world | `Outcome(reward, terminal, success)` |

Each function can read `w.goal`, `positionOf`, `rotationOf`, `velocityOf` and `spinOf`. Each body accessor takes `(w, body_index)`. `stateFeature(w, channel)` exposes the default 13B+3 channels. Only the objective should read the completed step's `contactForce(w, body_index)` and `actionAt(w, index)`. Its effort argument is the sum of squared normalized actions. Apply the desired coefficient in the reward. Controller time is the number of completed steps before acting. Objective time includes the step just completed.

Keep these functions pure and free of barriers. Several lanes can compute features concurrently. Time limits, numerical failure handling, terminal observations, totals and reset behavior remain in the shared simulation loop. Normal `.Policy` inference and training still use the custom feature and objective functions.

```sh
glslc --target-env=vulkan1.1 -Ishaders -Iexamples/pace -DANYSIM_ENV -O \
  shaders/rigid.comp -o build/pace.spv
spirv-val --target-env vulkan1.1 build/pace.spv

build/anysim run walker --env examples/pace/env.json --control inline --steps 599
build/anysim bench walker --env examples/pace/env.json --control inline --worlds 4096
build/anysim bench walker --env examples/pace/env.json --controller build/feedback.spv --worlds 4096
```

The [test suite](../tests/environment_tests.blood) runs the same feedback gait in both controller paths over speed changes and automatic resets, comparing every transition. The example gait is hand-designed. Policy search starts from a separate network.

## Storage and synchronization

The [Vulkan host](../src/gpu) uses a single device-local buffer partitioned into four storage descriptors. Binding 0 is the immutable model. Binding 1 is dynamic physics and episode data. Binding 2 holds scalar observations, actions, policies and controller memory. Binding 3 holds optional traces, camera planes and the checkpoint. [The Blood layout definitions](../src/storage.blood) and [shader definitions](../shaders/worlds.glsl) specify the word offsets.

The runtime specializes pipelines for group size, replica count, task, number of bodies, edges and colors, enabled geometry and joint families, channel counts, CCD budget, cache stride, integration mode, network width and compact storage. Specialization ID 13 enables compact storage. The physics dispatches use push words 14 and 15 for the first world and exclusive end of a simulation tile. In the separate controller those words instead give the memory offset and channel count. The [Vulkan compute guide](https://docs.vulkan.org/guide/latest/compute_shaders.html) covers the dispatch model. Internal changes to the storage or specialization layout require rebuilding all kernels together.
