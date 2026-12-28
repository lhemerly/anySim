# Physics and scene model

## Build a world

Coordinates are right-handed with +Z up. Use meters, seconds, kilograms, newtons, radians, and radians per second. A control step holds actions constant for `solver.dt` seconds. For integration, `h = dt / substeps`. Contact and joint solver iterations apply within a substep.

A scene is either a Blood [`Scene`](../src/model.blood) or its strict JSON representation. Missing optional values use the Blood defaults. A supplied vector replaces the entire default vector, so `"gravity": {}` sets all three components to zero. Unknown fields and invalid dimensions are errors. Use `build/anysim scene NAME` to inspect the complete scene.

```json
{
  "bodies": [
    { "shape": { "type": "plane" }, "mass": 0, "friction": 0.9 },
    {
      "shape": { "type": "sphere", "radius": 0.12 },
      "position": { "z": 2 },
      "mass": 0.6,
      "restitution": 0.7
    }
  ],
  "drives": [{ "body": 1, "channel": 0, "force": { "x": 4 } }],
  "objective": {
    "task": "reach", "body": 1, "target": { "x": 1, "z": 0.12 },
    "radius": 0.15, "horizon": 240
  },
  "solver": { "substeps": 4, "iterations": 8 }
}
```

Each rigid body owns one primitive centered on its mass center. Body indices and action channels start at zero. A mass of zero creates a stationary collider. A static body can be repositioned through an explicit state write. Its velocity and spin are held at zero.

| Shape type | Dimensions | Local convention |
|---|---|---|
| `plane` | Infinite | Surface through `position`, outward normal +Z, zero mass required |
| `sphere` | `radius` | Solid ball |
| `capsule` | `radius` and `half_length` | Segment along Z capped by hemispheres, total end-to-end length `2 × (half_length + radius)` |
| `box` | `half` with `x,y,z` | Three half extents along the local axes |

`rotation` is a local-to-world quaternion in xyzw order, identity by default. `velocity` and `spin` are world vectors. The compiler normalizes orientations and computes the solid body's principal inertia. Capsule inertia includes both shifted hemisphere centroids. Friction combines by geometric mean and restitution by maximum. Linear `drag` and `angular_drag` are rates in inverse seconds.

A pair is eligible if at least one mass is positive, both `group & other.mask` tests are nonzero, and no connecting joint suppresses contact. The default body is in group 1 and accepts all groups. A joint defaults to `collide = false`. Use masks to exclude unrelated limbs or sensor geometry before the GPU sees the graph.

### Joint and drive conventions

Joint anchors are local to bodies `a` and `b`. The default axis is local +Y of A. Hinge rotation and fixed relative orientation use the initial relative quaternion. Initialize anchors consistently to avoid a large first-step correction.

| Joint kind | Constrained motion |
|---|---|
| `ball` | Bring the two anchors together |
| `distance` | Maintain the anchor separation `distance` |
| `hinge` | Match anchors and hinge axes, allowing twist about the axis |
| `fixed` | Match anchors and preserve the initial relative orientation |
| `slider` | Lock relative rotation, constrain transverse displacement and allow motion along the axis |

Hinge and slider coordinates have `lower` and `upper` stops. Hinge stops use the principal angle in [−π, π]. Slider position is the signed anchor separation along the axis in meters. A `passive` joint consumes no channel. An `effort` motor commands a signed fraction of available torque or force. A `speed` motor tracks `action × speed`. For a `position` motor, negative actions scale the lower endpoint and positive actions scale the upper endpoint. Zero requests zero clamped into the allowed interval. `gain` converts position error to desired velocity, capped by `speed`. All powered modes limit the accumulated motor impulse to `effort × actuator_scale × segment_duration`.

A `Drive` applies its `force` at the local `point` and adds a pure `torque`. The multiplier is `(bias + action[channel]) × actuator_scale`. By default both vectors are in world coordinates. `local = true` rotates both into the world. Several drives can share a channel or attach to one body. External `Wrenches` supply additional persistent world forces and torques at the mass center. They clear on reset.

## General 3D solver

[Scene compilation](../src/compile.blood) precomputes inertia, filters collision candidates, and [colors the resulting edges](../src/graph.blood). Each color has disjoint dynamic bodies. Static colliders are shared as read-only endpoints. This permits simultaneous impulse updates on independent joints and contacts, without floating-point atomics.

A [rigid workgroup](../shaders/rigid.comp) holds several worlds in transposed shared arrays. Neighboring lanes process the same operation in neighboring worlds. One worker per body handles integration. One worker per edge builds a joint row or contact manifold. One per action or hidden unit handles control. Lanes are reused between stages. Padded lanes take part in barriers and never write a real world's results. Solver phases with no active constraints in the workgroup can be skipped. Steps fused into one dispatch retain bodies in shared memory.

1. Apply gravity, drag, external wrenches and action-driven forces. The default for a contact-capable scene is a semi-implicit kick followed by a constrained drift. For scenes with no possible contacts the default splits the drift in half around the velocity solve. The latter improves accuracy for articulated motion. `--integrator symplectic` or `--integrator midpoint` overrides automatic selection.
2. Cull separated pairs with bounding spheres and primitive-specific tests. Sphere, capsule and plane routines use segment and plane witnesses. Capsule against box uses a piecewise quadratic segment-to-AABB minimum in box coordinates. Oriented boxes use 15 candidate separating axes, clipped faces or a closest-edge pair, and up to four witnesses. Each eligible pair owns its own manifold capacity.
3. Compute world inverse inertia and effective mass blocks. Project accumulated impulses across graph colors. The common normal mode of a patch applies a shared load at the centroid before individual point corrections. Sticking solves the coupled 2D tangent block. Sliding uses a scalar projected step with `2 / trace(K)` and a Coulomb disk so that anisotropic inertia cannot rotate the limiting friction direction away from slip.
4. Drift each body's center and advance its quaternion with an exponential rotation. For anisotropic bodies a midpoint angular velocity predicts the orientation, then the new angular velocity is reconstructed from the post-impulse world angular momentum. The [solver source](../shaders/impulses.glsl) and [rotation code](../shaders/spatial.glsl) give the exact discretization.

This is a finite-iteration velocity solver. Increasing substeps resolves changing geometry. Increasing iterations improves convergence of coupled constraints at a fixed pose. The discussion of accumulated impulses and smaller timesteps in [Solver2D](https://box2d.org/posts/2024/02/solver2d/) gives useful background. The code here implements a 3D solver.

### Contact settings

| Setting | Default | Interpretation |
|---|---:|---|
| `dt` | 1/60 | Seconds per control step, allowed 0.000001 to 0.2 |
| `substeps` | 4 | Integration slices, 1–128 |
| `iterations` | 8 | Constraint passes per slice, 1–128 |
| `slop` | 0.0004 | Penetration tolerated before applying recovery |
| `margin` | 0.002 | Distance for creating nearby contacts |
| `correction` | 0.2 | Penetration correction fraction |
| `recovery` | 2 | Maximum recovery speed |
| `joint_correction` | Automatic | 1 with split drift, otherwise `correction` |
| `bounce_threshold` | 0.25 | Minimum approaching speed for restitution |
| `warm_start` | 0 | Fraction of matched contact impulses reused, from 0 to 1 |
| `ccd_events` | 0 | Extra swept time splits per substep, up to 8 |

`--warm-start 1` can reduce the iterations required for a resting stack. [The cache](../shaders/warm.glsl) matches by normal and nearby witness location, reprojects friction, and adjusts for segment duration. It consumes `16 × (edges − joints) × cache_stride` bytes per world. The stride is 3, 5 or 9 four-float slots according to the maximum contact count. A pose write or episode reset invalidates the affected cache.

`--ccd N` enables [swept impacts](../shaders/sweep.glsl) for fast motion. Translation uses plane and sphere impact times, swept separating intervals for boxes and iterative advancement for rounded pairs. [Spinning bodies](../shaders/rotational.glsl) use time-varying orientations and a support-speed bound derived from angular momentum and energy. The earliest proposed impact wins per world. Each split refreshes geometry and can redirect the remaining path. A half-turn that finishes with the same collider shape can still strike an obstacle. See [the rotating-rod tests](../tests/sweep_tests.blood).

The event allowance is shared across the entire world in a substep. After it is exhausted, remaining time advances discretely. Closely spaced, grazing or very fast impacts can still be missed. Nonlinear angular prediction and contact recovery are approximate. Use smaller steps, more events and a positive margin to check convergence. Sweeps with contacts use the symplectic integrator. [The ricochet example](../examples/ricochet.json) exercises three collisions in 10 ms.

## Mechanisms and built-in tasks

The three [reduced models](../shaders/mechanism.comp) integrate their equations directly with fixed-step fourth-order Runge–Kutta. One invocation handles a complete world including measurements, control, reward and resets. All four stages in a substep use the same action. The general rigid solver handles the remaining [scenes](../src/environments.blood). These are anySim task definitions. Their action spaces, integration, timeouts and rewards can differ from other simulators.

| Name | Physical system | Inputs | Horizon |
|---|---|---:|---:|
| `cartpole` | Continuous force on a 1 kg cart with a 0.1 kg uniform pole | 1 | 500 |
| `pendulum` | Torque on a uniform 1 m, 1 kg rod about its end | 1 | 200 |
| `reacher` | Horizontal two-link arm with two uniform 0.5 m, 1 kg rods | 2 | 250 |
| `drop` | A rotating capsule, sphere and box above a plane | 0 | Unlimited |
| `tower` | Five boxes stacked on a plane | 0 | Unlimited |
| `rack` | 16 balls, four rails and a table, 200 candidate pairs | 0 | 360 |
| `push` | Force-controlled rolling body pushes a separate crate | 2 | 240 |
| `hover` | Four local thrust forces plus yaw torques | 4 | 500 |
| `balance` | Hinged inverted capsule with effort control | 1 | 400 |
| `swingup` | Passive shoulder and powered elbow | 1 | 360 |
| `walker` | Chassis and eight servo-driven leg links above a plane | 8 | 600 |

`horizon = 0` disables the time limit. All actions are normalized to [−1, 1]. For rigid tasks let `up` be the world Z component of the tracked body's local Z, and `cost = effort_cost × sum(action²)`. A body below `min_height` terminates any built-in rigid task except `free`.

- `free` yields zero reward. Use this for simulation without a task.
- `reach` rewards `−distance − cost`, adding 5 and terminating on entry into the goal radius. A radius of zero disables success termination, as used for hovering.
- `run` rewards `vx + 0.3 × up − 0.08 × |vy| − cost`. It terminates if `up < 0.1`.
- `balance` rewards `up − 0.01 × |spin|² − cost`. It terminates if `up < 0`.
- `cart_pole` in JSON uses a force of `10 × action` N. Reward is 1 per active transition including a failure step. Failure occurs outside ±2.4 m or ±12 degrees. Initial state components are uniform in [−0.05, 0.05). The angle is zero upright.
- `pendulum` uses `2 × action` N m. It rewards `−angle² − 0.1 × rate² − 0.004 × action²` using the pre-step state. It reports success within 0.1 rad and 0.25 rad/s of rest upright. Rates are capped at 8 rad/s.
- `reacher` uses two torques each of `2 × action` N m. It rewards `−tip_distance − cost`. Target direction is uniform and target radius uniform in [0.25, 0.95) m. Rates are capped at 20 rad/s. Success means the tip is closer than the requested radius.

Pendulum and reacher report instantaneous success without ending the episode. CartPole and balance use survival to the time limit as the evaluation criterion. Their success field stays zero.

### Randomization and limits

For rigid scenes, `noise.translation` adds one common XYZ offset to the dynamic bodies in a world, `noise.velocity` gives each moving body its own velocity perturbation, and `noise.target` offsets the goal. Each component is uniform in [−amplitude, amplitude). Large initial translations may violate a joint or place a body below the ground. The reduced tasks use their own reset distributions.

`noise.dynamics` sets the half-width of uniform multiplicative perturbations around 1. Four independent values affect gravity, mass including inertia, friction and actuator strength. The reacher uses the third value for damping. Reset randomness is keyed by seed, world and episode, while random control also uses elapsed time and action channel.

The implementation targets many small scenes. A single topology has 1–64 rigid bodies, at most 512 joint and collision edges combined, 512 drives and 64 channels. Static filtering is quadratic at compile time. Each step still tests the retained pairs. Use masks for sparse systems. A compiled batch supports up to 4,194,304 worlds with one arena below 4 GiB, further limited by available memory, per-binding range, shared memory and group limits. The launch planner rejects oversized configurations.

The [convergence tests](../tests/reference_tests.blood) compare against finer FP64 dynamics. The [geometry tests](../tests/geometry_tests.blood) use independent corner projections, convex distance minimization and analytical inclined-plane results. These checks cover the supplied scales. Extreme aspect ratios, mass ratios, speeds and nearly singular mechanisms need independent validation.
