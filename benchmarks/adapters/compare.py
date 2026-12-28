"""Repeated warm simulation intervals. All setup, logging and quality passes are untimed."""

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import mujoco as mj
import numpy as np
from models import (
    CASES,
    DT,
    FIXTURES,
    ITERATIONS,
    MU,
    ROOT,
    STEPS,
    SUBSTEPS,
    cart_starts,
    gait_targets,
    inertia,
    mjcf,
    records,
    stimuli,
    xyz,
)


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def save_pair(dest, row, poses):
    # Replays with identical bytes can share an inode after extracting the
    # companion archive. Replace each file instead of truncating through a link.
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        trace = Path(tmp) / "poses.npz"
        metadata = Path(tmp) / "record.json"
        np.savez_compressed(trace, poses=poses)
        metadata.write_text(json.dumps(row, allow_nan=False, indent=2) + "\n")
        trace.replace(dest.with_suffix(".npz"))
        metadata.replace(dest)


class Case:
    def __init__(self, name, n, args):
        self.name, self.n, self.args = name, n, args
        self.k = min(n, args.probe)
        self.steps = args.steps
        self.xml = FIXTURES / (name + ".xml")
        self.scene = FIXTURES / (name + ".json")
        self.model = m = mj.MjModel.from_xml_path(str(self.xml))
        self.dz, self.controls = stimuli(name, n, self.steps)
        self.initial = np.tile(m.qpos0, (n, 1))
        self.feedback = name == "stabilize"
        self.gait = name == "gait"
        self.closed = self.feedback or self.gait
        if self.feedback:
            self.initial[:] = cart_starts(n)[:, :2]
        self.dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]].tolist()
        self.controlled = m.nu > 0
        spec = json.loads(self.scene.read_text())
        require(spec == records(name), "JSON is stale. Rebuild with models.py")
        require(self.xml.read_text() == mjcf(name, spec), "MJCF is stale. Rebuild with models.py")
        require(
            m.nu == self.controls.shape[2] and m.nbody == len(spec["bodies"]), "wrong MJCF dimensions"
        )
        require(
            m.opt.timestep == DT / SUBSTEPS and m.opt.iterations == ITERATIONS, "wrong MJCF settings"
        )
        require(
            np.allclose(m.opt.gravity, xyz(spec["gravity"])) and np.all(m.geom_friction[:, 0] == MU),
            "gravity or friction mismatch",
        )
        require(
            np.all(m.dof_damping == 0)
            and np.all(m.dof_armature == 0)
            and np.all(m.dof_frictionloss == 0),
            "unexpected passive effects",
        )
        require(m.opt.disableflags & mj.mjtDisableBit.mjDSBL_WARMSTART, "MuJoCo warmstart enabled")
        require(
            m.opt.solver == mj.mjtSolver.mjSOL_NEWTON
            and m.opt.integrator == mj.mjtIntegrator.mjINT_EULER,
            "unexpected integrator or solver",
        )
        for j in spec["joints"]:
            if "channel" in j:
                i = j["channel"]
                require(
                    m.actuator_gear[i, 0] == j["effort"]
                    and m.actuator_trnid[i, 0] == m.joint(f"j{j['b']}").id,
                    "motor force scale or channel mismatch",
                )
        for j, body in enumerate(spec["bodies"][1:], 1):
            require(np.isclose(m.body_mass[j], body["mass"]), "wrong imported mass")
            require(
                np.allclose(m.body_inertia[j], inertia(body), atol=1e-10)
                and np.allclose(m.body_iquat[j], [1.0, 0.0, 0.0, 0.0]),
                "wrong inertia",
            )
        for j, typ in enumerate(m.jnt_type):
            if typ == mj.mjtJoint.mjJNT_FREE:
                self.initial[:, m.jnt_qposadr[j] + 2] += self.dz
        self.start_pose = self.cartesian(self.initial[: self.k][None])[0]

    @property
    def binary(self):
        # anySim uses feature-major matrices. Every engine uses identical
        # float32 stimuli, widened to float64 on the native MuJoCo path.
        if self.feedback:
            return cart_starts(self.n).tobytes()
        if self.gait:
            return self.dz.tobytes() + gait_targets(self.steps).tobytes()
        return self.dz.tobytes() + self.controls.transpose(0, 2, 1).tobytes()

    def cartesian(self, q):
        m = self.model
        d = mj.MjData(m)
        out = np.empty((*q.shape[:2], m.nbody - 1, 7))
        for t, states in enumerate(q):
            for w, pose in enumerate(states):
                d.qpos[:] = pose
                mj.mj_kinematics(m, d)
                out[t, w, :, :3] = d.xpos[1:]
                out[t, w, :, 3:] = d.xquat[1:]
        return out

    def record(self, wall, poses, **details):
        m = self.model
        require(len(wall) == self.args.samples and min(wall) > 0, "missing timing samples")
        require(poses.shape == (self.steps + 1, self.k, m.nbody - 1, 7), "wrong trace size")
        require(np.isfinite(poses).all(), "nonfinite trajectory")
        require(0 <= details["max_replay_error"] < 1e-4, "timed result differs from instrumented replay")
        require(np.max(np.abs(np.linalg.norm(poses[..., 3:], axis=-1) - 1)) < 1e-4, "bad quaternion")
        initial_error = float(np.max(np.abs(poses[0] - self.start_pose)))
        require(initial_error < 1e-5, f"initial state mismatch: {initial_error}")
        return dict(
            engine=self.args.engine,
            scene=self.name,
            worlds=self.n,
            probe_worlds=self.k,
            kernel=platform.release(),
            python=platform.python_version(),
            numpy=np.__version__,
            intervals=self.steps,
            substeps=self.args.substeps,
            dt=DT,
            iteration_limit=self.args.iterations,
            active_controls=m.nu,
            dynamic_bodies=m.nbody - 1,
            warmup=self.args.warmup,
            stimulus_sha256=hashlib.sha256(self.binary).hexdigest(),
            scene_sha256=hashlib.sha256(self.xml.read_bytes() + self.scene.read_bytes()).hexdigest(),
            max_initial_error=initial_error,
            wall_ns=wall,
            median_world_steps_s=self.n * self.steps * 1e9 / float(np.median(wall)),
            **details,
        ), poses

    def reusable(self, dest):
        if not dest.exists() or not dest.with_suffix(".npz").exists():
            return False
        old = json.loads(dest.read_text())
        eq = {
            "engine": self.args.engine,
            "scene": self.name,
            "worlds": self.n,
            "probe_worlds": self.k,
            "intervals": self.steps,
            "substeps": self.args.substeps,
            "iteration_limit": self.args.iterations,
            "warmup": self.args.warmup,
            "stimulus_sha256": hashlib.sha256(self.binary).hexdigest(),
            "scene_sha256": hashlib.sha256(self.xml.read_bytes() + self.scene.read_bytes()).hexdigest(),
        }
        if self.args.engine.startswith("mujoco"):
            eq.update(threads=min(self.n, self.args.threads))
            if self.closed and self.args.engine == "mujoco":
                eq.update(policy_backend="native C + OpenMP")
        if self.args.engine.startswith("genesis"):
            eq.update(performance=self.args.performance)
        if self.args.engine.startswith("mjx"):
            old.setdefault("vectorized_worlds", self.n)
            eq.update(
                precision=32,
                vectorized_worlds=self.n,
                xla_flags=os.getenv("XLA_FLAGS"),
                hsa_override=os.getenv("HSA_OVERRIDE_GFX_VERSION"),
            )
        require(
            all(old.get(k) == v for k, v in eq.items()) and len(old["wall_ns"]) == self.args.samples,
            f"Existing result {dest} has different settings. Select a new --out or remove --resume.",
        )
        return True


def run_blood(c):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        data = path / "inputs.bin"
        data.write_bytes(c.dz.tobytes() if c.gait else c.binary)
        req = {
            "scene": str(c.scene),
            "samples": c.args.samples,
            "steps": c.steps,
            "worlds": c.n,
            "data": str(data),
            "warmup": c.args.warmup,
            "probe": c.k,
            "interactive": c.args.engine == "anysim-step",
            "feedback": c.closed,
            "gait": c.gait,
            "iterations": c.args.iterations,
            "substeps": c.args.substeps,
            "compact": c.args.engine == "anysim-compact",
            "fusion": 1 if c.args.engine == "anysim-f1" else 0,
        }
        config = path / "job.json"
        config.write_text(json.dumps(req))
        result = json.loads(
            subprocess.check_output([str(ROOT / "build/matchbench"), str(config)], cwd=ROOT)
        )
    poses = np.asarray(result.pop("poses")).reshape(c.steps + 1, c.k, c.model.nbody - 1, 7)
    wall = result.pop("wall_ns")
    require(result["max_replay_error"] < 1e-4, "fused and stepwise dynamics disagree")
    require(
        result["plan"]["substeps"] == c.args.substeps
        and result["plan"]["iterations"] == c.args.iterations,
        "settings drift",
    )
    require(result["device"]["kind"] != 4, "software Vulkan device")
    if c.closed:
        result["mean_return"] = result["summary"]["reward_sum"] / c.n
        result["terminals"] = result["summary"]["terminations"]
        require(result["terminals"] == 0, "failure during feedback test")
    return c.record(wall, poses, **result)


def timed(c, start, run, observe=None):
    wall = []
    for i in range(c.args.warmup + c.args.samples):
        start()
        begin = perf_counter_ns()
        result = run()
        elapsed = perf_counter_ns() - begin
        if i >= c.args.warmup:
            wall.append(elapsed)
            if observe is not None:
                observe(result)
    return wall, result


def native_setup(c, model, r):
    size = mj.mj_stateSize(model, mj.mjtState.mjSTATE_FULLPHYSICS)
    x0 = np.zeros((c.n, size))
    x0[:, 1 : 1 + model.nq] = c.initial
    if c.feedback:
        x0[:, 1 + model.nq :] = cart_starts(c.n)[:, 2:]
    u = (
        np.ascontiguousarray(np.repeat(c.controls.transpose(1, 0, 2), r, axis=1), dtype=np.float64)
        if c.controlled
        else None
    )
    return x0, u


def native_trace(c, model=None, r=SUBSTEPS):
    require(not c.closed, "use feedback replay")
    from mujoco.rollout import Rollout

    m = c.model if model is None else model
    x0, u = native_setup(c, m, r)
    trace = np.empty((c.k, c.steps * r, x0.shape[-1]))
    with Rollout(nthread=0) as pool:
        pool.rollout(
            [m] * c.k,
            [mj.MjData(m)],
            x0[: c.k],
            None if u is None else u[: c.k],
            skip_checks=True,
            nstep=c.steps * r,
            state=trace,
        )
    require(np.isfinite(trace).all(), "unstable reference")
    require(np.allclose(trace[:, -1, 0], c.steps * DT), "reference stopped early")
    q = np.concatenate((c.initial[None, : c.k], trace[:, r - 1 :: r, 1 : m.nq + 1].transpose(1, 0, 2)))
    return c.cartesian(q)


def run_native(c):
    from mujoco.rollout import Rollout

    if c.closed:
        if c.args.engine == "mujoco-numpy":
            return native_feedback(c)
        from native_feedback import measure

        return measure(c)
    m = c.model
    r = SUBSTEPS
    x0, u = native_setup(c, m, r)
    threads = min(c.n, c.args.threads)
    data = [mj.MjData(m) for _ in range(threads)]
    models = [m] * c.n
    # The native C++ loop consumes contiguous validated buffers. Skip the
    # optional per-substep trajectory output. Quality uses a separate replay.
    with Rollout(nthread=threads if threads > 1 else 0) as pool:

        def run():
            pool.rollout(models, data, x0, u, skip_checks=True, nstep=c.steps * r)

        wall, _ = timed(c, lambda: None, run)
    require(any(abs(d.time - c.steps * DT) < 1e-8 for d in data), "native rollout did not advance")
    require(all(not any(w.number for w in d.warning) for d in data), "MuJoCo warning during integration")
    trace = native_trace(c)
    # Workers finish on different world indices, but the stimulus repeats
    # after 101 worlds. Compare each completed state to its nearest replay.
    gap = 0.0
    if c.k == min(c.n, 101):
        for d in data:
            if d.time > 0:
                mj.mj_kinematics(m, d)
                direct = np.column_stack([d.xpos[1:], d.xquat[1:]])
                gap = max(gap, float(np.abs(trace[-1] - direct).max(axis=(1, 2)).min()))
        require(gap < 1e-8, "native timed worker ended outside the replay population")
    return c.record(
        wall,
        trace,
        version=mj.__version__,
        threads=threads,
        precision=64,
        max_replay_error=gap,
        thread_times=[d.time for d in data],
    )


def native_feedback(c):
    from mujoco.rollout import Rollout

    m = c.model
    x0, _ = native_setup(c, m, SUBSTEPS)
    threads = min(c.n, c.args.threads)
    data = [mj.MjData(m) for _ in range(threads)]
    models = [m] * c.n
    u = np.empty((c.n, SUBSTEPS, 1))
    states = np.empty((c.n, SUBSTEPS, x0.shape[-1]))
    current = x0.copy()
    returns = np.empty(c.n)
    falls = np.empty(c.n, dtype=bool)

    def start():
        current[:] = x0
        returns.fill(0)
        falls.fill(False)

    with Rollout(nthread=threads if threads > 1 else 0) as pool:

        def run(collect=False):
            trace = [current[: c.k, 1:3].copy()] if collect else []
            x, a, v, w = current[:, 1:].T
            for _ in range(c.steps):
                action = np.tanh(0.35 * x + 4.6 * a + 1.25 * v + 2 * w)
                u[:, :, 0] = action[:, None]
                pool.rollout(models, data, current, u, skip_checks=True, nstep=SUBSTEPS, state=states)
                current[:] = states[:, -1]
                returns[:] += 1 - (x * x + a * a + 0.01 * (v * v + w * w) + 0.001 * action * action)
                falls[:] |= (np.abs(x) > 2.4) | (np.abs(a) > np.pi / 15)
                if collect:
                    trace.append(current[: c.k, 1:3].copy())
            return trace

        wall, _ = timed(c, start, run)
        q = current.copy()
        score = float(returns.mean())
        require(
            np.allclose(q[:, 0], c.steps * DT) and not np.any(falls), "feedback incomplete or unstable"
        )
        start()
        trace = np.stack(run(True))
    require(np.isfinite(q).all() and np.array_equal(current, q), "native feedback replay mismatch")
    return c.record(
        wall,
        c.cartesian(trace),
        version=mj.__version__,
        threads=threads,
        precision=64,
        mean_return=score,
        terminals=int(falls.sum()),
        max_replay_error=0.0,
        policy_backend="NumPy + native Rollout per control interval",
    )


def run_mjx(c):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", False)
    from mujoco import mjx

    dev = jax.devices()[0]
    require(dev.platform in ("gpu", "rocm", "cuda"), "MJX requires an accelerator in this test")
    if c.args.engine == "mjx-ordered":
        require("rocm" in str(dev), "ordered lowering requires ROCm")
    m = mjx.put_model(c.model, impl="jax")
    template = mjx.make_data(c.model, impl="jax")
    dtype = jnp.float32
    require(template.qpos.dtype == dtype and m.qpos0.dtype == dtype, "MJX precision mismatch")
    init = jnp.asarray(c.initial, dtype=dtype)
    controls = (
        cart_starts(c.n)[:, 2:] if c.feedback else (gait_targets(c.steps) if c.gait else c.controls)
    )
    u = jnp.asarray(controls, dtype=dtype)

    def integrate(d, ctrl):
        d = d.replace(ctrl=ctrl)
        return jax.lax.fori_loop(0, SUBSTEPS, lambda _, st: mjx.step(m, st), d)

    advance = jax.vmap(integrate)

    # Contact-rich legged motion is sensitive to compiler reassociation.
    # Use the same compiled program for timing and replay. A dynamic flag
    # enables per-step sampling in the replay without changing the solver.
    @jax.jit
    def legged(q0, actions, collect):
        d = jax.vmap(lambda q: template.replace(qpos=q))(q0)
        kp = jnp.asarray([24.0, 14.0] * 4)
        kd = jnp.asarray([0.5625, 0.15625] * 4)
        samples = jnp.zeros((c.steps, c.k, c.model.nq), dtype=q0.dtype)

        def walk(index, carry):
            state, score, fell, trace = carry
            if c.gait:
                torque = kp * (actions[index] - state.qpos[:, 7:]) - kd * state.qvel[:, 6:]
                act = jnp.clip(torque / 8, -1.0, 1.0)
            else:
                act = actions[index]
            d = advance(state, act)
            if c.gait:
                y, z = d.qpos[:, 1:3].T
                reward = 1 - d.qvel[:, 0] - (z - 0.56) ** 2 - y * y - 0.001 * jnp.sum(act * act, axis=1)
                score, fell = score + reward, fell | (z < 0.28)
            trace = jax.lax.cond(
                collect,
                lambda x: jax.lax.dynamic_update_slice_in_dim(x, d.qpos[None, : c.k], index, axis=0),
                lambda x: x,
                trace,
            )
            return d, score, fell, trace

        carry = (d, jnp.zeros(q0.shape[0], dtype=q0.dtype), jnp.zeros(q0.shape[0], dtype=bool), samples)
        end, score, fell, trace = jax.lax.fori_loop(0, c.steps, walk, carry)
        return end.qpos, end.qvel, end.time, trace, (score, fell) if c.gait else None

    @partial(jax.jit, static_argnums=2)
    def simulate(q0, actions, collect):
        if c.feedback:
            d = jax.vmap(lambda q, v: template.replace(qpos=q, qvel=v))(q0, actions)

            def feedback_step(carry, _):
                state, score, fell = carry
                x, a = state.qpos.T
                v, w = state.qvel.T
                act = jnp.tanh(0.35 * x + 4.6 * a + 1.25 * v + 2 * w)
                d = advance(state, act[:, None])
                x, a = d.qpos.T
                v, w = d.qvel.T
                score = score + (1 - (x * x + a * a + 0.01 * (v * v + w * w) + 0.001 * act * act))
                fell = fell | (jnp.abs(x) > 2.4) | (jnp.abs(a) > jnp.pi / 15)
                return (d, score, fell), d.qpos[: c.k] if collect else None

            init_carry = (d, jnp.zeros(c.n, dtype=q0.dtype), jnp.zeros(c.n, dtype=bool))
            (end, score, fell), samples = jax.lax.scan(feedback_step, init_carry, None, length=c.steps)
            return end.qpos, end.qvel, end.time, samples, (score, fell)
        d = jax.vmap(lambda q: template.replace(qpos=q))(q0)

        def step(state, ctrl):
            d = advance(state, ctrl)
            return d, d.qpos[: c.k] if collect else None

        end, samples = jax.lax.scan(step, d, actions)
        return end.qpos, end.qvel, end.time, samples, None

    quadruped = c.name in ("walker", "gait")
    dispatch = legged if quadruped else simulate
    timed_flag = jnp.array(False) if quadruped else False
    replay_flag = jnp.array(True) if quadruped else True

    def run():
        return jax.block_until_ready(dispatch(init, u, timed_flag))

    if c.args.engine == "mjx-stock":
        # Diagnose run-to-run variation separately. These records deliberately
        # have a different schema and never enter the ranked comparison.
        from mjx_diagnostics import diagnose

        return diagnose(c, run, lambda: jax.block_until_ready(dispatch(init, u, replay_flag)), dev)

    endpoints = []

    def check_endpoint(result):
        pos, vel, t, _, score = jax.device_get(result)
        require(np.isfinite(pos).all() and np.isfinite(vel).all(), "MJX nonfinite endpoint")
        require(np.allclose(t, c.steps * DT, atol=2e-5), "MJX stopped early")
        if c.closed:
            require(np.isfinite(score[0]).all() and not score[1].any(), "MJX feedback failed")
        endpoints.append(pos)

    wall, (q, v, clock, _, summary) = timed(c, lambda: None, run, check_endpoint if quadruped else None)
    probe_q, _, _, trace, _ = jax.block_until_ready(dispatch(init, u, replay_flag))
    details = {"dynamic_probe": quadruped, "vectorized_worlds": c.n}
    if c.args.engine == "mjx-ordered":
        from mjx_ordered import NAME

        details["indexed_addition"] = NAME
    for key, state in [
        ("timed qpos", q),
        ("timed qvel", v),
        ("replayed qpos", probe_q),
        ("trace", trace),
    ]:
        bad = np.argwhere(~np.isfinite(np.asarray(state)))
        if bad.size:
            print(
                f"MJX {key} has {len(bad)} nonfinite entries. First index {bad[0].tolist()}", flush=True
            )
    require(
        np.isfinite(np.asarray(trace)).all(),
        "nonfinite MJX trajectory, first index is control step minus one",
    )
    require(np.isfinite(np.asarray(q)).all() and np.isfinite(np.asarray(v)).all(), "MJX nonfinite state")
    require(
        np.array_equal(np.asarray(probe_q)[: c.k], np.asarray(trace)[-1]), "MJX replay endpoint mismatch"
    )
    if c.closed:
        details.update(
            mean_return=float(np.asarray(summary[0]).mean(dtype=np.float64)),
            terminals=int(np.asarray(summary[1]).sum()),
        )
        require(details["terminals"] == 0, "MJX feedback terminated")
    replay_gap = float(np.max(np.abs(np.asarray(q) - np.asarray(probe_q))))
    if quadruped:
        repeat_q = run()[0]
        repeat_gap = float(np.ptp(np.stack([*endpoints, np.asarray(repeat_q)]), axis=0).max())
        replay_gap = max(float(np.max(np.abs(end - np.asarray(probe_q)))) for end in endpoints)
        details["max_repeat_error"] = repeat_gap
        details["checked_endpoints"] = len(endpoints)
        print(
            f"Maximum qpos difference, identical timed code {repeat_gap}, replay {replay_gap}",
            flush=True,
        )
        require(repeat_gap < 1e-4, "identical MJX calls differ")
    require(np.allclose(np.asarray(clock), c.steps * DT, atol=2e-5), "MJX stopped early")
    states = np.concatenate((c.initial[None, : c.k], np.asarray(trace)))
    return c.record(
        wall,
        c.cartesian(states),
        version=mj.__version__,
        device=str(dev),
        kind=dev.device_kind,
        platform=dev.platform,
        jax=jax.__version__,
        precision=int(q.dtype.itemsize * 8),
        max_replay_error=replay_gap,
        hsa_override=os.getenv("HSA_OVERRIDE_GFX_VERSION"),
        xla_flags=os.getenv("XLA_FLAGS"),
        **details,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--engine",
        choices=[
            "anysim",
            "anysim-step",
            "anysim-f1",
            "anysim-compact",
            "mujoco",
            "mujoco-numpy",
            "mjx",
            "mjx-stock",
            "mjx-ordered",
            "genesis",
            "genesis-cpu",
        ],
        required=True,
    )
    p.add_argument("--worlds", type=int, nargs="+", default=[1, 128, 1024, 4096])
    p.add_argument(
        "--cases",
        choices=(*CASES, "stabilize", "gait"),
        nargs="+",
        help="Open-loop fixtures by default. Use mjx-ordered for legged MJX fixtures.",
    )
    p.add_argument("--substeps", type=int, default=SUBSTEPS, help="anySim sensitivity checks only")
    p.add_argument("--iterations", type=int, default=ITERATIONS, help="anySim sensitivity checks only")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--samples", type=int, default=9)
    p.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    p.add_argument("--steps", type=int, help="Defaults to 128 for feedback and 32 for open-loop cases")
    p.add_argument("--probe", type=int, default=101)
    p.add_argument("--out", type=Path, default=ROOT / "build/comparison/data")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--performance", action="store_true")
    args = p.parse_args()
    if args.cases is None:
        if args.engine == "mjx":
            args.cases = [name for name in CASES if name != "walker"]
        elif args.engine in ("mjx-stock", "mjx-ordered"):
            args.cases = ["walker"]
        elif args.engine == "mujoco-numpy":
            args.cases = ["stabilize"]
        else:
            args.cases = list(CASES)
    if args.steps is None:
        args.steps = 128 if set(args.cases).issubset(("stabilize", "gait")) else STEPS
    if args.engine == "mjx-stock":
        require(set(args.cases).issubset(("walker", "gait")), "legged diagnostics only")
        require(not args.resume, "run these diagnostics from scratch")
    if args.engine == "mjx-ordered":
        require(set(args.cases).issubset(("walker", "gait")), "legged scenes only")
        from mjx_ordered import install

        install()
    # An unmodified MJX run can still be requested separately on smaller legged batches.
    if args.engine == "mjx" and set(args.cases).intersection(("walker", "gait")):
        flags = os.environ.get("XLA_FLAGS", "")
        if "--xla_gpu_deterministic_ops=" not in flags:
            os.environ["XLA_FLAGS"] = (flags + " --xla_gpu_deterministic_ops=true").strip()
    require(
        args.engine != "mujoco-numpy" or args.cases == ["stabilize"], "NumPy baseline is feedback-only"
    )
    require(
        args.engine.startswith("anysim") or (args.iterations, args.substeps) == (ITERATIONS, SUBSTEPS),
        "keep the competitor settings at the fixture values",
    )
    require(
        not args.performance or args.engine.startswith("genesis"), "performance flag is Genesis-only"
    )
    require(
        min(args.worlds + [args.samples, args.steps, args.warmup, args.probe, args.threads]) > 0,
        "positive sizes only",
    )
    directory = args.out / args.engine
    directory.mkdir(parents=True, exist_ok=True)
    if args.engine.startswith("genesis"):
        from genesis_engine import init, measure

        init(args)
    elif args.engine.startswith("anysim"):
        measure = run_blood
    elif args.engine.startswith("mujoco"):
        measure = run_native
    else:
        measure = run_mjx
    for scene in args.cases:
        for n in args.worlds:
            name = f"{scene}-{n}"
            dest = directory / (name + ".json")
            c = Case(scene, n, args)
            if args.resume and c.reusable(dest):
                continue
            print(f"Start {args.engine} {name}", flush=True)
            row, poses = measure(c)
            save_pair(dest, row, poses)
            print(f"{name}: {row['median_world_steps_s']:,.0f} world-steps/s", flush=True)
            gc.collect()


if __name__ == "__main__":
    main()
