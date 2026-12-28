"""External MuJoCo Warp client. Capture an entire 4-substep control interval in a CUDA graph."""

import argparse
import gc
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import mujoco
import mujoco_warp as mw
import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from compare import Case, require, save_pair, timed  # noqa: E402
from models import CASES, DT, ITERATIONS, STEPS, SUBSTEPS, cart_starts, gait_targets  # noqa: E402


@wp.kernel
def open_loop(
    inputs: wp.array3d(dtype=float), clock: wp.array(dtype=int), ctrl: wp.array2d(dtype=float)
):
    i = wp.tid()
    t = clock[i]
    for j in range(ctrl.shape[1]):
        ctrl[i, j] = inputs[t, i, j]
    clock[i] = t + 1


@wp.kernel
def cart(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
):
    i = wp.tid()
    ctrl[i, 0] = wp.tanh(0.35 * q[i, 0] + 4.6 * q[i, 1] + 1.25 * v[i, 0] + 2.0 * v[i, 1])


@wp.kernel
def gait(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    targets: wp.array2d(dtype=float),
    clock: wp.array(dtype=int),
    ctrl: wp.array2d(dtype=float),
):
    i = wp.tid()
    t = clock[i]
    for a in range(8):
        kp = 24.0 if a % 2 == 0 else 14.0
        kd = 0.5625 if a % 2 == 0 else 0.15625
        torque = kp * (targets[t, a] - q[i, 7 + a]) - kd * v[i, 6 + a]
        ctrl[i, a] = wp.clamp(torque / 8.0, -1.0, 1.0)
    clock[i] = t + 1


@wp.kernel
def reward(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
    scores: wp.array(dtype=float),
    failed: wp.array(dtype=int),
):
    i = wp.tid()
    if ctrl.shape[1] == 8:
        effort = float(0.0)
        for a in range(8):
            effort += ctrl[i, a] * ctrl[i, a]
        h = q[i, 2] - 0.56
        scores[i] += 1.0 - v[i, 0] - h * h - q[i, 1] * q[i, 1] - 0.001 * effort
        if q[i, 2] < 0.28:
            failed[i] = 1
    else:
        x = q[i, 0]
        a0 = q[i, 1]
        speed = v[i, 0]
        omega = v[i, 1]
        u = ctrl[i, 0]
        scores[i] += 1.0 - (x * x + a0 * a0 + 0.01 * (speed * speed + omega * omega) + 0.001 * u * u)
        if wp.abs(x) > 2.4 or wp.abs(a0) > 0.20943951023931953:
            failed[i] = 1


# No collision pair can pass the masks in the three joint-only cases. Otherwise size
# the pools to the fixture. MuJoCo Warp's sticky overflow bitmask is checked on every run.
CAPACITY = {
    "cart": (0, 1),
    "arm": (0, 0),
    "stabilize": (0, 1),
    "drop": (1, 3),
    "stack": (32, 96),
    "walker": (16, 48),
    "gait": (16, 48),
}
MULTI_CONTACT = ("stack", "walker", "gait")
DIAGNOSTICS = ("unordered", "stock")


def configure(m, scene, profile):
    model = mw.put_model(m)
    # The put_model importer clamps the Newton tolerance for short float32 solves.
    imported_tolerance = float(model.opt.tolerance.numpy()[0])
    expected_tol = imported_tolerance
    if profile in ("matched", "unordered", "inactive"):
        expected_tol = float(m.opt.tolerance)
        model.opt.tolerance.fill_(expected_tol)
    if scene in MULTI_CONTACT and profile not in DIAGNOSTICS:
        model.opt.deterministic = int(mw.DeterminismType.ALL)
    for field, expected in [
        ("timestep", m.opt.timestep),
        ("tolerance", expected_tol),
        ("ls_tolerance", m.opt.ls_tolerance),
        ("impratio_invsqrt", 1.0),
    ]:
        require(np.all(getattr(model.opt, field).numpy() == np.float32(expected)), f"{field} drift")
    require(model.opt.ls_iterations == m.opt.ls_iterations, "line search limit drift")
    return model, imported_tolerance


def diagnostic(c, wall, poses, details):
    # Never pass a failing trial to the normal Case.record() path. Keep the
    # measurements and all error values for a separate, unfiltered comparison.
    return dict(
        diagnostic=True,
        engine="mjwarp",
        scene=c.name,
        worlds=c.n,
        probe_worlds=c.k,
        intervals=c.steps,
        dt=DT,
        substeps=SUBSTEPS,
        iteration_limit=ITERATIONS,
        kernel=platform.release(),
        python=platform.python_version(),
        numpy=np.__version__,
        warmup=c.args.warmup,
        stimulus_sha256=hashlib.sha256(c.binary).hexdigest(),
        scene_sha256=hashlib.sha256(c.xml.read_bytes() + c.scene.read_bytes()).hexdigest(),
        wall_ns=wall,
        median_world_steps_s=c.n * c.steps * 1e9 / float(np.median(wall)),
        **details,
    ), poses


def measure(c):
    device = wp.get_device()
    require(device.is_cuda, "a CUDA GPU is required for MJWarp measurements")
    model, imported_tolerance = configure(c.model, c.name, c.args.profile)
    contacts, constraints = CAPACITY[c.name]
    if c.args.profile == "inactive":
        require(c.name in ("cart", "stabilize"), "cart limit control only")
        constraints = 0
    d = mw.make_data(c.model, nworld=c.n, nconmax=contacts, njmax=constraints)
    require(d.qpos.dtype == wp.float32 and d.qvel.dtype == wp.float32, "expected fp32")
    require(model.opt.iterations == ITERATIONS and int(model.opt.integrator) == 0, "solver drift")
    require(int(model.opt.solver) == int(c.model.opt.solver), "solver substitution")
    require(int(model.opt.cone) == int(c.model.opt.cone), "cone substitution")
    require(int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_WARMSTART), "warmstarting on")
    q0 = wp.array(c.initial, dtype=wp.float32)
    v0 = wp.array(cart_starts(c.n)[:, 2:].copy(), dtype=wp.float32) if c.feedback else None
    if c.gait:
        targets = wp.array(gait_targets(c.steps), dtype=wp.float32)
    elif c.controlled and not c.closed:
        inputs = wp.array(c.controls, dtype=wp.float32)
    clock = wp.zeros(c.n, dtype=int)
    scores = wp.zeros(c.n, dtype=wp.float32)
    failed = wp.zeros(c.n, dtype=int)

    def start():
        mw.reset_data(model, d)
        wp.copy(d.qpos, q0)
        if c.feedback:
            wp.copy(d.qvel, v0)
        clock.zero_()
        scores.zero_()
        failed.zero_()
        d.overflow.zero_()
        wp.synchronize_device(device)

    def interval():
        if c.feedback:
            wp.launch(cart, dim=c.n, inputs=[d.qpos, d.qvel, d.ctrl])
        elif c.gait:
            wp.launch(gait, dim=c.n, inputs=[d.qpos, d.qvel, targets, clock, d.ctrl])
        elif c.controlled:
            wp.launch(open_loop, dim=c.n, inputs=[inputs, clock, d.ctrl])
        for _ in range(SUBSTEPS):
            mw.step(model, d)
        if c.closed:
            wp.launch(reward, dim=c.n, inputs=[d.qpos, d.qvel, d.ctrl, scores, failed])

    start()
    interval()  # materialize the required kernels before capturing the graph
    wp.synchronize_device(device)
    start()
    with wp.ScopedCapture(device=device) as capture:
        interval()

    def run():
        for _ in range(c.steps):
            wp.capture_launch(capture.graph)
        wp.synchronize_device(device)

    def snapshot():
        require(not d.overflow.numpy().any(), "MuJoCo Warp overflow")
        require(np.allclose(d.time.numpy(), c.steps * DT, rtol=1e-5, atol=1e-5), "integration time")
        if c.controlled and not c.feedback:
            require(np.all(clock.numpy() == c.steps), "control count")
        if c.closed:
            require(not failed.numpy().any(), "feedback terminated")
        arrays = [d.qpos.numpy(), d.qvel.numpy(), scores.numpy()[:, None]]
        result = np.column_stack(arrays)
        require(np.isfinite(result).all(), "nonfinite final state")
        return result

    # Copies, overflow checks and all trace inspection happen outside each timer.
    endpoints = []
    wall, _ = timed(c, start, run, lambda _: endpoints.append(snapshot()))
    start()
    trace = [d.qpos.numpy()[: c.k].copy()]
    for _ in range(c.steps):
        wp.capture_launch(capture.graph)
        trace.append(d.qpos.numpy()[: c.k].copy())
    wp.synchronize_device(device)
    replay = snapshot()
    errors = np.abs(np.stack(endpoints) - replay)
    gaps = errors.max(axis=(1, 2)).tolist()
    nq = c.model.nq
    print(f"{c.name}: worst endpoint error {max(gaps):.7g}", flush=True)
    details = dict(
        version=version("mujoco-warp"),
        mujoco=mujoco.__version__,
        warp=wp.__version__,
        precision=32,
        profile=c.args.profile,
        determinism=int(model.opt.deterministic),
        backend="cuda",
        device=device.name,
        graph_intervals=1,
        imported_tolerance=imported_tolerance,
        tolerance=float(model.opt.tolerance.numpy()[0]),
        ls_iterations=model.opt.ls_iterations,
        max_replay_error=max(gaps),
        max_qpos_error=float(errors[:, :, :nq].max()),
        max_qvel_error=float(errors[:, :, nq:-1].max()),
        max_return_error=float(errors[:, :, -1].max()),
        changed_worlds=int((errors.max(axis=(0, 2)) >= 1e-4).sum()),
        changed_positions=int((errors[:, :, :nq].max(axis=(0, 2)) >= 1e-4).sum()),
        endpoint_errors=gaps,
        verified_worlds=c.n,
        overflow=0,
        naconmax=d.naconmax,
        njmax=d.njmax,
        solver=mujoco.mjtSolver(model.opt.solver).name,
        cone=mujoco.mjtCone(model.opt.cone).name,
    )
    if c.closed:
        details.update(mean_return=float(replay[:, -1].mean(dtype=np.float64)), terminals=0)
    poses = c.cartesian(np.stack(trace))
    if c.args.profile in DIAGNOSTICS:
        return diagnostic(c, wall, poses, details)
    return c.record(wall, poses, **details)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=(*CASES, "stabilize", "gait"),
        default=[*CASES, "stabilize", "gait"],
    )
    parser.add_argument("--worlds", nargs="+", type=int, default=[4096])
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--profile", choices=("matched", "default", "inactive", *DIAGNOSTICS), default="matched"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.profile in DIAGNOSTICS:
        require(not args.resume and set(args.cases) <= set(MULTI_CONTACT), "diagnostic cases only")
    args.engine, args.probe, args.performance = "mjwarp", 101, False
    args.substeps, args.iterations = SUBSTEPS, ITERATIONS
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    folder = args.out / args.engine
    folder.mkdir(parents=True, exist_ok=True)
    for name in args.cases:
        args.steps = 128 if name in ("stabilize", "gait") else STEPS
        for n in args.worlds:
            dest = folder / f"{name}-{n}.json"
            c = Case(name, n, args)
            if args.resume and c.reusable(dest):
                old = json.loads(dest.read_text())
                require(old.get("profile") == args.profile, f"{dest} was generated with another profile")
                continue
            print("Start MJWarp", dest.stem, flush=True)
            row, poses = measure(c)
            save_pair(dest, row, poses)
            print(f"{dest.stem}: {row['median_world_steps_s']:,.0f} world-steps/s", flush=True)
            gc.collect()


if __name__ == "__main__":
    main()
