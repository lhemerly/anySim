"""Unranked diagnostics for the unmodified, full-batch JAX code path."""

import hashlib
import os
from time import perf_counter_ns

import jax
import mujoco
import numpy as np
from compare import require
from models import DT


def diagnose(c, run, replay, dev):
    def inspect(result):
        q, v, time, _, summary = jax.device_get(result)
        require(np.isfinite(q).all() and np.isfinite(v).all(), "nonfinite result")
        require(np.allclose(time, c.steps * DT, atol=2e-5), "incomplete rollout")
        details = {}
        if c.closed:
            require(np.isfinite(summary[0]).all(), "nonfinite return")
            details.update(
                mean_return=float(summary[0].mean(dtype=np.float64)), terminals=int(summary[1].sum())
            )
        return q, details

    for _ in range(c.args.warmup):
        inspect(run())
    endpoints, wall, stats = [], [], []
    for _ in range(c.args.samples):
        begin = perf_counter_ns()
        result = run()
        wall.append(perf_counter_ns() - begin)
        q, details = inspect(result)
        endpoints.append(q)
        stats.append(details)
    instrumented = replay()
    target, replay_stats = inspect(instrumented)
    trace = np.asarray(instrumented[3])
    require(np.isfinite(trace).all() and np.array_equal(target[: c.k], trace[-1]), "invalid probe")
    spread = np.ptp(np.stack(endpoints), axis=0)
    errors = [float(np.max(np.abs(q - target))) for q in endpoints]
    row = dict(
        engine="mjx-stock",
        included_in_rankings=False,
        scene=c.name,
        worlds=c.n,
        intervals=c.steps,
        probe_worlds=c.k,
        substeps=c.args.substeps,
        iteration_limit=c.args.iterations,
        warmup=c.args.warmup,
        stimulus_sha256=hashlib.sha256(c.binary).hexdigest(),
        scene_sha256=hashlib.sha256(c.xml.read_bytes() + c.scene.read_bytes()).hexdigest(),
        version=mujoco.__version__,
        jax=jax.__version__,
        device=str(dev),
        kind=dev.device_kind,
        xla_flags=os.getenv("XLA_FLAGS"),
        hsa_override=os.getenv("HSA_OVERRIDE_GFX_VERSION"),
        precision=target.dtype.itemsize * 8,
        wall_ns=wall,
        median_world_steps_s=c.steps * c.n * 1e9 / float(np.median(wall)),
        peak_to_peak_qpos=float(spread.max()),
        peak_to_peak_xyz_m=float(spread[:, :3].max()),
        peak_to_peak_joint_rad=float(spread[:, 7:].max()),
        varying_worlds_at_least_1e_minus_4=int(np.sum(np.max(spread, axis=1) >= 1e-4)),
        max_qpos_gap_to_replay=errors,
        replay_guard_passes=bool(max(errors) < 1e-4 and spread.max() < 1e-4),
    )
    if c.closed:
        row.update(timed_feedback=stats, replay_feedback=replay_stats)
    print(f"Unranked MJX diagnostic, largest qpos range {row['peak_to_peak_qpos']:.8g}.", flush=True)
    return row, c.cartesian(np.concatenate((c.initial[None, : c.k], trace)))
