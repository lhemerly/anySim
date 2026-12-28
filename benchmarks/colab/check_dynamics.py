"""Untimed CPU cross-check of the Warp model and policy on three worlds per scene."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from compare import native_trace  # noqa: E402
from native_feedback import measure as feedback  # noqa: E402
from quality import summarize  # noqa: E402
from warp_engine import (  # noqa: E402
    CAPACITY,
    DT,
    SUBSTEPS,
    Case,
    cart,
    cart_starts,
    configure,
    gait,
    gait_targets,
    mw,
    open_loop,
    require,
    reward,
    wp,
)


def check(name):
    args = SimpleNamespace(probe=3, threads=1, steps=128 if name in ("gait", "stabilize") else 32)
    c = Case(name, 3, args)
    m, _ = configure(c.model, name, "matched")
    contacts, rows = CAPACITY[name]
    d = mw.make_data(c.model, nworld=c.n, nconmax=contacts, njmax=rows)
    wp.copy(d.qpos, wp.array(c.initial, dtype=float))
    if c.feedback:
        wp.copy(d.qvel, wp.array(cart_starts(c.n)[:, 2:].copy(), dtype=float))
    ctrl = wp.array(c.controls, dtype=float) if c.controlled and not c.closed else None
    targets = wp.array(gait_targets(c.steps), dtype=float) if c.gait else None
    clock = wp.zeros(c.n, dtype=int)
    scores = wp.zeros(c.n, dtype=float)
    failed = wp.zeros(c.n, dtype=int)
    trace = [d.qpos.numpy().copy()]
    for _ in range(c.steps):
        if c.feedback:
            wp.launch(cart, c.n, inputs=[d.qpos, d.qvel, d.ctrl])
        elif c.gait:
            wp.launch(gait, c.n, inputs=[d.qpos, d.qvel, targets, clock, d.ctrl])
        elif c.controlled:
            wp.launch(open_loop, c.n, inputs=[ctrl, clock, d.ctrl])
        for _ in range(SUBSTEPS):
            mw.step(m, d)
        if c.closed:
            wp.launch(reward, c.n, inputs=[d.qpos, d.qvel, d.ctrl, scores, failed])
        trace.append(d.qpos.numpy().copy())
    require(not failed.numpy().any() and not d.overflow.numpy().any(), "failed CPU dynamics")
    require(np.allclose(d.time.numpy(), c.steps * DT, rtol=1e-5), "truncated simulation")
    reference = feedback(c, reference_substeps=SUBSTEPS) if c.closed else native_trace(c)
    simulated = c.cartesian(np.stack(trace))
    require(np.isfinite(simulated).all(), "nonfinite dynamics")
    require(np.max(np.abs(simulated[1] - reference[1])) < 1e-5, "first step mismatch")
    metrics, _ = summarize(name, simulated, reference)
    print(
        f"{name}: {metrics['position_rms_mm']:.6g} mm RMS, {metrics['position_max_mm']:.6g} mm peak",
        flush=True,
    )


if __name__ == "__main__":
    wp.set_device("cpu")
    for scene in CAPACITY:
        check(scene)
