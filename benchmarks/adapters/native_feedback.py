"""Compiled MuJoCo-only feedback loop with no Python callbacks between steps."""

import ctypes as ct
import os
import subprocess
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
from compare import require, timed
from models import SUBSTEPS, cart_starts, gait_targets


def measure(c, reference_substeps=None):
    folder = Path(mj.__file__).resolve().parent
    lib = folder / f"libmujoco.so.{mj.__version__}"
    m = c.model
    threads = min(c.args.threads, c.n)
    workers = [mj.MjData(m) for _ in range(threads)]
    buf = (ct.c_void_p * threads)(*[d._address for d in workers])
    if c.gait:
        x0 = np.column_stack([c.initial, np.zeros((c.n, m.nv))])
        targets = gait_targets(c.steps).astype(np.float64)
    else:
        x0 = np.require(cart_starts(c.n), dtype=np.float64, requirements=["C"])
        targets = np.empty(0)
    returns = np.empty(c.n)
    last = np.empty_like(x0)
    trace = np.empty((c.steps + 1, c.k, m.nq))
    trace[0] = c.initial[: c.k]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "feedback.so"
        cc = os.environ.get("CC", "cc")
        subprocess.run(
            [
                cc,
                "-std=c11",
                "-O3",
                "-fopenmp",
                "-fPIC",
                "-shared",
                "-I" + str(folder / "include"),
                str(Path(__file__).with_name("mujoco_feedback.c")),
                str(lib),
                "-Wl,-rpath," + str(folder),
                "-lm",
                "-o",
                str(path),
            ],
            check=True,
        )
        task = ct.CDLL(str(path)).feedback
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        task.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_void_p),
            *([ct.c_int] * 4),
            array,
            array,
            array,
            array,
            ct.c_int,
            array,
        ]
        task.restype = ct.c_int
        dest = trace[1:]
        r = SUBSTEPS if reference_substeps is None else reference_substeps

        def run(k=0):
            return task(m._address, buf, threads, c.n, c.steps, r, x0, targets, last, returns, k, dest)

        if reference_substeps is not None:
            require(run(c.k) == 0, "invalid refined feedback trajectory")
            return c.cartesian(trace)
        wall, bad = timed(c, lambda: None, run)
        require(bad == 0 and np.isfinite(last).all(), "native MuJoCo feedback failed")
        expected = last.copy()
        score = returns.copy()
        require(
            run(c.k) == 0 and np.array_equal(expected, last) and np.array_equal(score, returns),
            "native MuJoCo feedback replay failed",
        )
    return c.record(
        wall,
        c.cartesian(trace),
        version=mj.__version__,
        threads=threads,
        precision=64,
        mean_return=float(score.mean()),
        terminals=0,
        max_replay_error=0.0,
        policy_backend="native C + OpenMP",
        compiler=subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
    )
