"""Untimed MuJoCo timestep refinement. A sensitivity check, not a ground truth oracle."""

import hashlib
from argparse import ArgumentParser, Namespace
from pathlib import Path

import mujoco as mj
import numpy as np
from compare import Case, native_trace, save_pair
from models import CASES, DT, ROOT
from native_feedback import measure


def main():
    p = ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "build/comparison/refined")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--substeps", type=int, nargs="+", default=[16, 64])
    p.add_argument("--cases", nargs="+", default=[*CASES, "stabilize", "gait"])
    args = p.parse_args()
    for r in args.substeps:
        out = args.out / str(r)
        out.mkdir(parents=True, exist_ok=True)
        for scene in args.cases:
            steps = 128 if scene in ["stabilize", "gait"] else 32
            print(f"Native reference {r} substeps {scene}", flush=True)
            c = Case(scene, 101, Namespace(probe=101, steps=steps, threads=args.threads))
            m = c.model
            m.opt.timestep = DT / r
            m.opt.iterations = 32
            m.opt.tolerance = 1.0e-11
            poses = measure(c, reference_substeps=r) if c.closed else native_trace(c, m, r)
            if not np.isfinite(poses).all():
                raise RuntimeError("nonfinite refined poses")
            meta = {
                "scene": scene,
                "version": mj.__version__,
                "worlds": c.n,
                "intervals": steps,
                "dt": DT,
                "substeps": r,
                "iterations": m.opt.iterations,
                "tolerance": m.opt.tolerance,
                "stimulus_sha256": hashlib.sha256(c.binary).hexdigest(),
                "scene_sha256": hashlib.sha256(c.xml.read_bytes() + c.scene.read_bytes()).hexdigest(),
            }
            save_pair(out / (scene + ".json"), meta, poses)


if __name__ == "__main__":
    main()
