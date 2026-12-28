"""Produce a small offline visual replay from verified integrated body poses."""

from base64 import b64encode

import numpy as np
from models import records, xyz

PROBES = (0, 50, 100)
VARIANTS = (
    "anysim",
    "anysim-4-16",
    "anysim-8-32",
    "anysim-16-8",
    "mujoco",
    "mjx",
    "mjwarp",
    "genesis",
    "genesis-perf",
    "mujoco-64",
)


def capture(out, scene, variant, poses, peak=None):
    if variant not in VARIANTS:
        return
    if scene not in out:
        spec = records(scene)
        shapes = []
        for body in spec["bodies"][1:]:
            shape = body["shape"]
            if shape["type"] == "box":
                shapes.append(["box", *xyz(shape["half"]).tolist()])
            else:
                shapes.append([shape["type"], shape["radius"], shape.get("half_length", 0)])
        probes = PROBES
        if peak is not None:
            probes = tuple(dict.fromkeys((*PROBES, peak[0])))
        out[scene] = dict(
            ground=spec["bodies"][0]["shape"]["type"] == "plane",
            bodies=shapes,
            frames=len(poses),
            probes=probes,
            peak=peak,
            runs={},
        )
    entry = out[scene]
    if poses.shape != (entry["frames"], 101, len(entry["bodies"]), 7):
        raise ValueError(f"no matching trajectory for {scene} {variant}")
    # Explicit little-endian float32 for display. Analysis uses the original NPZ data.
    samples = np.ascontiguousarray(poses[:, entry["probes"]].transpose(1, 0, 2, 3), dtype="<f4")
    entry["runs"][variant] = b64encode(samples.tobytes()).decode("ascii")
