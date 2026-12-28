"""One physical description generates both MJCF and anySim scenes."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "benchmarks" / "fixtures"
CASES = ("cart", "arm", "drop", "stack", "walker")
DT, SUBSTEPS, ITERATIONS, STEPS = 1.0 / 60.0, 4, 8, 32
MU = 0.8
ZERO = (0.0, 0.0, 0.0)


def vec(a):
    return dict(zip("xyz", a))


def xyz(v):
    return np.array([v[k] for k in "xyz"], dtype=np.float64)


def string(x):
    return " ".join(f"{a:.15g}" for a in x)


def records(case):
    if case == "gait":
        spec = records("walker")
        for j in spec["joints"]:
            j["effort"] = 8.0
        return spec
    ground = case in ("drop", "stack", "walker")
    bodies, joints = [], []

    def body(kind, param, mass, pos):
        shape = {"type": kind}
        if kind == "box":
            shape["half"] = vec(param)
        if kind == "sphere":
            shape["radius"] = param
        if kind == "capsule":
            shape["radius"], shape["half_length"] = param
        idx = len(bodies)
        # Walker parts collide only with ground. The stack includes every pair.
        group = 2 if idx and case == "walker" else 1
        mask = (2 if not idx and case == "walker" else 1) if ground else 0
        bodies.append(
            {
                "shape": shape,
                "position": vec(pos),
                "mass": mass,
                "friction": MU,
                "group": group,
                "mask": mask,
            }
        )
        return idx

    def joint(a, b, offset, channel=None, axis=(0, 1, 0), kind="hinge", limits=None):
        # Every body frame coincides with the mass center. Joints start at zero.
        anchor = xyz(bodies[b]["position"]) + offset - xyz(bodies[a]["position"])
        j = {
            "kind": kind,
            "a": a,
            "b": b,
            "anchor_a": vec(anchor.tolist()),
            "anchor_b": vec(offset),
            "axis": vec(axis),
        }
        if limits:
            j["lower"], j["upper"] = limits
        if channel is not None:
            j.update(motor="effort", channel=channel, effort=1.0)
        joints.append(j)

    if ground:
        body("plane", None, 0.0, ZERO)
    else:
        body("sphere", 0.01, 0.0, ZERO)
    if case in ("cart", "stabilize"):
        body("box", (0.16, 0.09, 0.07), 1.0, ZERO)
        # Iyy = m / 12 and COM height 0.5 as in the classic uniform pole.
        body("box", (0.02, 0.02, math.sqrt(0.25 - 0.02**2)), 0.1, (0, 0, 0.50))
        joint(0, 1, ZERO, 0, (1, 0, 0), "slider", (-100, 100))
        joint(1, 2, (0, 0, -0.50))
        if case == "stabilize":
            joints[0]["effort"] = 10.0
    elif case == "arm":
        body("capsule", (0.045, 0.20), 0.42, (0, 0, -0.20))
        body("capsule", (0.045, 0.20), 0.42, (0, 0, -0.60))
        joint(0, 1, (0, 0, 0.20))
        joint(1, 2, (0, 0, 0.20), 0)
    elif case == "drop":
        body("sphere", 0.10, 1.0, (0, 0, 0.70))
    elif case == "stack":
        for i in range(5):
            body("box", (0.22, 0.22, 0.20), 1.0, (0, 0, 0.205 + 0.41 * i))
    elif case == "walker":
        body("box", (0.31, 0.16, 0.07), 3.2, (0, 0, 0.59))
        for i in range(4):
            x, y = (-0.24 if i < 2 else 0.24), (-0.20 if i % 2 == 0 else 0.20)
            hip = body("capsule", (0.045, 0.12), 0.42, (x, y, 0.455))
            knee = body("capsule", (0.045, 0.12), 0.42, (x, y, 0.185))
            joint(1, hip, (0, 0, 0.135), 2 * i, limits=(-0.85, 0.85))
            joint(hip, knee, (0, 0, 0.135), 2 * i + 1, limits=(-1.2, 0.35))
    else:
        raise ValueError(case)
    return {
        "bodies": bodies,
        "joints": joints,
        "gravity": vec((0, 0, -9.81)),
        "objective": {"task": "free", "horizon": 0},
        "solver": {
            "dt": DT,
            "substeps": SUBSTEPS,
            "iterations": ITERATIONS,
            "integrator": "symplectic",
            "margin": 0.0,
            "slop": 0.0,
            "warm_start": 0.0,
            "ccd_events": 0,
        },
    }


def inertia(body):
    m, s = body["mass"], body["shape"]
    if s["type"] == "box":
        a, b, c = xyz(s["half"]) ** 2
        return m / 3 * np.array((b + c, a + c, a + b))
    r = s["radius"]
    if s["type"] == "sphere":
        return 0.4 * m * r * r * np.ones(3)
    h = s["half_length"]
    cyl = m * (3 * h) / (3 * h + 2 * r)
    cap = m - cyl
    xx = cyl * (h * h / 3 + r * r / 4) + cap * (0.4 * r * r + h * h + 0.75 * h * r)
    return np.array((xx, xx, (0.5 * cyl + 0.4 * cap) * r * r))


def mjcf(case, spec):
    root = ET.Element("mujoco", model=case)
    el = ET.SubElement
    el(root, "compiler", angle="radian", inertiafromgeom="false", balanceinertia="false")
    opt = el(
        root,
        "option",
        timestep=str(DT / SUBSTEPS),
        gravity=string(xyz(spec["gravity"])),
        integrator="Euler",
        solver="Newton",
        iterations=str(ITERATIONS),
        tolerance="1e-8",
        cone="pyramidal" if case in ("cart", "arm", "stabilize") else "elliptic",
        impratio="1",
        ls_iterations="20",
        ls_tolerance="0.01",
        jacobian="dense",
    )
    el(opt, "flag", warmstart="disable")
    default = el(root, "default")
    el(
        default,
        "geom",
        condim="3",
        friction=f"{MU} 0 0",
        solref="0.01 1",
        solimp="0.9 0.95 0.001",
        margin="0",
    )
    world = el(root, "worldbody")
    bodies, joints = spec["bodies"], spec["joints"]
    if bodies[0]["shape"]["type"] == "plane":
        el(
            world,
            "geom",
            name="floor",
            type="plane",
            size="0 0 0.1",
            contype="1",
            conaffinity=str(bodies[0]["mask"]),
        )
    children = {j["b"]: j for j in joints}
    nodes = {0: world}
    motors = []
    for idx, b in enumerate(bodies[1:], 1):
        j = children.get(idx)
        a = j["a"] if j else 0
        pos = xyz(b["position"]) - xyz(bodies[a]["position"])
        part = nodes[idx] = el(nodes[a], "body", name=f"b{idx}", pos=string(pos))
        el(part, "inertial", pos="0 0 0", mass=str(b["mass"]), diaginertia=string(inertia(b)))
        if j:
            args = {
                "name": f"j{idx}",
                "type": "slide" if j["kind"] == "slider" else "hinge",
                "axis": string(xyz(j["axis"])),
                "pos": string(xyz(j["anchor_b"])),
                "damping": "0",
                "armature": "0",
                "frictionloss": "0",
            }
            if "lower" in j:
                args.update(limited="true", range=string((j["lower"], j["upper"])))
            else:
                args["limited"] = "false"
            el(part, "joint", **args)
            if "channel" in j:
                motors.append((j["channel"], f"j{idx}"))
        else:
            el(part, "freejoint", name=f"root{idx}")
        s = b["shape"]
        size = (
            xyz(s["half"])
            if "half" in s
            else ([s["radius"], s["half_length"]] if "half_length" in s else [s["radius"]])
        )
        el(
            part,
            "geom",
            name=f"g{idx}",
            type=s["type"],
            size=string(size),
            contype=str(b["group"]),
            conaffinity=str(b["mask"]),
        )
    if motors:
        actuator = el(root, "actuator")
        for i, name in sorted(motors):
            el(
                actuator,
                "motor",
                name=f"u{i}",
                joint=name,
                gear=str(int({"stabilize": 10, "gait": 8}.get(case, 1))),
                ctrllimited="true",
                ctrlrange="-1 1",
            )
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


def stimuli(case, n, steps=STEPS):
    """World-indexed, prefix-stable stimuli. Units are meters, N or Nm."""
    w = np.arange(n)
    phi = ((w * 37 + 11) % 101) / 101.0
    t = np.arange(steps)[:, None] / 32.0
    dz = np.zeros(n)
    if case in ("drop", "stack", "walker", "gait"):
        dz = 0.004 * phi
    if case == "stabilize":
        u = np.zeros((steps, n, 1))
    elif case == "gait":
        u = np.broadcast_to(gait_targets(steps)[:, None, :], (steps, n, 8))
    elif case == "cart":
        u = 0.90 * np.sin(2 * np.pi * (t + phi))
    elif case == "arm":
        u = 0.54 * np.cos(2 * np.pi * (1.5 * t + phi))
    elif case == "walker":
        u = np.empty((steps, n, 8))
        for i, sign in enumerate((1, -1, -1, 1)):
            phase = 2 * np.pi * (1.25 * t + phi)
            u[:, :, 2 * i] = sign * 0.065 * np.sin(phase)
            u[:, :, 2 * i + 1] = -0.028 + sign * 0.035 * np.cos(phase)
    else:
        u = np.empty((steps, n, 0))
    return dz.astype("<f4"), u.reshape(steps, n, -1).astype("<f4")


def gait_targets(steps):
    # All operations are exact binary fractions. The inline GPU controller
    # computes these same targets directly from the control-step counter.
    t = np.arange(steps)[:, None]
    phase = t + np.array([16, 0, 0, 16])
    ramp = np.minimum(1.0, t / 32.0)

    def tri(k):
        return np.abs((k % 32) / 8.0 - 2.0) - 1.0

    knee = -0.5 * ramp * np.maximum(0, tri(phase))
    hip = -0.5 * knee + 0.125 * ramp * tri(phase + 24)
    return np.stack([hip, knee], axis=-1).reshape(steps, 8).astype("<f4")


def cart_starts(n):
    # Column order is x, pole angle, cart speed, pole angular speed.
    w = np.arange(n)[:, None]
    phases = (w * [37, 57, 23, 41] + [11, 13, 17, 43]) % 101
    return (0.001 * (phases - 50)).astype("<f4")


def generate():
    FIXTURES.mkdir(exist_ok=True, parents=True)
    for case in (*CASES, "stabilize", "gait"):
        spec = records(case)
        (FIXTURES / (case + ".json")).write_text(json.dumps(spec, indent=2) + "\n")
        (FIXTURES / (case + ".xml")).write_text(mjcf(case, spec))


if __name__ == "__main__":
    generate()
