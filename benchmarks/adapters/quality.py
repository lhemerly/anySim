"""Trajectory distances in the same COM frames and model-based physical checks."""

import numpy as np
from models import DT, records, xyz


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def normalized(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def distances(sample, reference):
    # wxyz unit quaternions. The smaller chord handles the q/-q ambiguity,
    # including the case where two poses coincide below acos precision.
    p = 1000 * np.linalg.norm(sample[..., :3] - reference[..., :3], axis=-1)
    q = normalized(sample[..., 3:])
    r = normalized(reference[..., 3:])
    chord = np.minimum(np.linalg.norm(q - r, axis=-1), np.linalg.norm(q + r, axis=-1))
    a = np.rad2deg(4 * np.arcsin(np.clip(chord / 2, 0, 1)))
    return p, a


def rotate(q, v):
    t = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


def constraints(scene, poses):
    spec = records(scene)
    pos = poses[..., :3]
    rot = normalized(poses[..., 3:])
    zero = np.zeros_like(pos[..., 0, :])
    identity = np.zeros_like(rot[..., 0, :])
    identity[..., 0] = 1

    def frame(j):
        return (pos[..., j - 1, :], rot[..., j - 1, :]) if j else (zero, identity)

    residuals = []
    for joint in spec["joints"]:
        pa, qa = frame(joint["a"])
        pb, qb = frame(joint["b"])
        d = (pb + rotate(qb, xyz(joint["anchor_b"]))) - (pa + rotate(qa, xyz(joint["anchor_a"])))
        if joint["kind"] == "slider":
            axis = rotate(qa, xyz(joint["axis"]))
            d -= np.sum(d * axis, axis=-1, keepdims=True) * axis
        residuals.append(1000 * np.linalg.norm(d, axis=-1))
    metrics = {}
    if residuals:
        gaps = np.stack(residuals)
        metrics.update(anchor_rms_mm=rms(gaps), anchor_max_mm=float(gaps.max()))
    if spec["bodies"][0]["shape"]["type"] == "plane":
        # Local direction of the global Z axis. All box half-extents,
        # capsule cylinder half-lengths and radii are measured in meters.
        floors = []
        for i, body in enumerate(spec["bodies"][1:]):
            shape = body["shape"]
            q = rot[..., i, :] * np.array([1, -1, -1, -1])
            up = np.abs(rotate(q, np.array([0.0, 0.0, 1.0])))
            if shape["type"] == "box":
                radius = up @ xyz(shape["half"])
            else:
                radius = shape["radius"] + shape.get("half_length", 0.0) * up[..., 2]
            floors.append(pos[..., i, 2] - radius)
        gap = np.stack(floors).min(axis=0)
        metrics.update(
            max_ground_overlap_mm=float(1000 * np.maximum(0, -gap).max()),
            end_ground_gap_mm=float(1000 * gap[-1].mean()),
        )
    return metrics


def summarize(scene, full, reference):
    # Exclude the common starting pose in all statistics. Reduce one 3D
    # Euclidean distance per moving body, world and control interval.
    poses = full[1:]
    p, a = distances(poses, reference[1:])
    time, world, body = np.unravel_index(np.argmax(p), p.shape)
    metrics = {
        "position_rms_mm": rms(p),
        "position_p95_mm": float(np.percentile(p, 95)),
        "position_p99_mm": float(np.percentile(p, 99)),
        "position_max_mm": float(p.max()),
        "angle_rms_deg": rms(a),
        "angle_max_deg": float(a.max()),
        "end_rms_mm": rms(p[-1]),
        "root_rms_mm": rms(p[..., 0]),
        "end_root_rms_mm": rms(p[-1, ..., 0]),
        "peak_interval": int(time + 1),
        "peak_world": int(world),
        "peak_body": int(body + 1),
    }
    metrics.update(constraints(scene, poses))
    base = poses[:, :, 0, :3]
    if scene in ("walker", "gait"):
        metrics.update(
            mean_end_x_m=float(base[-1, :, 0].mean()),
            mean_end_z_m=float(base[-1, :, 2].mean()),
            min_base_z_m=float(base[:, :, 2].min()),
            fallen=int((base[:, :, 2] < 0.28).any(axis=0).sum()),
            before_contact_rms_mm=rms(p[:3]),
        )
    if scene == "stack":
        metrics["mean_end_top_z_m"] = float(poses[-1, :, -1, 2].mean())
    if scene == "drop":
        # 15 steps at 60Hz is 250ms, safely before the earliest impact.
        t = 15 * DT
        exact = full[0, :, 0, 2] - 0.5 * 9.81 * t * t
        metrics["freefall_250ms_rms_mm"] = rms(1000 * (full[15, :, 0, 2] - exact))
        metrics["mean_end_z_m"] = float(base[-1, :, 2].mean())
    return metrics, {
        "rms_mm": np.sqrt(np.mean(p * p, axis=(1, 2))).tolist(),
        "rms_deg": np.sqrt(np.mean(a * a, axis=(1, 2))).tolist(),
        "mean_x": base[..., 0].mean(1).tolist(),
        "mean_z": base[..., 2].mean(1).tolist(),
    }
