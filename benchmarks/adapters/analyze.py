"""Recompute medians and pose errors from raw evidence, rejecting mismatched runs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from compare import Case, require
from models import CASES, DT, ROOT
from playback import capture
from quality import distances, rms, summarize

SCENES = (*CASES, "stabilize", "gait")
PRIMARY = ("anysim", "mujoco", "mjx", "genesis")
ABLATIONS = ("anysim-step", "anysim-f1", "anysim-compact")
WORLD_COUNTS = (1, 128, 1024, 4096)
SWEEP = ((4, 4), (4, 16), (4, 32), (8, 8), (8, 16), (16, 8), (8, 32), (16, 16), (16, 32))
CLOSED = ("stabilize", "gait")
LEGGED = ("walker", "gait")


def plan(raw, performance=True):
    for name in SCENES:
        if name == "stabilize":
            for n in (16384, 65536):
                for engine in PRIMARY:
                    yield (raw / "data" / engine, engine, name, n, 4, 8)
                if performance:
                    yield (raw / "performance" / "genesis", "genesis-perf", name, n, 4, 8)
        crossover = ("anysim", "mujoco")
        if name not in CLOSED:
            crossover += ("anysim-step",)
        for n in (2, 4, 8, 16, 32, 64, 256, 512):
            for engine in crossover:
                yield (raw / "crossover" / engine, engine, name, n, 4, 8)
        for n in WORLD_COUNTS:
            for engine in PRIMARY + (ABLATIONS[1:] if name in CLOSED else ABLATIONS):
                variant = "mjx-ordered" if engine == "mjx" and name in LEGGED else engine
                yield (raw / "data" / variant, engine, name, n, 4, 8)
            if performance:
                yield (raw / "performance" / "genesis", "genesis-perf", name, n, 4, 8)
            if name == "stabilize":
                yield (raw / "feedback_numpy" / "mujoco-numpy", "mujoco-numpy", name, n, 4, 8)
            if n == 4096:
                for engine in ("anysim", "mujoco", "genesis"):
                    yield (raw / "replicate" / engine, engine + "-repeat", name, n, 4, 8)
                if performance:
                    yield (raw / "replicate/performance/genesis", "genesis-perf-repeat", name, n, 4, 8)
                if name != "stabilize":
                    for sub, it in SWEEP:
                        yield (
                            raw / "sweep" / f"{sub}-{it}" / "anysim",
                            f"anysim-{sub}-{it}",
                            name,
                            n,
                            sub,
                            it,
                        )


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(name, n):
    args = SimpleNamespace(steps=128 if name in CLOSED else 32, probe=101)
    c = Case(name, n, args)
    eq = {
        "scene": name,
        "worlds": n,
        "intervals": c.steps,
        "dt": DT,
        "stimulus_sha256": sha(c.binary),
        "scene_sha256": sha(c.xml.read_bytes() + c.scene.read_bytes()),
    }
    return eq, c.start_pose, c.model.nu


def read_poses(path, eq, start):
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as saved:
        poses = saved["poses"].astype(np.float64)
    require(poses.shape == (eq["intervals"] + 1, *start.shape), f"{path}: wrong replay count")
    require(np.isfinite(poses).all(), f"{path}: nonfinite poses")
    require(np.max(np.abs(poses[0] - start)) < 1e-5, f"{path}: starting position mismatch")
    require(
        np.max(np.abs(np.linalg.norm(poses[..., 3:], axis=-1) - 1)) < 1e-4, f"{path}: quaternion norm"
    )
    return poses


def schedule(plan, steps):
    """Reconstruct the untaped, warm-start-free 3D request from src/batch.blood."""
    replicas = plan["worlds_per_group"]
    groups = plan["groups"]
    require(replicas > 0 and groups == 1 + (plan["worlds"] - 1) // replicas, "incorrect grid dimensions")
    require(plan["cache_stride"] == plan["ccd_events"] == 0, "unexpected cached or CCD work")
    work = plan["substeps"] * plan["iterations"] * (plan["group_size"] // replicas) * replicas
    budget = plan["work_limit"]
    cap = min(plan["fusion"], max(1, budget // (work * groups)))
    require(cap > 0, "invalid dispatch fusion")
    commands = 0
    for first in range(0, steps, cap):
        count = min(cap, steps - first)
        width = max(1, budget // (work * count))
        commands += 1 + (groups - 1) // width
    return {
        "workgroup_size": plan["group_size"],
        "worlds_per_group": replicas,
        "workgroups": groups,
        "max_steps_per_dispatch": min(cap, steps),
        "computed_dispatches": commands,
    }


def load_run(
    path,
    label,
    sub,
    it,
    signature,
    *,
    gpu_name="Radeon RX 6600 XT",
    genesis_backend="amdgpu",
    workers=6,
):
    raw = json.loads(path.read_text())
    eq, start, nu = signature
    eq = dict(
        eq,
        probe_worlds=start.shape[0],
        dynamic_bodies=start.shape[1],
        active_controls=nu,
        substeps=sub,
        iteration_limit=it,
        warmup=3,
        engine=path.parent.name,
    )
    for key, expected in eq.items():
        require(raw[key] == expected, f"{path}: {key} differs, expected {expected}, got {raw[key]}")
    require(
        0 <= raw["max_initial_error"] < 1e-5 and 0 <= raw["max_replay_error"] < 1e-4,
        f"{path}: initial state or replay mismatch",
    )
    n, steps = eq["worlds"], eq["intervals"]
    wall = np.array(raw["wall_ns"], dtype=np.float64)
    require(
        wall.shape == (9,) and np.isfinite(wall).all() and wall.min() > 0, f"{path}: missing samples"
    )
    rate = n * steps * 1e9 / np.median(wall)
    require(math.isclose(raw["median_world_steps_s"], rate, rel_tol=1e-12), f"{path}: rate mismatch")
    if label.startswith("anysim"):
        plan = raw["plan"]
        summary = raw["summary"]
        require(
            raw["device"]["kind"] == 2
            and plan["kernel"] == 0
            and plan["substeps"] == sub
            and plan["iterations"] == it
            and plan["integrator"] == "symplectic"
            and plan["worlds"] == n
            and plan["bodies"] == eq["dynamic_bodies"] + 1
            and plan["actions"] == nu
            and plan["sequence_steps"] == (1 if eq["scene"] in CLOSED else steps)
            and plan["environment"] == (eq["scene"] + ".spv" if eq["scene"] in CLOSED else "")
            and plan["trace_steps"] == plan["horizon"] == plan["sensor"]["views"] == 0
            and not plan["autoreset"]
            and plan["warm_start"] == 0
            and plan["ccd_events"] == 0
            and plan["compact"] == (label == "anysim-compact")
            and summary["min_elapsed"] == steps == summary["max_elapsed"]
            and summary["restarts_since_seed"]
            == summary["faulted_worlds_since_reset"]
            == summary["numerical_faults"]
            == 0,
            f"{path}: invalid anySim execution",
        )
        require(
            (label != "anysim-f1" or plan["fusion"] == 1)
            and len(raw["gpu_ns"]) == (0 if label == "anysim-step" else 9),
            f"{path}: wrong dispatch mode",
        )
    elif label.startswith("mujoco"):
        require(
            raw["precision"] == 64 and raw["threads"] == min(n, workers),
            f"{path}: CPU thread or precision mismatch",
        )
        if eq["scene"] in CLOSED:
            require(
                ("OpenMP" in raw["policy_backend"]) == (label != "mujoco-numpy"),
                f"{path}: wrong feedback driver",
            )
    elif label.startswith("genesis"):
        require(
            raw["precision"] == 32
            and raw["backend"] == genesis_backend
            and raw["performance"] == label.startswith("genesis-perf")
            and raw["cartesian_check"] < 1e-4
            and raw["quat_check"] < 1e-5,
            f"{path}: Genesis backend or link frames differ",
        )
    elif label.startswith("mjwarp"):
        profile = {"mjwarp-default": "default", "mjwarp-inactive": "inactive"}.get(label, "matched")
        capacity = {
            "cart": (0, 1),
            "stabilize": (0, 1),
            "arm": (0, 0),
            "drop": (1, 3),
            "stack": (32, 96),
            "walker": (16, 48),
            "gait": (16, 48),
        }
        contacts, constraints = capacity[eq["scene"]]
        if profile == "inactive":
            require(eq["scene"] in ("cart", "stabilize"), "wrong limit control")
            constraints = 0
        require(
            raw["precision"] == 32
            and raw["backend"] == "cuda"
            and raw["profile"] == profile
            and raw["naconmax"] == n * contacts
            and raw["njmax"] == constraints
            and raw["determinism"] == (7 if eq["scene"] in ("stack", "walker", "gait") else 0)
            and raw["graph_intervals"] == 1
            and raw["imported_tolerance"] == float(np.float32(1e-6))
            and raw["tolerance"] == float(np.float32(1e-6 if label == "mjwarp-default" else 1e-8))
            and raw["ls_iterations"] == 20
            and raw["verified_worlds"] == n
            and raw["overflow"] == 0
            and raw["changed_worlds"] == raw["changed_positions"] == 0
            and max(raw["max_qpos_error"], raw["max_qvel_error"], raw["max_return_error"])
            == raw["max_replay_error"]
            and raw["solver"] == "mjSOL_NEWTON"
            and raw["cone"]
            == ("mjCONE_PYRAMIDAL" if eq["scene"] in ("cart", "arm", "stabilize") else "mjCONE_ELLIPTIC")
            and len(raw["endpoint_errors"]) == wall.size
            and min(raw["endpoint_errors"]) >= 0
            and max(raw["endpoint_errors"]) == raw["max_replay_error"],
            f"{path}: MJWarp execution or replay mismatch",
        )
    elif label == "mjx":
        require(
            raw["precision"] == 32 and raw["platform"] in ("gpu", "rocm") and "rocm" in raw["device"],
            f"{path}: MJX not on ROCm",
        )
        if eq["scene"] in LEGGED:
            require(
                raw.get("dynamic_probe")
                and raw["engine"] == "mjx-ordered"
                and raw["indexed_addition"] == "masked-sum-v1"
                and 0 <= raw["max_repeat_error"] < 1e-4
                and raw["checked_endpoints"] == wall.size
                and raw["vectorized_worlds"] == n,
                f"{path}: legged replay guard failed",
            )
    if eq["scene"] in CLOSED:
        require(
            raw["terminals"] == 0 and math.isfinite(raw["mean_return"]), f"{path}: early termination"
        )
    if not label.startswith("anysim"):
        require(
            (gpu_name in raw.get("kind", raw.get("device", ""))) or label.startswith("mujoco"),
            f"{path}: unexpected GPU",
        )
    else:
        require(gpu_name in raw["device"]["name"], f"{path}: unexpected GPU")
    poses = read_poses(path, eq, start)
    row = {
        "scene": eq["scene"],
        "worlds": n,
        "engine": label,
        "intervals": steps,
        "substeps": sub,
        "iterations": it,
        "measured_samples": wall.size,
        "median_steps_s": float(rate),
        "p10_steps_s": float(np.percentile(n * steps * 1e9 / wall, 10)),
        "p90_steps_s": float(np.percentile(n * steps * 1e9 / wall, 90)),
        "min_steps_s": float(n * steps * 1e9 / wall.max()),
        "max_steps_s": float(n * steps * 1e9 / wall.min()),
        "median_rollout_ms": float(np.median(wall) * 1e-6),
        "amortized_us_per_batch_step": float(np.median(wall) * 0.001 / steps),
        "max_replay_error": raw["max_replay_error"],
    }
    if raw.get("gpu_ns"):
        require(
            np.isfinite(raw["gpu_ns"]).all() and min(raw["gpu_ns"]) > 0,
            f"{path}: incomplete GPU timestamps",
        )
        row["median_gpu_ms"] = float(np.median(raw["gpu_ns"]) * 1e-6)
    if label.startswith("anysim"):
        row["arena_bytes"] = raw["arena"]
        if label != "anysim-step":
            row.update(schedule(raw["plan"], steps))
    if label == "mjx":
        row["vectorized_worlds"] = raw.get("vectorized_worlds", n)
        row["indexed_addition"] = raw.get("indexed_addition", "jax-default")
    if "mean_return" in raw:
        row.update(mean_return=raw["mean_return"], terminals=raw["terminals"])
    return raw, row, poses


def verify_platform(path, record, machine):
    """Keep a rerun on different software separate from this recorded experiment."""
    tag = record["engine"]
    required = {
        "kernel": machine["os"].split()[1],
        "python": machine["native"]["python"],
    }
    if tag.startswith("anysim"):
        for key in ("name", "driver", "api"):
            require(
                record["device"][key] == machine["vulkan"][key],
                f"{path}: different Vulkan device or driver",
            )
    elif tag.startswith("mujoco"):
        required.update({k: machine["native"][k] for k in ("version", "numpy")})
    elif tag == "genesis":
        required.update(
            {k: machine["genesis"][k] for k in ("version", "numpy", "torch", "device", "hip")}
        )
    elif tag == "mjwarp":
        required.update(
            {k: machine["mjwarp"][k] for k in ("version", "mujoco", "warp", "device", "numpy")}
        )
    elif tag in ("mjx", "mjx-ordered"):
        required.update(
            {
                k: machine["mjx_base"][k]
                for k in (
                    "version",
                    "numpy",
                    "jax",
                    "kind",
                    "xla_flags",
                    "hsa_override",
                )
            }
        )
    else:
        raise ValueError(f"{path}: unknown backend {tag}")
    for name, value in required.items():
        require(record.get(name) == value, f"{path}: different platform field {name}")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dashboard_template(machine):
    page = Path(__file__).with_name("dashboard.html.in").read_text()
    if "mjwarp" in machine:
        labels = {
            "MACHINE": "Parallel physics on a Tesla T4",
            "OTHER_PATH": "../dashboard.html",
            "OTHER_GPU": "Radeon RX 6600 XT",
            "MUJOCO_GPU": "MuJoCo Warp",
            "NOTES": "../results/run-notes.md",
            "SETUP": (
                "Google Colab · Tesla T4 · 15 GiB · NVIDIA 580.82.07 · Intel Xeon · 2 vCPUs · "
                "MuJoCo 4.2.0 · MuJoCo Warp 4.2.0 · Genesis 1.7.0 on CUDA."
            ),
        }
    else:
        labels = {
            "MACHINE": "Parallel physics on a Radeon RX 6600 XT",
            "OTHER_PATH": "colab/dashboard.html",
            "OTHER_GPU": "Colab · Tesla T4",
            "MUJOCO_GPU": "MuJoCo MJX",
            "NOTES": "results/run-notes.md",
            "SETUP": (
                "Radeon RX 6600 XT · 8 GiB · RADV Vulkan · i7-8700K · 6 cores · "
                "MuJoCo 4.2.0 · Genesis 1.7.0 · MJX/JAX on ROCm with a process-local gfx1030 override."
            ),
        }
    for key, value in labels.items():
        page = page.replace(f"__{key}__", value)
    return page


def verify(args, *, results=ROOT / "benchmarks/results", run_plan=plan, table_writer=None):
    raw = args.raw
    out = args.out
    machine = json.loads((results / "platform.json").read_text())
    criteria = {}
    if "mjwarp" in machine:
        criteria = dict(
            gpu_name=machine["vulkan"]["name"],
            genesis_backend="cuda",
            workers=machine["native"]["threads"],
        )
    samples = {}
    hashes = {}
    rows = []
    accuracy = []
    replay = {}
    curves = {}
    reference = {}
    refined = {}
    comparisons = []
    signatures = {}
    missing = []

    # Fingerprints check both on-disk descriptions and every byte of the input
    # for each batch size. Do not retain all large control tensors in RAM.
    def fingerprint_for(name, n):
        if (name, n) not in signatures:
            signatures[name, n] = fingerprint(name, n)
        return signatures[name, n]

    def register(path):
        for f in [path, path.with_suffix(".npz")]:
            relative = f.relative_to(raw).as_posix()
            hashes[relative] = sha(f.read_bytes())

    def found(path):
        if not path.exists() or not path.with_suffix(".npz").exists():
            missing.append(path.relative_to(raw).as_posix())
            return False
        return True

    for name in (() if "mjwarp" in machine else SCENES):
        eq, start, _ = fingerprint_for(name, 101)
        for r in (16, 64):
            path = raw / "refined" / str(r) / (name + ".json")
            if not found(path):
                continue
            meta = json.loads(path.read_text())
            require(
                all(
                    meta.get(k) == v
                    for k, v in dict(
                        eq,
                        version=machine["native"]["version"],
                        iterations=32,
                        tolerance=1.0e-11,
                        substeps=r,
                    ).items()
                ),
                f"{path}: mismatched fine reference",
            )
            refined[name, r] = read_poses(path, eq, start)
            register(path)
        if (name, 64) in refined and (name, 16) in refined:
            p, a = distances(refined[name, 16][1:], refined[name, 64][1:])
            comparisons.append(
                {"scene": name, "reference16_to_64_mm": rms(p), "reference16_to_64_deg": rms(a)}
            )
    # Cache only the 4096-world endpoint replays for the metrics. The first
    # 101 worlds cover every distinct command and initial-state combination.
    for root, label, name, n, sub, it in run_plan(raw, not args.no_performance):
        path = root / f"{name}-{n}.json"
        if not found(path):
            continue
        register(path)
        sample, row, poses = load_run(path, label, sub, it, fingerprint_for(name, n), **criteria)
        verify_platform(path, sample, machine)
        samples[path.relative_to(raw).as_posix()] = sample
        rows.append(row)
        if n != 4096:
            continue
        if name not in reference:
            cpu = raw / "data" / "mujoco" / f"{name}-{n}.json"
            if not cpu.exists():
                continue
            reference[name] = load_run(cpu, "mujoco", 4, 8, fingerprint_for(name, n), **criteria)[2]
        metrics, curve = summarize(name, poses, reference[name])
        # The main anySim group is the first 4,096-world row per scene.
        # Include its largest distance from the native reference for inspection.
        peak = (metrics["peak_world"], metrics["peak_interval"]) if label == "anysim" else None
        capture(replay, name, label, poses, peak)
        if label == "anysim" and (name, 64) in refined:
            capture(replay, name, "mujoco-64", refined[name, 64])
        if (name, 64) in refined:
            p, a = distances(poses[1:], refined[name, 64][1:])
            metrics.update(refined_position_rms_mm=rms(p), refined_angle_rms_deg=rms(a))
            curve["rms_fine_mm"] = np.sqrt(np.mean(p * p, axis=(1, 2))).tolist()
        if label in ABLATIONS or label.endswith("-repeat"):
            original = label.removesuffix("-repeat") if label.endswith("-repeat") else "anysim"
            parent = (
                raw / "performance" / "genesis"
                if original == "genesis-perf"
                else raw / "data" / original
            )
            baseline = parent / f"{name}-{n}.json"
            other = read_poses(baseline, *fingerprint_for(name, n)[:2])
            if label.endswith("-repeat"):
                p, a = distances(poses[1:], other[1:])
                metrics.update(
                    repeat_rms_mm=rms(p),
                    repeat_rms_deg=rms(a),
                    repeat_identical=bool(np.array_equal(poses, other)),
                )
            if original == "anysim":
                require(
                    np.array_equal(poses, other), f"{path}: matched scheduling variants changed poses"
                )
        accuracy.append(
            dict(
                scene=name,
                engine=label,
                substeps=sub,
                iterations=it,
                probe_worlds=poses.shape[1],
                **metrics,
            )
        )
        if label in (*PRIMARY, "genesis-perf", "anysim-step", "mjwarp"):
            curves.setdefault(name, {})[label] = curve
    if missing and not args.partial:
        raise RuntimeError(f"{len(missing)} missing result pairs, including {missing[:4]}")
    index = {(r["scene"], r["worlds"], r["engine"]): r for r in rows}
    require(len(index) == len(rows), "duplicate plan entries")
    for r in rows:
        base = index.get((r["scene"], r["worlds"], "anysim"))
        if base:
            r["anysim_over_engine"] = base["median_steps_s"] / r["median_steps_s"]
    for n in (*WORLD_COUNTS, 16384, 65536):
        returns = [r["mean_return"] for r in rows if r["scene"] == "stabilize" and r["worlds"] == n]
        if returns:
            require(max(returns) - min(returns) < 0.001, "closed-loop cart returns disagree")
    report = {
        "gpu": machine["vulkan"]["name"],
        "complete": not missing,
        "performance_included": not args.no_performance,
        "missing": missing,
        "throughput": rows,
        "accuracy": accuracy,
        "refinement": comparisons,
        "curves": curves,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "throughput.csv", rows)
    write_csv(out / "accuracy.csv", accuracy)
    if comparisons:
        write_csv(out / "refinement.csv", comparisons)
    for name, data in [("summary", report), ("samples", samples)]:
        (out / (name + ".json")).write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")
    (out / "SHA256SUMS").write_text(
        "".join(f"{digest}  {path}\n" for path, digest in sorted(hashes.items()))
    )
    page = dashboard_template(machine)
    encoded = json.dumps(report, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    target = out.parent if out.resolve() == results.resolve() else out
    viewer = Path(__file__).with_name("playback.js").read_text()
    (target / "dashboard.html").write_text(
        page.replace("__RESULTS__", encoded)
        .replace("__PLAYBACK_SCRIPT__", viewer)
        .replace("__PLAYBACK_DATA__", json.dumps(replay, separators=(",", ":")))
    )
    if not missing:
        if table_writer is None:
            from tables import generate as table_writer
        table_writer(report, out / "tables.md")
    print(
        f"Verified {len(rows)} groups, {len(rows) * 9} timed samples, {len(accuracy)} full-batch pose comparisons. Missing {len(missing)}."
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=ROOT / "build/comparison")
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks/results")
    p.add_argument("--partial", action="store_true", help="development only, identifies missing runs")
    p.add_argument(
        "--no-performance", action="store_true", help="omit optional Genesis optimization experiments"
    )
    verify(p.parse_args())


if __name__ == "__main__":
    main()
