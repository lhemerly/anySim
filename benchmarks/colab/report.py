"""Recompute the independent NVIDIA run with the common input, timing and pose checks."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adapters"))
from analyze import (  # noqa: E402
    SCENES,
    WORLD_COUNTS,
    fingerprint,
    read_poses,
    sha,
    verify,
    verify_platform,
    write_csv,
)
from compare import require  # noqa: E402
from models import ROOT  # noqa: E402
from quality import summarize  # noqa: E402
from tables import TITLES, f, table  # noqa: E402

LABELS = {
    "anysim": "anySim",
    "mujoco": "MuJoCo CPU",
    "mjwarp": "MuJoCo Warp",
    "genesis": "Genesis",
    "genesis-perf": "Genesis perf.",
}


def plan(raw, performance=True):
    require(performance, "The NVIDIA comparison requires both Genesis modes")
    for name in SCENES:
        for n in WORLD_COUNTS:
            for label in (LABELS if n == 4096 else ("anysim",)):
                folder = "performance/genesis" if label == "genesis-perf" else f"data/{label}"
                yield raw / folder, label, name, n, 4, 8
        yield raw / "default/mjwarp", "mjwarp-default", name, 4096, 4, 8
        if name in ("cart", "stabilize"):
            yield raw / "inactive/mjwarp", "mjwarp-inactive", name, 4096, 4, 8


def generate(report, path):
    by_key = {(r["scene"], r["worlds"], r["engine"]): r for r in report["throughput"]}
    checks = {(q["scene"], q["engine"]): q for q in report["accuracy"]}
    out = [
        "# Colab measurements on one Tesla T4",
        "",
        "[Summary](../REPORT.md) · [Dashboard](../dashboard.html) · [Methods](../README.md) · [Raw timings](samples.json)",
        "",
        "Each cell reports median world-steps per second. The last two scenes include on-device or native feedback, reward and terminal checks. All seven run at 60 Hz with four substeps and an iteration limit of eight.",
        "",
    ]

    def rate(name, n, label):
        return by_key[name, n, label]["median_steps_s"]

    count = 4096
    out.extend(["## Matched comparison at 4,096 worlds", ""])
    rows = []
    for scene in SCENES:
        values = [rate(scene, count, e) for e in LABELS]
        peer = max(values[1:])
        fastest = list(LABELS.values())[values.index(peer, 1)]
        rows.append(
            [TITLES[scene], *[f"{v:,.0f}" for v in values], fastest, f"{values[0] / peer:.2f}×"]
        )
    table(out, ["Scene", *LABELS.values(), "Fastest peer", "anySim ÷ peer"], rows)

    out.extend([
        "## anySim batch sizes",
        "",
        "Only anySim was measured at the three smaller sizes on this GPU. Peer comparisons use 4,096 worlds.",
        "",
    ])
    rows = [[TITLES[scene], *[f"{rate(scene, n, 'anysim'):,.0f}" for n in WORLD_COUNTS]] for scene in SCENES]
    table(out, ["Scene", *[f"{n:,}" for n in WORLD_COUNTS]], rows)

    out.extend(
        [
            "## MuJoCo Warp import settings",
            "",
            "The MJCF requests a Newton tolerance of 1e−8. MuJoCo Warp raises this to 1e−6 on import. "
            "The matched results restore 1e−8 before graph capture. This separate check uses the default 1e−6. "
            "Both use an eight-iteration limit. The RMS column uses native MuJoCo as the reference.",
            "",
        ]
    )
    rows = []
    for scene in SCENES:
        primary = rate(scene, 4096, "mjwarp")
        default = rate(scene, 4096, "mjwarp-default")
        rows.append(
            [
                TITLES[scene],
                f"{primary:,.0f}",
                f"{default:,.0f}",
                f"{default / primary:.2f}×",
                f(checks[scene, "mjwarp-default"]["position_rms_mm"]),
            ]
        )
    table(out, ["Scene", "Steps/s 1e−8", "Steps/s 1e−6", "Default ÷ matched", "Default RMS mm"], rows)
    out.extend(
        [
            "## Cart slider limit capacity",
            "",
            "Both cart scenes include slider limits at ±100 m and allocate one constraint row for the stops. "
            "An extra control uses zero rows for this inactive limit. Both profiles use the same 1e−8 tolerance. "
            "Only the one-row allocation enters the main comparison.",
            "",
        ]
    )
    rows = []
    for scene in ("cart", "stabilize"):
        full = rate(scene, 4096, "mjwarp")
        omitted = rate(scene, 4096, "mjwarp-inactive")
        rows.append([TITLES[scene], f"{full:,.0f}", f"{omitted:,.0f}", f"{omitted / full:.2f}×"])
    table(out, ["Scene", "Steps/s one row", "Steps/s zero rows", "Zero ÷ one"], rows)
    out.extend(
        [
            "## Motion at 4,096 worlds",
            "",
            "Position differences in mm against native MuJoCo with four substeps. Rotation RMS in degrees. All 101 distinct input patterns are included.",
            "",
        ]
    )
    for scene in SCENES:
        out.extend(["### " + TITLES[scene], ""])
        rows = []
        for label, title in LABELS.items():
            q = checks[scene, label]
            r = by_key[scene, 4096, label]
            rows.append(
                [
                    title,
                    f"{r['median_steps_s']:,.0f}",
                    f(q["position_rms_mm"]),
                    f(q["position_max_mm"]),
                    f(q["angle_rms_deg"]),
                    f(q.get("anchor_max_mm")),
                    f(q.get("max_ground_overlap_mm")),
                    f(r.get("mean_return")),
                ]
            )
        table(
            out,
            [
                "Backend",
                "Steps/s",
                "RMS 4",
                "Peak 4",
                "Angle",
                "Peak joint gap",
                "Peak overlap",
                "Mean return",
            ],
            rows,
        )
    path.write_text("\n".join(out).rstrip() + "\n")


def verify_diagnostics(raw, out):
    """Keep trials with default unordered atomics separate, even if they replay exactly."""
    machine = json.loads((HERE / "results/platform.json").read_text())
    hashes = {}
    samples = {}
    lines = [
        "# MuJoCo Warp with the default execution order",
        "",
        "The main runs enable the engine’s determinism flags for the three scenes with multiple simultaneous contacts. Here the flags are off. The tolerance stays at 1e−8. These diagnostic trials are excluded from the main ratios.",
        "",
        "Counts use all 4,096 worlds. A world is counted once when any of nine timed endpoints differs from the replay by at least 1e−4 in any component. Coordinates include angles, translations and quaternion entries. The full state adds velocities and accumulated reward. The RMS column compares one 101-world pose replay to native MuJoCo in millimeters.",
        "",
    ]
    rows = []
    flat = []
    for scene in ("stack", "walker", "gait"):
        eq, start, _ = fingerprint(scene, 4096)
        reference = read_poses(raw / "data/mujoco" / (scene + "-4096.json"), eq, start)
        profile, tolerance = "unordered", 1e-8
        path = raw / "diagnostics" / profile / "mjwarp" / (scene + "-4096.json")
        sample = json.loads(path.read_text())
        verify_platform(path, sample, machine)
        for k, v in dict(
            eq,
            probe_worlds=101,
            profile=profile,
            engine="mjwarp",
            determinism=0,
            substeps=4,
            iteration_limit=8,
            ls_iterations=20,
            precision=32,
            backend="cuda",
            imported_tolerance=float(np.float32(1e-6)),
            tolerance=float(np.float32(tolerance)),
            graph_intervals=1,
            solver="mjSOL_NEWTON",
            cone="mjCONE_ELLIPTIC",
            diagnostic=True,
            warmup=3,
            overflow=0,
            verified_worlds=4096,
        ).items():
            require(sample[k] == v, f"{path}: {k} mismatch")
        wall = np.asarray(sample["wall_ns"])
        require(
            wall.shape == (9,) and np.all(np.isfinite(wall)) and min(wall) > 0, "diagnostic times"
        )
        rate = 4096 * eq["intervals"] * 1e9 / float(np.median(wall))
        require(math.isclose(rate, sample["median_world_steps_s"], rel_tol=1e-12), "diagnostic rate")
        errs = sample["endpoint_errors"]
        peak = sample["max_replay_error"]
        parts = [sample[k] for k in ("max_qpos_error", "max_qvel_error", "max_return_error")]
        require(
            len(errs) == 9
            and np.isfinite(errs + parts).all()
            and min(errs + parts) >= 0
            and peak == max(errs) == max(parts),
            "invalid diagnostic errors",
        )
        moved, changed = sample["changed_positions"], sample["changed_worlds"]
        require(
            0 <= moved <= changed <= 4096
            and (changed > 0) == (peak >= 1e-4)
            and (moved > 0) == (parts[0] >= 1e-4),
            "diagnostic counts",
        )
        if scene == "gait":
            require(
                sample["terminals"] == 0 and math.isfinite(sample["mean_return"]), "gait termination"
            )
        poses = read_poses(path, eq, start)
        metrics, _ = summarize(scene, poses, reference)
        rms = metrics["position_rms_mm"]
        for member in (path, path.with_suffix(".npz")):
            hashes[member.relative_to(raw).as_posix()] = sha(member.read_bytes())
        relative = path.relative_to(raw).as_posix()
        samples[relative] = sample
        flat.append(
            dict(
                scene=scene,
                profile=profile,
                tolerance=tolerance,
                median_steps_s=rate,
                changed_positions=moved,
                changed_worlds=changed,
                max_qpos_error=parts[0],
                max_qvel_error=parts[1],
                max_return_error=parts[2],
                position_rms_mm=rms,
            )
        )
        rows.append(
            [
                TITLES[scene],
                f"{tolerance:.0e}",
                f"{rate:,.0f}",
                f"{moved:,}",
                f"{changed:,}",
                *[f(v) for v in parts],
                f(rms),
            ]
        )
    table(
        lines,
        [
            "Scene",
            "Tolerance",
            "Steps/s",
            "Positions",
            "Full state",
            "Peak coord.",
            "Peak vel.",
            "Peak score",
            "RMS mm",
        ],
        rows,
    )
    lines.extend(
        [
            "[Samples](diagnostic-samples.json) · [CSV](diagnostics.csv) · [Matched comparison](../REPORT.md)",
            "",
        ]
    )
    write_csv(out / "diagnostics.csv", flat)
    (out / "diagnostics.md").write_text("\n".join(lines))
    (out / "diagnostic-samples.json").write_text(json.dumps(samples, allow_nan=False, indent=1) + "\n")
    (out / "DIAGNOSTIC-SHA256SUMS").write_text(
        "".join(f"{d}  {name}\n" for name, d in sorted(hashes.items()))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=ROOT / "build/comparison/colab")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--partial", action="store_true", help="Diagnostic runs only")
    parser.set_defaults(no_performance=False)
    args = parser.parse_args()
    verify(args, results=HERE / "results", run_plan=plan, table_writer=generate)
    if not args.partial:
        verify_diagnostics(args.raw, args.out)


if __name__ == "__main__":
    main()
