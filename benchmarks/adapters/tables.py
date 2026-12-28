"""Readable full tables, generated exclusively from the verified raw runs."""

from pathlib import Path

TITLES = {
    "cart": "Cart-pole",
    "arm": "Two-link arm",
    "drop": "Sphere drop",
    "stack": "Five-box stack",
    "walker": "Quadruped",
    "stabilize": "Cart balance",
    "gait": "Feedback gait",
}
LABELS = {
    "anysim": "anySim",
    "mujoco": "MuJoCo CPU",
    "mjx": "MJX GPU†",
    "genesis": "Genesis GPU",
    "genesis-perf": "Genesis perf.",
}
BACKENDS = list(LABELS)


def f(x):
    if x is None:
        return "—"
    if x == 0:
        return "0"
    if abs(x) < 0.001:
        return f"{x:.3g}"
    return f"{x:,.3f}"


def table(out, cols, body):
    out.extend(["| " + " | ".join(cols) + " |", "|---|" + "---:|" * (len(cols) - 1)])
    for items in body:
        if len(items) != len(cols):
            raise ValueError("mismatched table dimensions")
        out.append("| " + " | ".join(map(str, items)) + " |")
    out.append("")


def generate(report, path: Path):
    rates = {(r["scene"], r["worlds"], r["engine"]): r for r in report["throughput"]}
    acc = {(r["scene"], r["engine"]): r for r in report["accuracy"]}

    def r(c, e, n=4096):
        return rates.get((c, n, e), {}).get("median_steps_s")

    def nfmt(value):
        return "—" if value is None else f"{value:,.0f}"

    def speed(c, e, n=4096):
        return nfmt(r(c, e, n))

    def a(c, e, item):
        return f(acc.get((c, e), {}).get(item))

    def advantage(c):
        alternative = max(r(c, e) or 0 for e in BACKENDS[1:])
        return f"{r(c, 'anysim') / alternative:.2f}×"

    def first(c, e):
        return next(
            (
                str(n)
                for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096)
                if r(c, e, n) and r(c, "mujoco", n) and r(c, e, n) > r(c, "mujoco", n)
            ),
            "—",
        )

    out = [
        "# Verified results",
        "",
        f"All {len(rates):,} timing groups passed verification. Each group has nine timed rollouts after three warmups. Rates are world-steps per second, rounded to the nearest whole step. Each step lasts 1/60 s. Unless marked otherwise, each control interval includes four physics substeps and a limit of eight solver iterations.",
        "",
        "See the [interpretation](../REPORT.md), [protocol](../README.md), [dashboard](../dashboard.html) and [raw durations](samples.json). Entries marked — were inapplicable or unmeasured.",
        "",
        "† For the two quadruped tasks, the MJX GPU column uses an [alternative JAX reduction](../README.md#mjx-on-the-quadruped) for repeatability on ROCm. The [stock compiler diagnostics](run-notes.md) are separate. The other five tasks use the default indexed additions.",
        "",
        "## Matched throughput at 4,096 worlds",
        "",
        "The last column divides anySim throughput by the fastest other backend measured in that row.",
        "",
    ]
    table(
        out,
        ["Scene", *LABELS.values(), "Ratio"],
        [[TITLES[c], *[speed(c, e) for e in BACKENDS], advantage(c)] for c in TITLES],
    )
    out.extend(
        [
            "## Scaling for each scene",
            "",
            "A host step includes a completion fence at every interval. The normal anySim path waits after a full rollout. Host steps were measured for open-loop cases only.",
            "",
        ]
    )
    for c, title in TITLES.items():
        out.extend([f"### {title}", ""])
        worlds = sorted({n for case, n, _ in rates if case == c})
        cols = BACKENDS + ([] if c in ("gait", "stabilize") else ["anysim-step"])
        table(
            out,
            ["Worlds", *[LABELS.get(e, "anySim host step") for e in cols]],
            [[f"{n:,}", *[speed(c, e, n) for e in cols]] for n in worlds],
        )
    out.extend(
        [
            "## Small batches",
            "",
            "First measured world count where anySim exceeded native MuJoCo. The exact crossover may lie between samples.",
            "",
        ]
    )
    table(
        out,
        [
            "Scene",
            "Single-world anySim",
            "Single-world CPU",
            "First lead, fused",
            "First lead, host step",
        ],
        [
            [
                TITLES[c],
                speed(c, "anysim", 1),
                speed(c, "mujoco", 1),
                first(c, "anysim"),
                first(c, "anysim-step") if c not in ("gait", "stabilize") else "—",
            ]
            for c in TITLES
        ],
    )
    out.extend(
        [
            "## Scheduling at 4,096 worlds",
            "",
            "The verifier requires identical sampled poses across every measured scheduling variant. The host step uses externally supplied commands and applies only to the five open-loop workloads.",
            "",
        ]
    )
    table(
        out,
        ["Scene", "Full rollout", "One dispatch per interval", "Host step", "Compact memory"],
        [
            [TITLES[c], *[speed(c, e) for e in ["anysim", "anysim-f1", "anysim-step", "anysim-compact"]]]
            for c in TITLES
        ],
    )
    out.extend(
        [
            "## Parallel work in anySim",
            "",
            "Primary 4,096-world runs only. The [batch scheduler](../../src/batch.blood) packs several worlds into a workgroup. Dispatch counts are reconstructed from the recorded grid size, fusion limit, interval count and work budget. Several dispatches can share a final host fence. Device times use Vulkan timestamps. The arena measures allocated simulation buffers and excludes the runtime and driver.",
            "",
        ]
    )
    table(
        out,
        [
            "Scene",
            "Threads per group",
            "Worlds per group",
            "Groups",
            "Steps per dispatch",
            "Dispatches",
            "Arena MiB",
            "GPU ms",
            "Wall ms",
        ],
        [
            [
                TITLES[c],
                x["workgroup_size"],
                x["worlds_per_group"],
                x["workgroups"],
                x["max_steps_per_dispatch"],
                x["computed_dispatches"],
                f(x["arena_bytes"] / 2**20),
                f(x["median_gpu_ms"]),
                f(x["median_rollout_ms"]),
            ]
            for c in TITLES
            for x in (rates[c, 4096, "anysim"],)
        ],
    )
    out.extend(
        [
            "## Repeatability at 4,096 worlds",
            "",
            "Each median comes from a separate nine-sample run. The main comparison uses the first run. The last two columns compare the sampled poses between runs of the same engine. The additional MJX experiments have their own [diagnostic records](run-notes.md).",
            "",
        ]
    )
    table(
        out,
        [
            "Scene and backend",
            "First median",
            "Second median",
            "Relative change",
            "Identical poses",
            "RMS mm",
        ],
        [
            [
                TITLES[c] + " · " + LABELS[e],
                speed(c, e),
                speed(c, e + "-repeat"),
                f"{r(c, e + '-repeat') / r(c, e) - 1:+.1%}",
                "yes" if acc[c, e + "-repeat"]["repeat_identical"] else "no",
                a(c, e + "-repeat", "repeat_rms_mm"),
            ]
            for c in TITLES
            for e in BACKENDS
            if r(c, e + "-repeat") is not None
        ],
    )
    out.extend(
        [
            "## Feedback at 4,096 worlds",
            "",
            "Returns sum 128 post-integration rewards, averaged across all 4,096 worlds. Movement is the mean across the 101 distinct trajectory probes. Forward is negative x.",
            "",
        ]
    )
    data = []
    for e in [*BACKENDS, "mujoco-numpy"]:
        for c in ("stabilize", "gait"):
            row = rates.get((c, 4096, e))
            if not row:
                continue
            x = acc[c, e].get("mean_end_x_m")
            data.append(
                [
                    TITLES[c] + " · " + LABELS.get(e, "MuJoCo NumPy"),
                    speed(c, e),
                    f"{row['mean_return']:.6f}",
                    row["terminals"],
                    f(None if x is None else -100 * x),
                    a(c, e, "min_base_z_m"),
                ]
            )
    table(
        out,
        ["Scene and backend", "Steps/s", "Mean return", "Terminations", "Travel cm", "Min height m"],
        data,
    )
    out.extend(
        [
            "## Motion differences at 4,096 worlds",
            "",
            "The position and angle differences use native MuJoCo at four substeps. Each frame contributes one sample per moving body and world. Peak ground overlap is sampled at the end of a control interval. The joint gap excludes travel along a slider axis.",
            "",
        ]
    )
    for c, title in TITLES.items():
        out.extend([f"### {title} motion", ""])
        keys = [
            "position_rms_mm",
            "position_p95_mm",
            "position_max_mm",
            "angle_rms_deg",
            "anchor_max_mm",
            "max_ground_overlap_mm",
        ]
        table(
            out,
            ["Backend", "RMS mm", "p95 mm", "Peak mm", "RMS °", "Joint gap mm", "Ground overlap mm"],
            [[LABELS[e], *[a(c, e, k) for k in keys]] for e in BACKENDS if (c, e) in acc],
        )
    out.extend(
        [
            "## Timestep refinement",
            "",
            "Position RMS in mm against native MuJoCo with 64 substeps per control interval. The last column shows how far the 16-substep native trajectory differs from this reference. All other columns refer to the original four-substep results.",
            "",
        ]
    )
    refine = {m["scene"]: m for m in report["refinement"]}
    table(
        out,
        ["Scene", *LABELS.values(), "Native 16 vs 64"],
        [
            [
                TITLES[c],
                *[a(c, e, "refined_position_rms_mm") for e in BACKENDS],
                f(refine[c]["reference16_to_64_mm"]),
            ]
            for c in TITLES
        ],
    )
    out.extend(
        [
            "## anySim solver budgets",
            "",
            "These additional trials vary substeps and solver sweeps with identical initial conditions and 60 Hz controls. They are separate from the matched comparison. The two RMS columns compare body positions with the four-substep and 64-substep MuJoCo references.",
            "",
        ]
    )
    for c, title in TITLES.items():
        if c == "stabilize":
            continue
        out.extend([f"### {title} budgets", ""])
        data = []
        for s, i in [
            (4, 4),
            (4, 8),
            (4, 16),
            (4, 32),
            (8, 8),
            (8, 16),
            (8, 32),
            (16, 8),
            (16, 16),
            (16, 32),
        ]:
            e = "anysim" if (s, i) == (4, 8) else f"anysim-{s}-{i}"
            data.append(
                [
                    f"{s} × {i}",
                    speed(c, e),
                    *[
                        a(c, e, k)
                        for k in [
                            "position_rms_mm",
                            "refined_position_rms_mm",
                            "angle_rms_deg",
                            "anchor_max_mm",
                            "max_ground_overlap_mm",
                        ]
                    ],
                ]
            )
        table(
            out,
            [
                "Substeps × sweeps",
                "Steps/s",
                "RMS vs 4 mm",
                "RMS vs 64 mm",
                "RMS °",
                "Joint gap mm",
                "Ground overlap mm",
            ],
            data,
        )
    path.write_text("\n".join(out).rstrip() + "\n")
