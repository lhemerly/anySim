"""Independent arithmetic and cross-machine checks. Does not import the benchmark adapters."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

RAW = Path("build/comparison")
BENCH = Path("benchmarks")
PRIMARY = ("anysim", "mujoco", "genesis", "genesis-perf")
SCENES = ("cart", "arm", "drop", "stack", "walker", "stabilize", "gait")


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def trajectory(root, scene, engine):
    folder = "performance/genesis" if engine == "genesis-perf" else "data/" + engine
    if folder == "data/mjx" and scene in ("walker", "gait"):
        folder += "-ordered"
    with np.load(root / folder / f"{scene}-4096.npz", allow_pickle=False) as trace:
        return trace["poses"][1:].astype(np.float64)


def label(path, record):
    engine = record["engine"].removesuffix("-ordered")
    if record.get("performance"):
        engine += "-perf"
    if path.startswith(("repeat/", "replicate/")):
        engine += "-repeat"
    if path.startswith("sweep/"):
        engine += "-" + path.split("/")[1]
    if path.startswith("default/"):
        engine += "-default"
    if path.startswith("inactive/"):
        engine += "-inactive"
    return engine


def distance(a, b):
    require(a.shape == b.shape and a.shape[1] == 101, "different pose populations")
    squared = np.sum((a[..., :3] - b[..., :3]) ** 2, axis=-1)
    qa, qb = a[..., 3:], b[..., 3:]
    cos = np.sum(qa * qb, axis=-1) / (np.linalg.norm(qa, axis=-1) * np.linalg.norm(qb, axis=-1))
    radians = 2 * np.arccos(np.minimum(1, np.abs(cos)))
    return {
        "position_rms_mm": 1000 * math.sqrt(squared.sum() / squared.size),
        "position_max_mm": 1000 * math.sqrt(squared.max()),
        "angle_rms_deg": math.degrees(math.sqrt(np.mean(radians**2))),
    }


def inspect(root, results, optional):
    with (results / "throughput.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (results / "accuracy.csv").open() as stream:
        acc = list(csv.DictReader(stream))
    samples = json.loads((results / "samples.json").read_text())
    inputs, rates = {}, Counter()
    for path, raw in samples.items():
        require(raw == json.loads((root / path).read_text()), path)
        require(len(raw["wall_ns"]) == 9 and raw["warmup"] == 3, "sample count: " + path)
        intervals, worlds, scene = raw["intervals"], raw["worlds"], raw["scene"]
        require(
            intervals == (128 if scene in ("gait", "stabilize") else 32) and raw["dt"] == 1 / 60, path
        )
        if intervals == 128:
            require(raw["terminals"] == 0 and math.isfinite(raw["mean_return"]), path)
        ns = statistics.median(raw["wall_ns"])
        rate = worlds * intervals * 1e9 / ns
        require(math.isclose(raw["median_world_steps_s"], rate, rel_tol=1e-12), "rate: " + path)
        rates[scene, worlds, label(path, raw), rate] += 1
        signature = (raw["stimulus_sha256"], raw["scene_sha256"])
        require(inputs.setdefault((scene, worlds), signature) == signature, "mismatched inputs: " + path)
    csv_rates = Counter(
        (r["scene"], int(r["worlds"]), r["engine"], float(r["median_steps_s"])) for r in rows
    )
    require(csv_rates == rates, f"wrong timing table: {(rates - csv_rates).most_common(2)}")
    count = 0
    for row in acc:
        engine, scene = row["engine"], row["scene"]
        if engine not in (*PRIMARY, optional):
            continue
        calculated = distance(trajectory(root, scene, engine), trajectory(root, scene, "mujoco"))
        for key, value in calculated.items():
            require(
                math.isclose(value, float(row[key]), abs_tol=5e-6 if "deg" in key else 1e-10),
                f"{engine} {scene} {key}",
            )
        count += 1
    require(count == 35, "incomplete primary trajectories")
    print(
        f"{results}: independently reproduced {len(rows)} medians and {count} primary pose comparisons."
    )
    return inputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    amd = inspect(RAW, BENCH / "results", "mjx")
    cuda = inspect(RAW / "colab", BENCH / "colab/results", "mjwarp")
    expected = {(s, n) for s in SCENES for n in (1, 128, 1024, 4096)}
    require(expected <= amd.keys() and expected <= cuda.keys(), "missing shared inputs")
    require(all(amd[k] == cuda[k] for k in expected), "the machines used different fixtures or actions")
    for scene, n in expected:
        key = f"{scene}-{n}.json"
        plans = [
            json.loads((path / "data/anysim" / key).read_text())["plan"] for path in (RAW, RAW / "colab")
        ]
        require(plans[0] == plans[1], f"{key}: different anySim dispatch plans")
    result = []
    for scene in SCENES:
        for backend in PRIMARY:
            a = trajectory(RAW, scene, backend)
            b = trajectory(RAW / "colab", scene, backend)
            result.append(
                dict(scene=scene, engine=backend, identical=bool(np.array_equal(a, b)), **distance(a, b))
            )
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print("Both machines used identical scene and stimulus digests on all 28 shared workload sizes.")


if __name__ == "__main__":
    main()
