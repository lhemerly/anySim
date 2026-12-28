"""Host-only integrity checks for the saved T4 experiment. Run from its comparison bundle."""

import json
import sys
import tempfile
from pathlib import Path
from unittest import TestCase, main

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from analyze import load_run  # noqa: E402
from report import HERE, ROOT, SCENES, WORLD_COUNTS, fingerprint, plan, verify_platform  # noqa: E402

RAW = ROOT / "build/comparison/colab"
MACHINE = json.loads((HERE / "results/platform.json").read_text())


class ColabTests(TestCase):
    def test_plan(self):
        rows = list(plan(RAW))
        self.assertEqual(len(rows), 65)
        self.assertEqual(len(set(rows)), len(rows))
        self.assertEqual(len({(x[0], x[2], x[3]) for x in rows}), len(rows))
        for scene in SCENES:
            for n in WORLD_COUNTS:
                labels = {
                    label for _, label, s, w, sub, it in rows if (scene, n, 4, 8) == (s, w, sub, it)
                }
                if n == 4096:
                    self.assertTrue({"anysim", "mjwarp", "mujoco", "genesis", "genesis-perf"} <= labels)
                else:
                    self.assertEqual(labels, {"anysim"})
        self.assertFalse(any("stock" in str(d) or "unordered" in str(d) for d, *_ in rows))

    def test_disallow_hardware_mixing(self):
        candidates = [
            ("anysim", "gait", "device", dict(MACHINE["vulkan"], driver=0)),
            ("genesis", "cart", "device", "AMD Radeon RX 6600 XT"),
            ("mjwarp", "stack", "warp", "0"),
            ("mujoco", "arm", "kernel", "different OS"),
        ]
        for engine, scene, key, value in candidates:
            path = RAW / "data" / engine / f"{scene}-4096.json"
            record = json.loads(path.read_text())
            verify_platform(path, record, MACHINE)
            with self.assertRaises(RuntimeError):
                verify_platform(path, dict(record, **{key: value}), MACHINE)

    def test_guard_timing_and_motion(self):
        def load(file, engine, scene):
            return load_run(
                file,
                engine,
                4,
                8,
                fingerprint(scene, 4096),
                gpu_name="Tesla T4",
                genesis_backend="cuda",
                workers=2,
            )

        for engine, scene, bad in [
            (
                "mjwarp",
                "stack",
                dict(
                    tolerance=float(np.float32(1e-6)),
                    determinism=0,
                    naconmax=32,
                    overflow=1,
                    verified_worlds=100,
                    profile="stock",
                    endpoint_errors=[0.0] * 8,
                    changed_positions=1,
                ),
            ),
            ("mjwarp", "cart", dict(njmax=0, intervals=1)),
            ("mujoco", "cart", dict(threads=6, dt=1 / 240)),
            ("genesis", "gait", dict(backend="cpu", terminals=1, performance=True)),
            ("anysim", "arm", dict(max_replay_error=0.0001, wall_ns=[1] * 8, stimulus_sha256="invalid")),
        ]:
            original = RAW / "data" / engine / f"{scene}-4096.json"
            raw, _, _ = load(original, engine, scene)
            with tempfile.TemporaryDirectory() as d:
                copy = Path(d) / engine / original.name
                copy.parent.mkdir()
                copy.with_suffix(".npz").write_bytes(original.with_suffix(".npz").read_bytes())
                for key, value in bad.items():
                    with self.subTest(engine=engine, key=key):
                        copy.write_text(json.dumps(dict(raw, **{key: value})))
                        with self.assertRaises(RuntimeError):
                            load(copy, engine, scene)


if __name__ == "__main__":
    main()
