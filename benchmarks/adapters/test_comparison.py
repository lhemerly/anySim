"""Host-side checks for protocols and SI-unit trajectory metrics."""

import json
import math
import tempfile
from base64 import b64decode
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import mujoco as mj
import numpy as np
from analyze import (
    PRIMARY,
    SCENES,
    WORLD_COUNTS,
    fingerprint,
    load_run,
    plan,
    schedule,
    verify_platform,
)
from compare import Case, native_trace, save_pair
from models import CASES, DT, SUBSTEPS, cart_starts, gait_targets, stimuli
from native_feedback import measure as compiled_feedback
from playback import PROBES, capture
from quality import constraints, distances, summarize


def case(name, n):
    return Case(name, n, SimpleNamespace(steps=128 if name in ("stabilize", "gait") else 32, probe=101))


class TestInputs(TestCase):
    def test_scenes_match_and_start_at_zero_joint_error(self):
        for scene in [*CASES, "stabilize", "gait"]:
            c = case(scene, 101)
            q = constraints(scene, c.start_pose[None])
            self.assertLess(q.get("anchor_max_mm", 0), 1.0e-8)
            self.assertEqual(q.get("max_ground_overlap_mm", 0), 0)
            self.assertEqual(c.model.opt.timestep, DT / SUBSTEPS)

    def test_world_prefixes_and_period(self):
        for name in [*CASES, "stabilize", "gait"]:
            dz, controls = stimuli(name, 202, 128)
            self.assertTrue(np.array_equal(dz[:101], dz[101:]))
            self.assertTrue(np.array_equal(controls[:, :101], controls[:, 101:]))
            a, b = stimuli(name, 1, 128)
            self.assertTrue(np.array_equal(a, dz[:1]))
            self.assertTrue(np.array_equal(b, controls[:, :1]))
            if name in ("cart", "arm", "walker"):
                self.assertLessEqual(float(abs(controls).max()), 1.0)
        self.assertTrue(np.array_equal(cart_starts(202)[:101], cart_starts(202)[101:]))
        self.assertEqual(np.unique(cart_starts(101), axis=0).shape[0], 101)

    def test_gear_and_actuation(self):
        for scene in ("cart", "arm", "walker", "stabilize", "gait"):
            c = case(scene, 1)
            m = c.model
            d = mj.MjData(m)
            d.ctrl[:] = np.linspace(0.25, 0.75, m.nu)
            mj.mj_forward(m, d)
            np.testing.assert_allclose(
                d.qfrc_actuator[c.dofs], m.actuator_gear[:, 0] * d.ctrl, atol=1.0e-12
            )
            self.assertTrue(np.all(np.delete(d.qfrc_actuator, c.dofs) == 0))

    def test_contact_masks(self):
        for name in CASES:
            c = case(name, 1)
            spec = json.loads(c.scene.read_text())
            m = c.model
            for a in range(m.ngeom):
                for b in range(a + 1, m.ngeom):
                    ia, ib = m.geom_bodyid[[a, b]]
                    x, y = spec["bodies"][ia], spec["bodies"][ib]
                    allow = (x["group"] & y["mask"]) and (y["group"] & x["mask"])
                    native = (m.geom_contype[a] & m.geom_conaffinity[b]) or (
                        m.geom_contype[b] & m.geom_conaffinity[a]
                    )
                    self.assertEqual(bool(allow), bool(native))

    def test_diagonal_targets(self):
        u = gait_targets(128)
        self.assertTrue(np.array_equal(u[:, :2], u[:, 6:]))
        self.assertTrue(np.array_equal(u[:, 2:4], u[:, 4:6]))
        self.assertTrue(np.array_equal(u[32:96, :2], u[48:112, 2:4]))
        self.assertEqual(float(u[:, 1::2].min()), -0.5)
        self.assertTrue(np.all(u[0] == 0))

    def check_feedback(self, scene):
        # Re-evaluate the compiled benchmark controller through ordinary
        # step-by-step MuJoCo calls, including state indexing and scoring.
        args = SimpleNamespace(
            steps=128, probe=3, samples=1, warmup=1, threads=2, substeps=4, iterations=8, engine="mujoco"
        )
        c = Case(scene, 3, args)
        row, actual = compiled_feedback(c)
        expected = np.zeros((129, 3, c.model.nq))
        expected[0] = c.initial
        returns = []
        for i in range(3):
            d = mj.MjData(c.model)
            d.qpos[:] = c.initial[i]
            if c.feedback:
                d.qvel[:] = cart_starts(3)[i, 2:]
            total = 0.0
            for t in range(128):
                q, v = d.qpos, d.qvel
                if c.feedback:
                    d.ctrl[0] = math.tanh(0.35 * q[0] + 4.6 * q[1] + 1.25 * v[0] + 2 * v[1])
                else:
                    kp = np.tile([24.0, 14.0], 4)
                    kd = np.tile([0.5625, 0.15625], 4)
                    d.ctrl[:] = np.clip((kp * (c.controls[t, i] - q[7:]) - kd * v[6:]) / 8, -1, 1)
                mj.mj_step(c.model, d, nstep=4)
                expected[t + 1, i] = q
                cost = 0.001 * (d.ctrl @ d.ctrl)
                if c.feedback:
                    total += 1 - q @ q - 0.01 * (v @ v) - cost
                else:
                    total += 1 - v[0] - (q[2] - 0.56) ** 2 - q[1] ** 2 - cost
            returns.append(total)
        np.testing.assert_allclose(actual, c.cartesian(expected), rtol=0, atol=1e-10)
        self.assertAlmostEqual(row["mean_return"], np.mean(returns), places=9)

    def test_native_cart_controller(self):
        self.check_feedback("stabilize")

    def test_native_leg_controller(self):
        self.check_feedback("gait")


class TestMetrics(TestCase):
    def test_dispatch_and_workgroup_limits(self):
        config = dict(
            worlds=4096,
            worlds_per_group=7,
            group_size=128,
            groups=586,
            cache_stride=0,
            ccd_events=0,
            substeps=4,
            iterations=8,
            work_limit=2**28,
            fusion=16,
        )
        result = schedule(config, 128)
        self.assertEqual(result["computed_dispatches"], 8)
        self.assertEqual(result["max_steps_per_dispatch"], 16)
        self.assertEqual(schedule(dict(config, fusion=1), 128)["computed_dispatches"], 128)
        # Force a split across both the step and group dimensions.
        small = dict(config, work_limit=4 * 8 * 18 * 7 * 300)
        self.assertEqual(schedule(small, 128)["computed_dispatches"], 256)
        with self.assertRaises(RuntimeError):
            schedule(dict(config, groups=585), 128)

    def test_platform_guard_rejects_driver_changes(self):
        machine = {
            "os": "Linux test x86_64",
            "native": {"python": "3.12"},
            "vulkan": {"name": "test device", "driver": 1, "api": 2},
        }
        record = dict(engine="anysim", python="3.12", kernel="test", device=machine["vulkan"].copy())
        verify_platform("test", record, machine)
        record["device"]["driver"] += 1
        with self.assertRaises(RuntimeError):
            verify_platform("test", record, machine)

    def test_replacing_archived_hardlink_keeps_peer_unchanged(self):
        with tempfile.TemporaryDirectory() as parent:
            dest = Path(parent) / "result.json"
            save_pair(dest, {"version": 1}, np.arange(10))
            linked = dest.with_name("linked.npz")
            linked.hardlink_to(dest.with_suffix(".npz"))
            save_pair(dest, {"version": 2}, np.arange(3))
            with np.load(linked) as old, np.load(dest.with_suffix(".npz")) as new:
                np.testing.assert_array_equal(old["poses"], np.arange(10))
                np.testing.assert_array_equal(new["poses"], np.arange(3))
            self.assertEqual(json.loads(dest.read_text())["version"], 2)

    def test_full_comparison_matrix(self):
        jobs = list(plan(Path(".")))
        keys = {(scene, n, label) for _, label, scene, n, _, _ in jobs}
        self.assertEqual(len(jobs), len(keys))
        for scene in SCENES:
            for n in WORLD_COUNTS:
                for engine in (*PRIMARY, "genesis-perf"):
                    self.assertIn((scene, n, engine), keys)
        for root, engine, scene, n, sub, it in jobs:
            if engine in PRIMARY or engine == "genesis-perf":
                self.assertEqual((sub, it), (4, 8))
            if engine == "mjx":
                self.assertEqual(root.name == "mjx-ordered", scene in ("walker", "gait"))

    def test_offline_replay_contains_actual_probe_frames(self):
        for name in [*CASES, "stabilize", "gait"]:
            c = case(name, 101)
            poses = np.stack((c.start_pose.copy(), c.start_pose.copy()))
            poses[1, ..., 0] += np.arange(101)[:, None] * 0.01
            out = {}
            capture(out, name, "anysim", poses)
            self.assertEqual(out[name]["frames"], 2)
            self.assertEqual(len(out[name]["bodies"]), c.model.nbody - 1)
            saved = np.frombuffer(b64decode(out[name]["runs"]["anysim"]), dtype="<f4")
            expected = poses[:, PROBES].transpose(1, 0, 2, 3).astype("<f4")
            np.testing.assert_array_equal(saved.reshape(expected.shape), expected)
            with self.assertRaises(ValueError):
                capture(out, name, "mujoco", poses[:, :100])

    def test_quaternion_sign_and_rotation(self):
        p = np.array([[[[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]]])
        q = p.copy()
        q[..., 3:] *= -1
        self.assertEqual(float(distances(p, q)[1].item()), 0.0)
        q[..., 3:] = [2**-0.5, 2**-0.5, 0.0, 0.0]
        q[..., 0] = 0.002
        x, a = distances(q, p)
        self.assertAlmostEqual(float(x.item()), 2.0)
        self.assertAlmostEqual(float(a.item()), 90.0)

    def test_freefall_matches_discrete_euler(self):
        c = case("drop", 4)
        x = native_trace(c)
        h = DT / SUBSTEPS
        t = 15 * DT
        self.assertTrue(
            np.allclose(x[15, :, 0, 2] - x[0, :, 0, 2], -0.5 * 9.81 * t * (t + h), atol=1.0e-11, rtol=0)
        )
        m, _ = summarize("drop", x, x)
        self.assertAlmostEqual(m["freefall_250ms_rms_mm"], 0.5 * 9.81 * t * h * 1000)
        self.assertEqual(m["position_rms_mm"], 0)
        self.assertGreater(m["max_ground_overlap_mm"], 0)

    def test_slider_and_constraint_residuals(self):
        c = case("cart", 2)
        p = c.start_pose.copy()
        p[..., 0] += 0.45
        self.assertEqual(constraints("cart", p[None])["anchor_max_mm"], 0.0)
        p[:, 1, 1] += 0.003
        self.assertAlmostEqual(constraints("cart", p[None])["anchor_max_mm"], 3.0)

    def test_tampered_input_and_timing_are_rejected(self):
        sig = fingerprint("cart", 1)
        eq, start, nu = sig
        with tempfile.TemporaryDirectory() as d:
            parent = Path(d) / "mujoco"
            parent.mkdir()
            path = parent / "cart-1.json"
            row = dict(
                eq,
                probe_worlds=1,
                dynamic_bodies=2,
                active_controls=nu,
                substeps=4,
                iteration_limit=8,
                warmup=3,
                engine="mujoco",
                max_initial_error=0.0,
                max_replay_error=0.0,
                wall_ns=[1000000] * 9,
                median_world_steps_s=32000.0,
                precision=64,
                threads=1,
            )
            np.savez(path.with_suffix(".npz"), poses=np.repeat(start[None], 33, 0))
            path.write_text(json.dumps(row))
            self.assertEqual(load_run(path, "mujoco", 4, 8, sig)[1]["median_steps_s"], 32000.0)
            for key, value in [
                ("wall_ns", [1] * 8),
                ("stimulus_sha256", "bad"),
                ("substeps", 3),
                ("scene_sha256", "bad"),
                ("median_world_steps_s", 64000.0),
                ("max_replay_error", 0.1),
            ]:
                path.write_text(json.dumps(dict(row, **{key: value})))
                with self.assertRaises(RuntimeError):
                    load_run(path, "mujoco", 4, 8, sig)
