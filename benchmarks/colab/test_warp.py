"""Check external Warp kernels against the feedback policies without requiring a CUDA driver."""

import unittest

import numpy as np
from warp_engine import (
    CAPACITY,
    Case,
    cart,
    configure,
    gait,
    gait_targets,
    open_loop,
    reward,
    wp,
)


class PolicyTest(unittest.TestCase):
    def setUp(self):
        wp.init()
        wp.set_device("cpu")
        self.rng = np.random.default_rng(41)
        self.n = 101

    def test_commands(self):
        for width in (1, 8):
            data = self.rng.uniform(-1, 1, (32, self.n, width)).astype(np.float32)
            clock = wp.zeros(self.n, dtype=int)
            ctrl = wp.zeros((self.n, width), dtype=float)
            observations = wp.array(data)
            for i in range(32):
                wp.launch(open_loop, self.n, inputs=[observations, clock, ctrl])
                np.testing.assert_array_equal(ctrl.numpy(), data[i])
            np.testing.assert_array_equal(clock.numpy(), 32)

    def test_mjcf_import(self):
        from types import SimpleNamespace

        for scene in CAPACITY:
            args = SimpleNamespace(probe=1, steps=128 if scene in ("gait", "stabilize") else 32)
            case = Case(scene, 1, args)
            for profile in ("matched", "unordered", "stock", "default"):
                model, imported = configure(case.model, scene, profile)
                self.assertEqual(imported, float(np.float32(1e-6)))
                self.assertEqual(
                    model.opt.tolerance.numpy()[0],
                    np.float32(1e-8) if profile in ("matched", "unordered") else imported,
                )
                deterministic = scene in ("stack", "walker", "gait") and profile in (
                    "matched",
                    "default",
                )
                self.assertEqual(int(model.opt.deterministic), 7 if deterministic else 0)
                self.assertEqual(int(model.opt.solver), int(case.model.opt.solver))
                self.assertEqual(int(model.opt.cone), int(case.model.opt.cone))
                self.assertEqual(model.opt.iterations, 8)
                self.assertEqual(model.opt.disableflags, case.model.opt.disableflags)

    def check_feedback(self, legged):
        nq, nv, nu = (15, 14, 8) if legged else (2, 2, 1)
        n = self.n
        ctrl = wp.zeros((n, nu), dtype=float)
        scores = wp.zeros(n, dtype=float)
        failed = wp.zeros(n, dtype=int)
        clock = wp.zeros(n, dtype=int)
        goals = gait_targets(128)
        table = wp.array(goals)
        expected = np.zeros(n)
        fall = np.zeros(n, dtype=bool)
        for t in range(len(goals)):
            q = self.rng.uniform(-0.2, 0.2, (n, nq)).astype(np.float32)
            v = self.rng.normal(size=(n, nv)).astype(np.float32)
            if legged:
                q[:, 2] += 0.56
                q[t % n, 2] = 0.27
                kp = np.array([24, 14] * 4)
                kd = np.array([0.5625, 0.15625] * 4)
                action = np.clip((kp * (goals[t] - q[:, 7:]) - kd * v[:, 6:]) / 8, -1, 1)
                wp.launch(gait, n, inputs=[wp.array(q), wp.array(v), table, clock, ctrl])
            else:
                q[t % n, t % 2] = -2.5 if t % 2 == 0 else 0.22
                action = np.tanh(0.35 * q[:, 0] + 4.6 * q[:, 1] + 1.25 * v[:, 0] + 2 * v[:, 1])[:, None]
                wp.launch(cart, n, inputs=[wp.array(q), wp.array(v), ctrl])
            np.testing.assert_allclose(ctrl.numpy(), action, rtol=1e-6, atol=4e-7)
            wp.launch(reward, n, inputs=[wp.array(q), wp.array(v), ctrl, scores, failed])
            effort = 0.001 * (action**2).sum(1)
            if legged:
                expected += 1 - v[:, 0] - (q[:, 2] - 0.56) ** 2 - q[:, 1] ** 2 - effort
                fall |= q[:, 2] < 0.28
            else:
                expected += 1 - (q**2).sum(1) - 0.01 * (v**2).sum(1) - effort
                fall |= (abs(q[:, 0]) > 2.4) | (abs(q[:, 1]) > np.pi / 15)
            np.testing.assert_allclose(scores.numpy(), expected, rtol=1e-6, atol=5e-5)
            np.testing.assert_array_equal(failed.numpy(), fall)

    def test_cart(self):
        self.check_feedback(False)

    def test_gait(self):
        self.check_feedback(True)


if __name__ == "__main__":
    unittest.main()
