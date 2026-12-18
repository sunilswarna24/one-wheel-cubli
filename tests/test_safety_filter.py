"""Unit tests for the predict-next-step tip/wheel safety filter."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.cbf_qp import SafetyLimits, filter_torque, h_omega, h_tip
from one_wheel_cubli.lqr_design import design
from one_wheel_cubli.params import DEFAULT
from one_wheel_cubli.plant import linearize, rk4_step


class TestSafetyFilter(unittest.TestCase):
    def test_passthrough_inside_safe_fences(self):
        x = np.array([0.02, -0.01, 0.0, 0.0, 0.5])
        lim = SafetyLimits(tip_max_rad=np.deg2rad(18.0), omega_max=6.0)
        out = filter_torque(x, 0.35, DEFAULT, lim)
        self.assertEqual(out["mode"], "pass")
        self.assertTrue(out["feasible"])
        self.assertAlmostEqual(out["u"], 0.35, places=9)
        self.assertFalse(out["active"]["tip"])
        self.assertFalse(out["active"]["omega"])

    def test_wheel_fence_blocks_outbound_torque_at_boundary(self):
        lim = SafetyLimits(tip_max_rad=np.deg2rad(18.0), omega_max=6.0, dt=0.001)
        # Right at the +omega_max fence with positive requested torque
        x = np.array([0.0, 0.0, 0.0, 0.0, 5.999])
        out = filter_torque(x, 1.0, DEFAULT, lim)
        self.assertIn(out["mode"], ("project", "soft"))
        self.assertTrue(out["active"]["omega"])
        self.assertFalse(out["active"]["tip"])
        self.assertLessEqual(out["u"], 0.05)

    def test_closed_loop_wheel_fence_enforces_omega_cap_and_recovers(self):
        A, B = linearize(DEFAULT)
        K = design(A, B)["K"]
        lim = SafetyLimits(tip_max_rad=np.deg2rad(18.0), omega_max=6.0, dt=0.001)

        x = np.array([0.06, -0.04, 0.0, 0.0, 0.0], dtype=float)
        wpeak = 0.0
        n_mod = 0
        dt = 0.001
        for _ in range(int(4.0 / dt)):
            u_star = float((-K @ x).ravel()[0])
            out = filter_torque(x, u_star, DEFAULT, lim)
            u = out["u"]
            if abs(u - u_star) > 1e-9:
                n_mod += 1
            self.assertLessEqual(abs(u), DEFAULT.u_max + 1e-9)
            wpeak = max(wpeak, abs(float(x[4])))
            x = rk4_step(x, u, dt, DEFAULT)

        self.assertGreater(n_mod, 0)
        self.assertLessEqual(wpeak, lim.omega_max + 1e-3)
        self.assertGreater(h_tip(x, lim), 0.0)
        self.assertGreater(h_omega(x, lim), 0.0)
        self.assertLess(float(np.rad2deg(np.hypot(x[0], x[1]))), 0.5)


if __name__ == "__main__":
    unittest.main()
