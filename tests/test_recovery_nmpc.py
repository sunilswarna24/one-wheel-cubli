"""Unit tests for large-lean NMPC -> LQR recovery handoff."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.lqr_design import design, design_recovery
from one_wheel_cubli.params import DEFAULT
from one_wheel_cubli.plant import linearize, rk4_step
from one_wheel_cubli.recovery import HybridController, Mode, tip_norm


def _ic_from_tip_deg(tip_deg: float) -> np.ndarray:
    r = np.deg2rad(tip_deg)
    tx, ty = 0.6 * r, -0.4 * r
    n = np.hypot(tx, ty)
    return np.array([tx / n * r, ty / n * r, 0.0, 0.0, 0.0], dtype=float)


class TestRecoveryNMPC(unittest.TestCase):
    def test_reset_mode_depends_on_initial_tip(self):
        A, B = linearize(DEFAULT)
        K = design(A, B)["K"]
        ctrl = HybridController(K=K, K_warm=design_recovery(A, B))

        ctrl.reset(np.array([0.05, -0.03, 0.0, 0.0, 0.0]))
        self.assertEqual(ctrl.mode, Mode.BALANCE)

        ctrl.reset(_ic_from_tip_deg(28.0))
        self.assertEqual(ctrl.mode, Mode.RECOVER)

    def test_28deg_lqr_falls_but_nmpc_lqr_catches(self):
        A, B = linearize(DEFAULT)
        lqr_out = design(A, B)
        K = lqr_out["K"]
        P = lqr_out["P"]
        K_warm = design_recovery(A, B)
        dt = 0.001
        steps = int(6.0 / dt)

        # Baseline saturated LQR
        x_lqr = _ic_from_tip_deg(28.0)
        lqr_fell = False
        for _ in range(steps):
            u = float(np.clip((-K @ x_lqr).ravel()[0], -DEFAULT.u_max, DEFAULT.u_max))
            x_lqr = rk4_step(x_lqr, u, dt, DEFAULT)
            if tip_norm(x_lqr) > np.deg2rad(80.0):
                lqr_fell = True
                break
        self.assertTrue(lqr_fell)

        # Hybrid NMPC -> LQR
        x_hyb = _ic_from_tip_deg(28.0)
        ctrl = HybridController(K=K, K_warm=K_warm, P_term=P, safety=None)
        ctrl.reset(x_hyb)
        saw_balance = False
        hyb_fell = False
        for _ in range(steps):
            out = ctrl.command(x_hyb)
            if out["mode"] == Mode.BALANCE.value:
                saw_balance = True
            x_hyb = rk4_step(x_hyb, out["u"], dt, DEFAULT)
            if tip_norm(x_hyb) > np.deg2rad(80.0):
                hyb_fell = True
                break

        self.assertFalse(hyb_fell)
        self.assertTrue(saw_balance)
        self.assertLess(float(np.rad2deg(tip_norm(x_hyb))), 0.5)


if __name__ == "__main__":
    unittest.main()
