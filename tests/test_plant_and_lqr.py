"""Unit tests for the analytical tip-wheel plant and LQR design (no MuJoCo)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.controllability_analysis import plant_with_ratio
from one_wheel_cubli.lqr_design import controllability_rank, design
from one_wheel_cubli.params import DEFAULT
from one_wheel_cubli.plant import dynamics, linearize
from one_wheel_cubli.simulate import rollout


class TestPlantAndLQR(unittest.TestCase):
    def test_linearization_matches_finite_difference_jacobian(self):
        A, B = linearize(DEFAULT)
        eps = 1e-6
        x0 = np.zeros(5)

        A_fd = np.zeros_like(A)
        for j in range(5):
            dx = np.zeros(5)
            dx[j] = eps
            A_fd[:, j] = (dynamics(x0 + dx, 0.0, DEFAULT) - dynamics(x0 - dx, 0.0, DEFAULT)) / (
                2.0 * eps
            )

        B_fd = ((dynamics(x0, eps, DEFAULT) - dynamics(x0, -eps, DEFAULT)) / (2.0 * eps)).reshape(
            5, 1
        )
        self.assertTrue(np.allclose(A, A_fd, atol=1e-7))
        self.assertTrue(np.allclose(B, B_fd, atol=1e-7))

    def test_symmetric_inertia_loses_controllability_rank(self):
        sym = plant_with_ratio(1.0, DEFAULT)
        A, B = linearize(sym)
        self.assertLess(controllability_rank(A, B), 5)

    def test_silver_ratio_plant_is_controllable_and_lqr_stabilizes(self):
        A, B = linearize(DEFAULT)
        ctrl = design(A, B)
        self.assertEqual(ctrl["rank"], 5)
        self.assertTrue(np.all(np.real(ctrl["eig_cl"]) < 0.0))

        open_loop = rollout(duration=1.5, tip_x0=0.06, tip_y0=-0.04, K=None, params=DEFAULT)
        closed_loop = rollout(duration=4.0, tip_x0=0.06, tip_y0=-0.04, K=ctrl["K"], params=DEFAULT)

        self.assertTrue(open_loop.fell)
        self.assertFalse(closed_loop.fell)
        final_tip_deg = float(np.rad2deg(np.hypot(closed_loop.x[-1, 0], closed_loop.x[-1, 1])))
        self.assertLess(final_tip_deg, 0.05)


if __name__ == "__main__":
    unittest.main()
