"""Unit tests for silver-ratio inertia controllability and reachable-set map."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.controllability_analysis import (
    SILVER_INERTIA_RATIO,
    SILVER_RATIO,
    paper_volume_factor,
    plant_with_ratio,
    tip_natural_rates,
    zero_rate_reachable_tips,
)
from one_wheel_cubli.params import DEFAULT


def _polygon_area(x: np.ndarray, y: np.ndarray) -> float:
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


class TestControllabilityAnalysis(unittest.TestCase):
    def test_volume_vanishes_at_equal_rates_and_peaks_at_silver_ratio(self):
        self.assertEqual(paper_volume_factor(5.0, 5.0), 0.0)

        ratios = np.linspace(1.01, 15.0, 500)
        vols = []
        for r in ratios:
            pi1, pi2 = tip_natural_rates(plant_with_ratio(float(r), DEFAULT))
            vols.append(paper_volume_factor(pi1, pi2))
        peak_r = float(ratios[int(np.argmax(vols))])
        self.assertAlmostEqual(peak_r, SILVER_INERTIA_RATIO, delta=0.05)
        self.assertAlmostEqual(np.sqrt(SILVER_INERTIA_RATIO), SILVER_RATIO, places=9)

    def test_default_plant_matches_silver_inertia_ratio(self):
        self.assertAlmostEqual(DEFAULT.inertia_ratio, SILVER_INERTIA_RATIO, places=9)

    def test_zero_rate_reachable_set_collapses_at_ratio_one_and_scales_with_energy(self):
        q1_deg, q2_deg = zero_rate_reachable_tips(1.0, DEFAULT, energy=0.01)
        self.assertEqual(len(q1_deg), 1)
        self.assertEqual(len(q2_deg), 1)

        x1, y1 = zero_rate_reachable_tips(SILVER_INERTIA_RATIO, DEFAULT, energy=0.01)
        x4, y4 = zero_rate_reachable_tips(SILVER_INERTIA_RATIO, DEFAULT, energy=0.04)
        self.assertTrue(np.allclose(x4, 2.0 * x1, atol=1e-9))
        self.assertTrue(np.allclose(y4, 2.0 * y1, atol=1e-9))

    def test_silver_ratio_opens_reachable_tip_slice_vs_symmetric(self):
        # 4D vol(X) peaks at the silver ratio; on the 2D zero-rate slice the set
        # opens dramatically from a collapsed needle near ratio 1.
        area_thin = _polygon_area(*zero_rate_reachable_tips(1.05, DEFAULT, energy=0.01))
        area_2 = _polygon_area(*zero_rate_reachable_tips(2.0, DEFAULT, energy=0.01))
        area_silver = _polygon_area(*zero_rate_reachable_tips(SILVER_INERTIA_RATIO, DEFAULT, energy=0.01))

        self.assertGreater(area_silver, area_thin * 5.0)
        self.assertGreater(area_silver, area_2)


if __name__ == "__main__":
    unittest.main()
