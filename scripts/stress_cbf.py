#!/usr/bin/env python3
"""Quick stress table: when does the CBF wake up?"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.cbf_qp import SafetyLimits, filter_torque
from one_wheel_cubli.lqr_design import design
from one_wheel_cubli.params import DEFAULT
from one_wheel_cubli.plant import linearize, rk4_step


def run(tip_x0: float, tip_y0: float, tip_max_deg: float, duration: float = 4.0, dt: float = 0.001):
    A, B = linearize(DEFAULT)
    K = design(A, B)["K"]
    lim = SafetyLimits(tip_max_rad=np.deg2rad(tip_max_deg))

    x = np.array([tip_x0, tip_y0, 0.0, 0.0, 0.0])
    tip_peak = 0.0
    filt = 0
    n = 0
    fell = False
    u_mod_max = 0.0
    for _ in range(int(duration / dt)):
        u_star = float((-K @ x).ravel()[0])
        out = filter_torque(x, u_star, DEFAULT, lim)
        u = out["u"]
        if abs(u - u_star) > 1e-9:
            filt += 1
            u_mod_max = max(u_mod_max, abs(u - u_star))
        n += 1
        tip_peak = max(tip_peak, float(np.hypot(x[0], x[1])))
        x = rk4_step(x, u, dt, DEFAULT)
        if abs(x[0]) > 0.75 or abs(x[1]) > 0.75:
            fell = True
            break

    x = np.array([tip_x0, tip_y0, 0.0, 0.0, 0.0])
    peak_b = 0.0
    fell_b = False
    for _ in range(int(duration / dt)):
        u = float(np.clip((-K @ x).ravel()[0], -DEFAULT.u_max, DEFAULT.u_max))
        peak_b = max(peak_b, float(np.hypot(x[0], x[1])))
        x = rk4_step(x, u, dt, DEFAULT)
        if abs(x[0]) > 0.75 or abs(x[1]) > 0.75:
            fell_b = True
            break

    return {
        "tip_max_deg": tip_max_deg,
        "ic": (tip_x0, tip_y0),
        "lqr_peak_deg": float(np.rad2deg(peak_b)),
        "lqr_fell": fell_b,
        "cbf_peak_deg": float(np.rad2deg(tip_peak)),
        "cbf_fell": fell,
        "filt_pct": 100.0 * filt / max(n, 1),
        "u_mod_max": u_mod_max,
    }


def main() -> None:
    cases = [
        run(0.06, -0.04, 18),
        run(0.06, -0.04, 10),
        run(0.06, -0.04, 8),
        run(0.12, -0.08, 18),
        run(0.12, -0.08, 10),
        run(0.15, -0.10, 18),
    ]
    print(f"{'IC':<18} {'tmax':>4} {'LQR peak':>9} {'fell':>5} {'CBF peak':>9} {'fell':>5} {'filt%':>7} {'|du|max':>8}")
    for c in cases:
        print(
            f"{str(c['ic']):<18} {c['tip_max_deg']:>4.0f} "
            f"{c['lqr_peak_deg']:>9.1f} {str(c['lqr_fell']):>5} "
            f"{c['cbf_peak_deg']:>9.1f} {str(c['cbf_fell']):>5} "
            f"{c['filt_pct']:>6.1f}% {c['u_mod_max']:>8.3f}"
        )


if __name__ == "__main__":
    main()
