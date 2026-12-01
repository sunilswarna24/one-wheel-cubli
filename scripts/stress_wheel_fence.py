#!/usr/bin/env python3
"""Wheel-fence demo: omega_max below natural LQR wheel peak (~11 rad/s)."""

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


def stats(omega_max: float, use_cbf: bool, tip_x0: float = 0.06, tip_y0: float = -0.04):
    A, B = linearize(DEFAULT)
    K = design(A, B)["K"]
    lim = SafetyLimits(omega_max=omega_max)
    x = np.array([tip_x0, tip_y0, 0.0, 0.0, 0.0])
    wpeak = 0.0
    tippeak = 0.0
    filt = 0
    n = 0
    fell = False
    for _ in range(4000):
        u_star = float((-K @ x).ravel()[0])
        if use_cbf:
            out = filter_torque(x, u_star, DEFAULT, lim)
            u = out["u"]
            if abs(u - u_star) > 1e-9:
                filt += 1
        else:
            u = float(np.clip(u_star, -DEFAULT.u_max, DEFAULT.u_max))
        n += 1
        wpeak = max(wpeak, abs(float(x[4])))
        tippeak = max(tippeak, float(np.hypot(x[0], x[1])))
        x = rk4_step(x, u, 0.001, DEFAULT)
        if abs(x[0]) > 0.75 or abs(x[1]) > 0.75:
            fell = True
            break
    return {
        "wpeak": wpeak,
        "tip_deg": float(np.rad2deg(tippeak)),
        "fell": fell,
        "filt": 100.0 * filt / max(n, 1),
    }


def main() -> None:
    print(f"{'wmax':>4}  {'LQR w':>7} {'tip':>6} {'fell':>5}  {'CBF w':>7} {'tip':>6} {'fell':>5} {'filt%':>7}")
    for wmax in (12, 9, 7, 6, 5, 4):
        b = stats(wmax, False)
        c = stats(wmax, True)
        print(
            f"{wmax:>4}  {b['wpeak']:>7.2f} {b['tip_deg']:>6.1f} {str(b['fell']):>5}  "
            f"{c['wpeak']:>7.2f} {c['tip_deg']:>6.1f} {str(c['fell']):>5} {c['filt']:>6.1f}%"
        )


if __name__ == "__main__":
    main()
