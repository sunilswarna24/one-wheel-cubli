#!/usr/bin/env python3
"""Find a plant/LQR combo with lower peak wheel speed but still recovers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import linalg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.params import PlantParams
from one_wheel_cubli.plant import dynamics, linearize


def lqr(A, B, Q, R):
    P = linalg.solve_continuous_are(A, B, Q, R)
    return np.linalg.solve(R, B.T @ P)


def rk4(x, u, dt, params):
    k1 = dynamics(x, u, params)
    k2 = dynamics(x + 0.5 * dt * k1, u, params)
    k3 = dynamics(x + 0.5 * dt * k2, u, params)
    k4 = dynamics(x + dt * k3, u, params)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def rollout(K, params, tip_x0=0.06, tip_y0=-0.04, duration=4.0, dt=0.001):
    x = np.array([tip_x0, tip_y0, 0.0, 0.0, 0.0])
    wpeak = 0.0
    tippeak = 0.0
    fell = False
    for _ in range(int(duration / dt)):
        u = float(np.clip((-K @ x).ravel()[0], -params.u_max, params.u_max))
        wpeak = max(wpeak, abs(float(x[4])))
        tippeak = max(tippeak, float(np.hypot(x[0], x[1])))
        x = rk4(x, u, dt, params)
        if abs(x[0]) > 0.75 or abs(x[1]) > 0.75:
            fell = True
            break
    return wpeak, np.rad2deg(tippeak), np.rad2deg(float(np.hypot(x[0], x[1]))), fell


def main() -> None:
    print(f"{'Iw':>6} {'Qa':>5} {'R':>5} {'w_peak':>8} {'tip_pk':>7} {'tip_f':>7} {'fell':>5}")
    for Iw in (0.002, 0.004, 0.006, 0.008, 0.012):
        for qa in (20.0, 10.0, 5.0):
            for r in (2.0, 8.0, 20.0):
                params = PlantParams(Iw=Iw)
                A, B = linearize(params)
                Q = np.diag([qa, qa, 1.0, 1.0, 0.05])
                R = np.array([[r]])
                K = lqr(A, B, Q, R)
                wpeak, tip_pk, tip_f, fell = rollout(K, params)
                mark = " <--" if (not fell and wpeak < 9.0 and tip_f < 1.0) else ""
                print(
                    f"{Iw:6.3f} {qa:5.1f} {r:5.1f} {wpeak:8.2f} {tip_pk:7.1f} {tip_f:7.2f} {str(fell):>5}{mark}"
                )


if __name__ == "__main__":
    main()
