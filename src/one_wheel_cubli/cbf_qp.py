"""Predict-next-step safety filter (1D).

Inside the fences: LQR is left alone (natural tip swing allowed).
Reject (or reshape) torque only if a one-step prediction would
  - cross tip disk or wheel speed to h < 0, or
  - make an already-negative barrier worse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import DEFAULT, PlantParams
from .plant import dynamics


@dataclass(frozen=True)
class SafetyLimits:
    tip_max_rad: float = np.deg2rad(18.0)
    # Phase-2a wheel-fence demo: LQR peaks ~6.2 rad/s with Iw=0.004
    omega_max: float = 6.0
    dt: float = 0.001
    n_grid: int = 81


def h_tip(x: np.ndarray, lim: SafetyLimits = SafetyLimits()) -> float:
    phi, theta = float(x[0]), float(x[1])
    return float(lim.tip_max_rad**2 - (phi**2 + theta**2))


def h_omega(x: np.ndarray, lim: SafetyLimits = SafetyLimits()) -> float:
    w = float(x[4])
    return float(lim.omega_max**2 - w**2)


def _euler(x: np.ndarray, u: float, dt: float, params: PlantParams) -> np.ndarray:
    return x + dt * dynamics(x, u, params)


def _barrier_ok(h0: float, h1: float) -> bool:
    """Hard fence: stay non-negative; if already outside, don't get worse."""
    if h0 >= 0.0:
        return h1 >= -1e-12
    return h1 + 1e-12 >= h0


def predict_ok(
    x: np.ndarray,
    u: float,
    params: PlantParams = DEFAULT,
    lim: SafetyLimits = SafetyLimits(),
) -> tuple[bool, float, float]:
    u = float(np.clip(u, -params.u_max, params.u_max))
    x_next = _euler(x, u, lim.dt, params)
    ht0, hw0 = h_tip(x, lim), h_omega(x, lim)
    ht1, hw1 = h_tip(x_next, lim), h_omega(x_next, lim)
    ok = _barrier_ok(ht0, ht1) and _barrier_ok(hw0, hw1)
    return ok, ht1, hw1


def _violation(x: np.ndarray, u: float, params: PlantParams, lim: SafetyLimits) -> float:
    u = float(np.clip(u, -params.u_max, params.u_max))
    x_next = _euler(x, u, lim.dt, params)
    ht0, hw0 = h_tip(x, lim), h_omega(x, lim)
    ht1, hw1 = h_tip(x_next, lim), h_omega(x_next, lim)
    v = 0.0
    if ht0 >= 0.0:
        v += max(0.0, -ht1)
    else:
        v += max(0.0, ht0 - ht1)
    if hw0 >= 0.0:
        v += max(0.0, -hw1)
    else:
        v += max(0.0, hw0 - hw1)
    return float(v)


def filter_torque(
    x: np.ndarray,
    u_star: float,
    params: PlantParams = DEFAULT,
    lim: SafetyLimits = SafetyLimits(),
) -> dict:
    """Nearest u to u* that keeps predicted barriers from crossing/worsening."""
    u_star = float(u_star)
    u_clip = float(np.clip(u_star, -params.u_max, params.u_max))
    ht = h_tip(x, lim)
    hw = h_omega(x, lim)

    ok_star, ht1_star, hw1_star = predict_ok(x, u_clip, params, lim)
    box_hit = abs(u_star) > params.u_max + 1e-12
    if ok_star:
        return {
            "u": u_clip,
            "u_star": u_star,
            "feasible": True,
            "active": {"tip": False, "omega": False, "box": box_hit},
            "interval": (-params.u_max, params.u_max),
            "h_tip": ht,
            "h_omega": hw,
            "mode": "pass",
        }

    tip_hit = not _barrier_ok(ht, ht1_star)
    omega_hit = not _barrier_ok(hw, hw1_star)

    grid = np.linspace(-params.u_max, params.u_max, lim.n_grid)
    order = np.argsort(np.abs(grid - u_star))
    for idx in order:
        u = float(grid[idx])
        ok, _, _ = predict_ok(x, u, params, lim)
        if ok:
            return {
                "u": u,
                "u_star": u_star,
                "feasible": True,
                "active": {"tip": tip_hit, "omega": omega_hit, "box": box_hit},
                "interval": (-params.u_max, params.u_max),
                "h_tip": ht,
                "h_omega": hw,
                "mode": "project",
            }

    best_u = u_clip
    best_key = (np.inf, np.inf)
    for u in grid:
        viol = _violation(x, float(u), params, lim)
        key = (viol, abs(float(u) - u_star))
        if key < best_key:
            best_key = key
            best_u = float(u)

    return {
        "u": best_u,
        "u_star": u_star,
        "feasible": False,
        "active": {"tip": tip_hit, "omega": omega_hit, "box": True},
        "interval": (-params.u_max, params.u_max),
        "h_tip": ht,
        "h_omega": hw,
        "mode": "soft",
    }
