"""Nonlinear MPC: minimum-effort tip recovery into an LQR catch set.

Single-shooting nonlinear program (scipy SLSQP) on the analytical plant.
Cost ≈ Σ u² + soft catch / peak penalties. Plan once at recover entry, apply
piecewise-constant torque until the catch set, then hand off to LQR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .params import DEFAULT, PlantParams
from .plant import rk4_step


def _tip_norm(x: np.ndarray) -> float:
    return float(np.hypot(x[0], x[1]))


def _tip_radial_rate(x: np.ndarray) -> float:
    n = _tip_norm(x)
    if n < 1e-8:
        return 0.0
    return float((x[0] * x[2] + x[1] * x[3]) / n)


@dataclass(frozen=True)
class NMPCParams:
    horizon: float = 0.80
    n_steps: int = 16
    dt_model: float = 0.005
    u_max: float = 6.0
    tip_catch_rad: float = np.deg2rad(14.0)
    rate_catch: float = 0.0
    tip_soft_limit_rad: float = np.deg2rad(48.0)
    w_effort: float = 1.0
    w_catch: float = 150.0
    w_rate: float = 40.0
    w_peak: float = 200.0
    w_path: float = 8.0
    w_smooth: float = 0.05
    maxiter: int = 80


def _rollout(x0: np.ndarray, u_seq: np.ndarray, dt_hold: float, dt_model: float, params: PlantParams):
    x = np.asarray(x0, dtype=float).copy()
    n_sub = max(1, int(round(dt_hold / dt_model)))
    xs = [x.copy()]
    for u in u_seq:
        uu = float(u)
        for _ in range(n_sub):
            x = rk4_step(x, uu, dt_model, params)
        xs.append(x.copy())
    return xs


def _warm_start(x0: np.ndarray, K: np.ndarray, nmpc: NMPCParams) -> np.ndarray:
    """Short push in LQR direction, then coast."""
    N = nmpc.n_steps
    u_seq = np.zeros(N)
    u_dir = float((-K @ np.asarray(x0, dtype=float)).ravel()[0])
    push = 0.45 * nmpc.u_max * (1.0 if u_dir >= 0.0 else -1.0)
    u_seq[: max(1, N // 5)] = push
    return u_seq


def solve_recovery_nmpc(
    x0: np.ndarray,
    K_warm: np.ndarray | None = None,
    params: PlantParams = DEFAULT,
    nmpc: NMPCParams = NMPCParams(),
    u_guess: np.ndarray | None = None,
) -> dict:
    """Minimize effort + soft catch / peak penalties over a nonlinear rollout."""
    N = nmpc.n_steps
    dt_hold = nmpc.horizon / N
    umax = nmpc.u_max

    if u_guess is not None and len(u_guess) == N:
        u0 = np.asarray(u_guess, dtype=float).copy()
    elif K_warm is not None:
        u0 = _warm_start(x0, K_warm, nmpc)
    else:
        u0 = np.zeros(N)

    catch = nmpc.tip_catch_rad
    rate_c = nmpc.rate_catch
    soft_lim = nmpc.tip_soft_limit_rad

    def objective(u_vec: np.ndarray) -> float:
        xs = _rollout(x0, u_vec, dt_hold, nmpc.dt_model, params)
        effort = nmpc.w_effort * float(np.dot(u_vec, u_vec)) * dt_hold
        smooth = nmpc.w_smooth * float(np.sum(np.diff(u_vec) ** 2))
        tips = np.array([_tip_norm(x) for x in xs])
        peak = float(tips.max())
        tip_T = float(tips[-1])
        rate_T = _tip_radial_rate(xs[-1])
        catch_pen = nmpc.w_catch * max(0.0, tip_T - catch) ** 2
        rate_pen = nmpc.w_rate * max(0.0, rate_T - rate_c) ** 2
        peak_pen = nmpc.w_peak * max(0.0, peak - soft_lim) ** 2
        path_pen = nmpc.w_path * float(np.sum(tips[1:] ** 2)) * dt_hold
        return effort + smooth + catch_pen + rate_pen + peak_pen + path_pen

    bounds = [(-umax, umax)] * N
    res = minimize(
        objective,
        u0,
        method="SLSQP",
        bounds=bounds,
        options={"maxiter": nmpc.maxiter, "ftol": 1e-7, "disp": False},
    )
    u_opt = np.clip(np.asarray(res.x, dtype=float), -umax, umax)
    xs = _rollout(x0, u_opt, dt_hold, nmpc.dt_model, params)
    tips = [_tip_norm(x) for x in xs]
    return {
        "u_seq": u_opt,
        "dt_hold": dt_hold,
        "success": bool(res.success),
        "message": str(res.message),
        "cost": float(res.fun),
        "x_terminal": xs[-1],
        "tip_terminal": tips[-1],
        "rate_terminal": _tip_radial_rate(xs[-1]),
        "peak_tip": max(tips),
    }


@dataclass
class NMPCController:
    """Plan-once NMPC: solve at recover entry, ZOH-apply until catch."""

    params: PlantParams = DEFAULT
    nmpc: NMPCParams = NMPCParams()
    K_warm: np.ndarray | None = None
    _u_seq: np.ndarray | None = None
    _dt_hold: float = 0.05
    _seg_i: int = 0
    _seg_age: float = 0.0
    _last_plan: dict | None = None

    def reset(self) -> None:
        self._u_seq = None
        self._seg_i = 0
        self._seg_age = 0.0
        self._last_plan = None

    def _solve(self, x: np.ndarray) -> dict:
        plan = solve_recovery_nmpc(
            x,
            K_warm=self.K_warm,
            params=self.params,
            nmpc=self.nmpc,
        )
        self._u_seq = plan["u_seq"]
        self._dt_hold = plan["dt_hold"]
        self._seg_i = 0
        self._seg_age = 0.0
        self._last_plan = plan
        return plan

    def command(self, x: np.ndarray, dt: float) -> dict:
        # Plan once at recover entry. HybridController finishes near catch with LQR.
        if self._u_seq is None:
            plan = self._solve(x)
            replanned = True
        else:
            plan = self._last_plan or {}
            replanned = False

        assert self._u_seq is not None
        u = float(self._u_seq[min(self._seg_i, len(self._u_seq) - 1)])

        self._seg_age += dt
        if self._seg_age >= self._dt_hold - 0.5 * dt:
            self._seg_i = min(self._seg_i + 1, len(self._u_seq) - 1)
            self._seg_age = 0.0

        return {
            "u": u,
            "u_star": u,
            "replanned": replanned,
            "nmpc_success": bool(plan.get("success", True)),
            "plan_cost": plan.get("cost"),
            "plan_tip_terminal": plan.get("tip_terminal"),
            "plan_peak_tip": plan.get("peak_tip"),
        }
