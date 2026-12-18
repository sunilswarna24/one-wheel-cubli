"""Nonlinear MPC: minimum-effort tip recovery into an LQR catch set.

Single-shooting nonlinear program (scipy L-BFGS-B) on the analytical plant.
Cost ≈ Σ u² + soft catch / peak penalties. Plan once at recover entry, apply
piecewise-constant torque until the catch set, then hand off to LQR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .params import DEFAULT, PlantParams


def _tip_norm(x: np.ndarray) -> float:
    return float(np.hypot(x[0], x[1]))


def _tip_radial_rate(x: np.ndarray) -> float:
    n = _tip_norm(x)
    if n < 1e-8:
        return 0.0
    return float((x[0] * x[2] + x[1] * x[3]) / n)


@dataclass(frozen=True)
class NMPCParams:
    horizon: float = 1.00
    n_steps: int = 25
    dt_model: float = 0.005
    u_max: float = 6.0
    tip_catch_rad: float = np.deg2rad(14.0)
    rate_catch: float = 0.0
    tip_soft_limit_rad: float = np.deg2rad(48.0)
    w_effort: float = 1.0
    w_catch: float = 150.0
    w_rate: float = 40.0
    w_term: float = 5.0
    w_peak: float = 200.0
    w_path: float = 8.0
    w_smooth: float = 0.05
    maxiter: int = 120


def _rk4_scalar(
    tx: float,
    ty: float,
    vx: float,
    vy: float,
    w: float,
    tau: float,
    dt: float,
    mgr: float,
    inv_I1: float,
    inv_I2: float,
    inv_Iw: float,
    b_tip: float,
    b_wheel: float,
    c_a: float,
    s_a: float,
) -> tuple[float, float, float, float, float]:
    """Allocation-free RK4 step matching plant.rk4_step."""
    sin = np.sin
    c_tau = c_a * tau
    s_tau = s_a * tau

    k1_tx, k1_ty = vx, vy
    k1_vx = (mgr * sin(tx) - b_tip * vx - c_tau) * inv_I1
    k1_vy = (mgr * sin(ty) - b_tip * vy - s_tau) * inv_I2
    k1_w = (tau - b_wheel * w) * inv_Iw

    h = 0.5 * dt
    tx2, ty2, vx2, vy2, w2 = tx + h * k1_tx, ty + h * k1_ty, vx + h * k1_vx, vy + h * k1_vy, w + h * k1_w
    k2_tx, k2_ty = vx2, vy2
    k2_vx = (mgr * sin(tx2) - b_tip * vx2 - c_tau) * inv_I1
    k2_vy = (mgr * sin(ty2) - b_tip * vy2 - s_tau) * inv_I2
    k2_w = (tau - b_wheel * w2) * inv_Iw

    tx3, ty3, vx3, vy3, w3 = tx + h * k2_tx, ty + h * k2_ty, vx + h * k2_vx, vy + h * k2_vy, w + h * k2_w
    k3_tx, k3_ty = vx3, vy3
    k3_vx = (mgr * sin(tx3) - b_tip * vx3 - c_tau) * inv_I1
    k3_vy = (mgr * sin(ty3) - b_tip * vy3 - s_tau) * inv_I2
    k3_w = (tau - b_wheel * w3) * inv_Iw

    tx4, ty4, vx4, vy4, w4 = tx + dt * k3_tx, ty + dt * k3_ty, vx + dt * k3_vx, vy + dt * k3_vy, w + dt * k3_w
    k4_tx, k4_ty = vx4, vy4
    k4_vx = (mgr * sin(tx4) - b_tip * vx4 - c_tau) * inv_I1
    k4_vy = (mgr * sin(ty4) - b_tip * vy4 - s_tau) * inv_I2
    k4_w = (tau - b_wheel * w4) * inv_Iw

    s = dt / 6.0
    return (
        tx + s * (k1_tx + 2.0 * k2_tx + 2.0 * k3_tx + k4_tx),
        ty + s * (k1_ty + 2.0 * k2_ty + 2.0 * k3_ty + k4_ty),
        vx + s * (k1_vx + 2.0 * k2_vx + 2.0 * k3_vx + k4_vx),
        vy + s * (k1_vy + 2.0 * k2_vy + 2.0 * k3_vy + k4_vy),
        w + s * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w),
    )


def _rollout(x0: np.ndarray, u_seq: np.ndarray, dt_hold: float, dt_model: float, params: PlantParams):
    tx, ty, vx, vy, w = (float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3]), float(x0[4]))
    n_sub = max(1, int(round(dt_hold / dt_model)))
    dt = dt_hold / n_sub
    mgr = params.m * params.g * params.r
    inv_I1, inv_I2, inv_Iw = 1.0 / params.I1, 1.0 / params.I2, 1.0 / params.Iw
    b_tip, b_wheel = params.b_tip, params.b_wheel
    c_a, s_a = params.c_alpha, params.s_alpha

    xs = [np.array([tx, ty, vx, vy, w], dtype=float)]
    for u in u_seq:
        tau = float(u)
        for _ in range(n_sub):
            tx, ty, vx, vy, w = _rk4_scalar(
                tx, ty, vx, vy, w, tau, dt, mgr, inv_I1, inv_I2, inv_Iw, b_tip, b_wheel, c_a, s_a
            )
        xs.append(np.array([tx, ty, vx, vy, w], dtype=float))
    return xs


def _warm_start(x0: np.ndarray, K: np.ndarray, params: PlantParams, nmpc: NMPCParams) -> np.ndarray:
    """Closed-loop saturated LQR rollout at dt_model, averaged per ZOH segment."""
    N = nmpc.n_steps
    dt_hold = nmpc.horizon / N
    n_sub = max(1, int(round(dt_hold / nmpc.dt_model)))
    dt = dt_hold / n_sub
    k_vec = np.asarray(K, dtype=float).ravel()

    mgr = params.m * params.g * params.r
    inv_I1, inv_I2, inv_Iw = 1.0 / params.I1, 1.0 / params.I2, 1.0 / params.Iw
    b_tip, b_wheel = params.b_tip, params.b_wheel
    c_a, s_a = params.c_alpha, params.s_alpha

    tx, ty, vx, vy, w = (float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3]), float(x0[4]))
    u_seq = np.zeros(N, dtype=float)
    umax = nmpc.u_max
    for i in range(N):
        acc = 0.0
        for _ in range(n_sub):
            u = -(k_vec[0] * tx + k_vec[1] * ty + k_vec[2] * vx + k_vec[3] * vy + k_vec[4] * w)
            if u > umax:
                u = umax
            elif u < -umax:
                u = -umax
            acc += u
            tx, ty, vx, vy, w = _rk4_scalar(
                tx, ty, vx, vy, w, u, dt, mgr, inv_I1, inv_I2, inv_Iw, b_tip, b_wheel, c_a, s_a
            )
        u_seq[i] = acc / n_sub
    return u_seq


def solve_recovery_nmpc(
    x0: np.ndarray,
    K_warm: np.ndarray | None = None,
    params: PlantParams = DEFAULT,
    nmpc: NMPCParams = NMPCParams(),
    u_guess: np.ndarray | None = None,
    P_term: np.ndarray | None = None,
) -> dict:
    """Minimize effort + LQR terminal cost-to-go / peak penalties over a nonlinear rollout."""
    N = nmpc.n_steps
    dt_hold = nmpc.horizon / N
    umax = nmpc.u_max

    if u_guess is not None and len(u_guess) == N:
        u0 = np.asarray(u_guess, dtype=float).copy()
    elif K_warm is not None:
        u0 = _warm_start(x0, K_warm, params, nmpc)
    else:
        u0 = np.zeros(N)

    catch = nmpc.tip_catch_rad
    rate_c = nmpc.rate_catch
    soft_lim = nmpc.tip_soft_limit_rad
    P_mat = np.asarray(P_term, dtype=float) if P_term is not None else None

    def objective(u_vec: np.ndarray) -> float:
        xs = _rollout(x0, u_vec, dt_hold, nmpc.dt_model, params)
        effort = nmpc.w_effort * float(np.dot(u_vec, u_vec)) * dt_hold
        smooth = nmpc.w_smooth * float(np.sum(np.diff(u_vec) ** 2))
        tips = np.array([_tip_norm(x) for x in xs])
        peak = float(tips.max())
        x_T = xs[-1]
        tip_T = float(tips[-1])
        rate_T = _tip_radial_rate(x_T)
        catch_pen = nmpc.w_catch * max(0.0, tip_T - catch) ** 2
        rate_pen = nmpc.w_rate * max(0.0, rate_T - rate_c) ** 2
        if P_mat is not None:
            term_pen = nmpc.w_term * float(x_T @ P_mat @ x_T)
        else:
            term_pen = nmpc.w_term * float(
                80.0 * (x_T[0] ** 2 + x_T[1] ** 2) + 8.0 * (x_T[2] ** 2 + x_T[3] ** 2)
            )
        peak_pen = nmpc.w_peak * max(0.0, peak - soft_lim) ** 2
        path_pen = nmpc.w_path * float(np.sum(tips[1:] ** 2)) * dt_hold
        return effort + smooth + catch_pen + rate_pen + term_pen + peak_pen + path_pen

    bounds = [(-umax, umax)] * N
    res = minimize(
        objective,
        u0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": nmpc.maxiter, "ftol": 1e-8},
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
    P_term: np.ndarray | None = None
    _u_seq: np.ndarray | None = None
    _dt_hold: float = 0.04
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
            P_term=self.P_term,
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
        plan_done = self._seg_i >= len(self._u_seq)
        u = float(self._u_seq[min(self._seg_i, len(self._u_seq) - 1)])

        self._seg_age += dt
        if self._seg_age >= self._dt_hold - 0.5 * dt:
            self._seg_i = min(self._seg_i + 1, len(self._u_seq))
            self._seg_age = 0.0

        return {
            "u": u,
            "u_star": u,
            "replanned": replanned,
            "plan_done": plan_done,
            "nmpc_success": bool(plan.get("success", True)),
            "plan_cost": plan.get("cost"),
            "plan_tip_terminal": plan.get("tip_terminal"),
            "plan_peak_tip": plan.get("peak_tip"),
        }
