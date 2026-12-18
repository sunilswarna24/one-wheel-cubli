"""Phase 2b: NMPC minimum-effort recovery → LQR handoff.

Recover:
  1) plan-once NMPC (min effort into a tip catch neighborhood)
  2) near the catch set, finish with saturated warm-start LQR (no replan thrash)
Balance: nominal LQR (+ optional safety filter).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .cbf_qp import SafetyLimits, filter_torque
from .nmpc import NMPCController, NMPCParams
from .params import DEFAULT, PlantParams


class Mode(str, Enum):
    RECOVER = "recover"
    BALANCE = "balance"


@dataclass(frozen=True)
class RecoveryParams:
    tip_catch_rad: float = np.deg2rad(16.0)
    tip_escape_rad: float = np.deg2rad(24.0)
    rate_catch: float = 0.0
    rate_abs_max: float = 2.5
    tip_terminal_rad: float = np.deg2rad(22.0)  # NMPC → saturated LQR finish
    u_recover: float = 6.0


def tip_norm(x: np.ndarray) -> float:
    return float(np.hypot(x[0], x[1]))


def tip_radial_rate(x: np.ndarray) -> float:
    n = tip_norm(x)
    if n < 1e-8:
        return 0.0
    return float((x[0] * x[2] + x[1] * x[3]) / n)


@dataclass
class HybridController:
    K: np.ndarray
    K_warm: np.ndarray | None = None
    P_term: np.ndarray | None = None
    params: PlantParams = DEFAULT
    recovery: RecoveryParams = field(default_factory=RecoveryParams)
    nmpc_params: NMPCParams | None = None
    safety: SafetyLimits | None = None
    mode: Mode = Mode.RECOVER
    _nmpc: NMPCController | None = field(default=None, init=False, repr=False)
    _dt: float = field(default=0.001, init=False, repr=False)

    def __post_init__(self) -> None:
        np_ = self.nmpc_params or NMPCParams(
            u_max=self.recovery.u_recover,
            tip_catch_rad=self.recovery.tip_catch_rad,
            rate_catch=self.recovery.rate_catch,
        )
        self._nmpc = NMPCController(
            params=self.params,
            nmpc=np_,
            K_warm=self.K_warm if self.K_warm is not None else self.K,
            P_term=self.P_term,
        )

    def reset(self, x0: np.ndarray | None = None) -> None:
        if self._nmpc is not None:
            self._nmpc.reset()
        if x0 is not None and tip_norm(x0) < self.recovery.tip_catch_rad:
            self.mode = Mode.BALANCE
        else:
            self.mode = Mode.RECOVER

    def _K_term(self) -> np.ndarray:
        return self.K if self.K_warm is None else self.K_warm

    def _update_mode(self, x: np.ndarray) -> None:
        n = tip_norm(x)
        r = tip_radial_rate(x)
        speed = float(np.hypot(x[2], x[3]))
        if self.mode is Mode.RECOVER:
            if (
                n < self.recovery.tip_catch_rad
                and r <= self.recovery.rate_catch + 0.1
                and speed <= self.recovery.rate_abs_max
            ):
                self.mode = Mode.BALANCE
        elif n > self.recovery.tip_escape_rad:
            self.mode = Mode.RECOVER
            if self._nmpc is not None:
                self._nmpc.reset()

    def command(self, x: np.ndarray) -> dict:
        self._update_mode(x)

        if self.mode is Mode.RECOVER:
            assert self._nmpc is not None
            out = self._nmpc.command(x, self._dt)
            if out.get("plan_done"):
                # Horizon finished: finish into catch set with saturated warm LQR
                u_star = float((-self._K_term() @ x).ravel()[0])
                u = float(np.clip(u_star, -self.recovery.u_recover, self.recovery.u_recover))
                extra = {"nmpc_success": True, "replanned": False, "terminal_lqr": True}
            else:
                u = float(out["u"])
                u_star = float(out["u_star"])
                extra = {
                    "nmpc_success": out.get("nmpc_success"),
                    "plan_cost": out.get("plan_cost"),
                    "replanned": out.get("replanned"),
                    "terminal_lqr": False,
                }
            filtered = False
        else:
            u_star = float((-self.K @ x).ravel()[0])
            if self.safety is not None and abs(float(x[4])) <= self.safety.omega_max * 1.05:
                fout = filter_torque(x, u_star, self.params, self.safety)
                u = float(fout["u"])
                filtered = abs(u - u_star) > 1e-9
            else:
                u = float(np.clip(u_star, -self.params.u_max, self.params.u_max))
                filtered = False
            extra = {}

        return {
            "u": float(u),
            "u_star": float(u_star),
            "mode": self.mode.value,
            "filter_active": filtered,
            "tip": tip_norm(x),
            "tip_rate": tip_radial_rate(x),
            **extra,
        }
