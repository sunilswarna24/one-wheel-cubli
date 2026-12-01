#!/usr/bin/env python3
"""Phase 2a: compare LQR vs LQR + CBF–QP on the same IC."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.cbf_qp import SafetyLimits, filter_torque  # noqa: E402
from one_wheel_cubli.lqr_design import design  # noqa: E402
from one_wheel_cubli.params import DEFAULT  # noqa: E402
from one_wheel_cubli.paths import RESULTS_DIR  # noqa: E402
from one_wheel_cubli.plant import linearize, rk4_step  # noqa: E402


def rollout(
    K: np.ndarray,
    use_cbf: bool,
    tip_x0: float,
    tip_y0: float,
    duration: float,
    dt: float,
    tip_max_deg: float = 18.0,
    omega_max: float = 18.0,
):
    lim = SafetyLimits(tip_max_rad=np.deg2rad(tip_max_deg), omega_max=omega_max)
    n = int(duration / dt)
    t = np.zeros(n)
    x_hist = np.zeros((n, 5))
    u_hist = np.zeros(n)
    u_star_hist = np.zeros(n)
    h_tip_hist = np.zeros(n)
    h_w_hist = np.zeros(n)
    filtered = np.zeros(n, dtype=bool)

    x = np.array([tip_x0, tip_y0, 0.0, 0.0, 0.0], dtype=float)
    fell = False
    for i in range(n):
        u_star = float((-K @ x).ravel()[0])
        if use_cbf:
            out = filter_torque(x, u_star, DEFAULT, lim)
            u = out["u"]
            h_tip_hist[i] = out["h_tip"]
            h_w_hist[i] = out["h_omega"]
            filtered[i] = abs(u - u_star) > 1e-9
        else:
            u = float(np.clip(u_star, -DEFAULT.u_max, DEFAULT.u_max))
            h_tip_hist[i] = lim.tip_max_rad**2 - (x[0] ** 2 + x[1] ** 2)
            h_w_hist[i] = lim.omega_max**2 - x[4] ** 2

        t[i] = i * dt
        x_hist[i] = x
        u_hist[i] = u
        u_star_hist[i] = u_star

        x = rk4_step(x, u, dt, DEFAULT)
        if abs(x[0]) > 0.75 or abs(x[1]) > 0.75:
            fell = True
            t = t[: i + 1]
            x_hist = x_hist[: i + 1]
            u_hist = u_hist[: i + 1]
            u_star_hist = u_star_hist[: i + 1]
            h_tip_hist = h_tip_hist[: i + 1]
            h_w_hist = h_w_hist[: i + 1]
            filtered = filtered[: i + 1]
            break

    return {
        "t": t,
        "x": x_hist,
        "u": u_hist,
        "u_star": u_star_hist,
        "h_tip": h_tip_hist,
        "h_omega": h_w_hist,
        "filtered": filtered,
        "fell": fell,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tip-x0", type=float, default=0.06)
    parser.add_argument("--tip-y0", type=float, default=-0.04)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--tip-max-deg", type=float, default=18.0)
    parser.add_argument("--omega-max", type=float, default=6.0)
    args = parser.parse_args()

    A, B = linearize(DEFAULT)
    K = design(A, B)["K"]
    dt = 0.001

    base = rollout(
        K, False, args.tip_x0, args.tip_y0, args.duration, dt, args.tip_max_deg, args.omega_max
    )
    cbf = rollout(
        K, True, args.tip_x0, args.tip_y0, args.duration, dt, args.tip_max_deg, args.omega_max
    )

    print(f"LQR only:  fell={base['fell']}  tip_peak_deg={np.rad2deg(np.hypot(base['x'][:,0], base['x'][:,1])).max():.2f}")
    print(f"LQR+CBF:   fell={cbf['fell']}  tip_peak_deg={np.rad2deg(np.hypot(cbf['x'][:,0], cbf['x'][:,1])).max():.2f}")
    print(f"CBF modified torque on {cbf['filtered'].mean()*100:.1f}% of steps")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    fig.patch.set_facecolor("#f7f6f3")
    for ax in axes:
        ax.set_facecolor("#f7f6f3")
        ax.grid(True, alpha=0.25)

    tip_b = np.rad2deg(np.hypot(base["x"][:, 0], base["x"][:, 1]))
    tip_c = np.rad2deg(np.hypot(cbf["x"][:, 0], cbf["x"][:, 1]))
    axes[0].plot(base["t"], tip_b, color="#6c757d", label="LQR")
    axes[0].plot(cbf["t"], tip_c, color="#c36f2d", label="LQR+CBF")
    axes[0].axhline(args.tip_max_deg, color="#2f3e46", ls="--", lw=1, label=f"tip max {args.tip_max_deg:g}°")
    axes[0].set_ylabel("|tip| [deg]")
    axes[0].legend(frameon=False, loc="upper right")

    axes[1].plot(base["t"], base["x"][:, 4], color="#6c757d")
    axes[1].plot(cbf["t"], cbf["x"][:, 4], color="#c36f2d")
    axes[1].axhline(args.omega_max, color="#2f3e46", ls="--", lw=1)
    axes[1].axhline(-args.omega_max, color="#2f3e46", ls="--", lw=1)
    axes[1].set_ylabel("ω [rad/s]")

    axes[2].plot(cbf["t"], cbf["u_star"], color="#6c757d", alpha=0.7, label="u*")
    axes[2].plot(cbf["t"], cbf["u"], color="#c36f2d", label="u filtered")
    axes[2].set_ylabel("torque [N·m]")
    axes[2].legend(frameon=False, loc="upper right")

    axes[3].plot(cbf["t"], cbf["h_tip"], color="#2f3e46", label="h_tip")
    axes[3].plot(cbf["t"], cbf["h_omega"], color="#c36f2d", label="h_ω")
    axes[3].axhline(0.0, color="#6c757d", ls="--", lw=1)
    axes[3].set_ylabel("barrier h")
    axes[3].set_xlabel("time [s]")
    axes[3].legend(frameon=False, loc="upper right")

    fig.suptitle("Phase 2a — LQR vs LQR + CBF–QP", fontsize=13, fontweight="semibold")
    fig.tight_layout()
    out = RESULTS_DIR / "phase2_cbf_compare.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
