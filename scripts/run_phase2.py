#!/usr/bin/env python3
"""Phase 2a: LQR vs LQR + predict-next-step safety filter (wheel-fence demo)."""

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
from one_wheel_cubli.viz import render_gif  # noqa: E402


def rollout_compare(
    K: np.ndarray,
    use_cbf: bool,
    lim: SafetyLimits,
    tip_x0: float,
    tip_y0: float,
    duration: float,
    dt: float = 0.001,
) -> dict:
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
        "wpeak": float(np.max(np.abs(x_hist[:, 4]))),
        "tip_deg": float(np.rad2deg(np.hypot(x_hist[:, 0], x_hist[:, 1]).max())),
        "filt_pct": float(100.0 * filtered.mean()),
    }


def plot_cbf_compare(base: dict, cbf: dict, lim: SafetyLimits, out_path: Path) -> None:
    tip_max_deg = float(np.rad2deg(lim.tip_max_rad))
    fig, axes = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    fig.patch.set_facecolor("#f7f6f3")
    for ax in axes:
        ax.set_facecolor("#f7f6f3")
        ax.grid(True, alpha=0.25)

    tip_b = np.rad2deg(np.hypot(base["x"][:, 0], base["x"][:, 1]))
    tip_c = np.rad2deg(np.hypot(cbf["x"][:, 0], cbf["x"][:, 1]))
    axes[0].plot(base["t"], tip_b, color="#6c757d", label="LQR")
    axes[0].plot(cbf["t"], tip_c, color="#c36f2d", label="LQR + safety filter")
    axes[0].axhline(tip_max_deg, color="#2f3e46", ls="--", lw=1, label=f"tip max {tip_max_deg:g}°")
    axes[0].set_ylabel("|tip| [deg]")
    axes[0].legend(frameon=False, loc="upper right")

    axes[1].plot(base["t"], base["x"][:, 4], color="#6c757d")
    axes[1].plot(cbf["t"], cbf["x"][:, 4], color="#c36f2d")
    axes[1].axhline(lim.omega_max, color="#2f3e46", ls="--", lw=1)
    axes[1].axhline(-lim.omega_max, color="#2f3e46", ls="--", lw=1)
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

    fig.suptitle("Phase 2a — LQR vs LQR + safety filter", fontsize=13, fontweight="semibold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2a wheel-fence safety demo")
    parser.add_argument("--gif", action="store_true", help="Write results/phase2_balance.gif")
    parser.add_argument("--omega-max", type=float, default=6.0)
    parser.add_argument("--tip-max-deg", type=float, default=18.0)
    parser.add_argument("--tip-x0", type=float, default=0.06)
    parser.add_argument("--tip-y0", type=float, default=-0.04)
    parser.add_argument("--duration", type=float, default=4.0)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lim = SafetyLimits(
        tip_max_rad=np.deg2rad(args.tip_max_deg),
        omega_max=args.omega_max,
    )
    A, B = linearize(DEFAULT)
    K = design(A, B)["K"]

    base = rollout_compare(K, False, lim, args.tip_x0, args.tip_y0, args.duration)
    cbf = rollout_compare(K, True, lim, args.tip_x0, args.tip_y0, args.duration)

    print(f"Iw={DEFAULT.Iw}  tip_max={args.tip_max_deg:g}°  omega_max={args.omega_max:g}")
    print(
        f"LQR only:  fell={base['fell']}  ω_peak={base['wpeak']:.2f}  tip_peak={base['tip_deg']:.2f}°"
    )
    print(
        f"LQR+CBF:   fell={cbf['fell']}  ω_peak={cbf['wpeak']:.2f}  tip_peak={cbf['tip_deg']:.2f}°  "
        f"filter_on={cbf['filt_pct']:.1f}%"
    )

    out = RESULTS_DIR / "phase2_cbf_compare.png"
    plot_cbf_compare(base, cbf, lim, out)
    print(f"wrote {out}")

    if args.gif:
        gif = render_gif(
            K,
            out_path=RESULTS_DIR / "phase2_balance.gif",
            duration=args.duration,
            tip_x0=args.tip_x0,
            tip_y0=args.tip_y0,
            use_cbf=True,
            safety_limits=lim,
        )
        print(f"wrote {gif}")

    ok = (not cbf["fell"]) and (cbf["wpeak"] <= args.omega_max + 1e-6)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
