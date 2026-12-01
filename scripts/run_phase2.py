#!/usr/bin/env python3
"""Phase 2a: LQR + predict-next-step safety filter (wheel-fence demo)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.cbf_qp import SafetyLimits, filter_torque  # noqa: E402
from one_wheel_cubli.lqr_design import design  # noqa: E402
from one_wheel_cubli.params import DEFAULT  # noqa: E402
from one_wheel_cubli.paths import RESULTS_DIR  # noqa: E402
from one_wheel_cubli.plant import linearize, rk4_step  # noqa: E402
from one_wheel_cubli.viz import render_gif  # noqa: E402


def _rollout(K, use_cbf: bool, lim: SafetyLimits, tip_x0: float, tip_y0: float, duration: float, dt: float):
    x = np.array([tip_x0, tip_y0, 0.0, 0.0, 0.0])
    wpeak = tippeak = 0.0
    filt = n = 0
    fell = False
    for _ in range(int(duration / dt)):
        u_star = float((-K @ x).ravel()[0])
        if use_cbf:
            u = filter_torque(x, u_star, DEFAULT, lim)["u"]
            if abs(u - u_star) > 1e-9:
                filt += 1
        else:
            u = float(np.clip(u_star, -DEFAULT.u_max, DEFAULT.u_max))
        n += 1
        wpeak = max(wpeak, abs(float(x[4])))
        tippeak = max(tippeak, float(np.hypot(x[0], x[1])))
        x = rk4_step(x, u, dt, DEFAULT)
        if abs(x[0]) > 0.75 or abs(x[1]) > 0.75:
            fell = True
            break
    return {
        "fell": fell,
        "wpeak": wpeak,
        "tip_deg": float(np.rad2deg(tippeak)),
        "filt_pct": 100.0 * filt / max(n, 1),
    }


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

    base = _rollout(K, False, lim, args.tip_x0, args.tip_y0, args.duration, 0.001)
    cbf = _rollout(K, True, lim, args.tip_x0, args.tip_y0, args.duration, 0.001)

    print(f"Iw={DEFAULT.Iw}  tip_max={args.tip_max_deg:g}°  omega_max={args.omega_max:g}")
    print(
        f"LQR only:  fell={base['fell']}  ω_peak={base['wpeak']:.2f}  tip_peak={base['tip_deg']:.1f}°"
    )
    print(
        f"LQR+CBF:   fell={cbf['fell']}  ω_peak={cbf['wpeak']:.2f}  tip_peak={cbf['tip_deg']:.1f}°  "
        f"filter_on={cbf['filt_pct']:.1f}%"
    )

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_phase2_cbf_compare.py"),
            "--omega-max",
            str(args.omega_max),
            "--tip-max-deg",
            str(args.tip_max_deg),
            "--tip-x0",
            str(args.tip_x0),
            "--tip-y0",
            str(args.tip_y0),
            "--duration",
            str(args.duration),
        ],
        check=False,
    )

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
