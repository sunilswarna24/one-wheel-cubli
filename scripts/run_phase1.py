#!/usr/bin/env python3
"""Phase 1: linearize → controllability → LQR → recovery plot (+ optional GIF)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.lqr_design import design  # noqa: E402
from one_wheel_cubli.params import DEFAULT  # noqa: E402
from one_wheel_cubli.paths import RESULTS_DIR  # noqa: E402
from one_wheel_cubli.plant import linearize  # noqa: E402
from one_wheel_cubli.simulate import rollout  # noqa: E402
from one_wheel_cubli.viz import plot_recovery, render_gif  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run One-Wheel Cubli Phase-1 demo")
    parser.add_argument("--gif", action="store_true", help="Write results/phase1_balance.gif")
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--tip-x0", type=float, default=0.06)
    parser.add_argument("--tip-y0", type=float, default=-0.04)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    A, B = linearize(DEFAULT)
    ctrl = design(A, B)

    print(f"inertia ratio I2/I1 = {DEFAULT.inertia_ratio:.2f}")
    print("A =\n", np.array2string(A, precision=3, suppress_small=True))
    print("B =\n", np.array2string(B, precision=3, suppress_small=True))
    print(f"controllability rank: {ctrl['rank']} / 5")
    print("K =\n", np.array2string(ctrl["K"], precision=3, suppress_small=True))
    print("closed-loop eigenvalues:", np.array2string(ctrl["eig_cl"], precision=3))

    if ctrl["rank"] < 5:
        print("WARNING: plant not fully controllable at this linearization.")

    open_loop = rollout(
        duration=min(1.5, args.duration),
        tip_x0=args.tip_x0,
        tip_y0=args.tip_y0,
        K=None,
    )
    closed = rollout(
        duration=args.duration,
        tip_x0=args.tip_x0,
        tip_y0=args.tip_y0,
        K=ctrl["K"],
    )

    print(f"open-loop fell: {open_loop.fell} (t_end={open_loop.t[-1]:.2f}s)")
    print(f"closed-loop fell: {closed.fell} (t_end={closed.t[-1]:.2f}s)")
    print(
        "final tip [deg]:",
        float(np.rad2deg(closed.x[-1, 0])),
        float(np.rad2deg(closed.x[-1, 1])),
    )

    plot_path = plot_recovery(closed, RESULTS_DIR / "phase1_recovery.png")
    print(f"wrote {plot_path}")

    np.savez(
        RESULTS_DIR / "phase1_lqr.npz",
        A=A,
        B=B,
        K=ctrl["K"],
        Q=ctrl["Q"],
        R=ctrl["R"],
        rank=ctrl["rank"],
        I_ratio=DEFAULT.inertia_ratio,
    )

    if args.gif:
        gif_path = render_gif(
            ctrl["K"],
            duration=args.duration,
            tip_x0=args.tip_x0,
            tip_y0=args.tip_y0,
        )
        print(f"wrote {gif_path}")

    ok = (not closed.fell) and (ctrl["rank"] == 5) and (abs(closed.x[-1, 0]) < 0.02) and (
        abs(closed.x[-1, 1]) < 0.02
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
