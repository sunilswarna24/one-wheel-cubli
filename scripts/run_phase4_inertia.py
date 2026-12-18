#!/usr/bin/env python3
"""Phase 4: inertia ratio → controllability (why one wheel can stand).

Sweep I2/I1: paper-style reachable volume, closed-loop LQR control effort,
and ratio=1 vs default recovery compare.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.controllability_analysis import (  # noqa: E402
    SILVER_INERTIA_RATIO,
    SILVER_RATIO,
    analyze_ratio,
    plant_with_ratio,
    sweep_ratios,
    zero_rate_reachable_tips,
)
from one_wheel_cubli.lqr_design import design  # noqa: E402
from one_wheel_cubli.params import DEFAULT  # noqa: E402
from one_wheel_cubli.paths import RESULTS_DIR  # noqa: E402
from one_wheel_cubli.plant import linearize  # noqa: E402
from one_wheel_cubli.simulate import rollout  # noqa: E402


def _pi_pair(ratio: float) -> tuple[float, float]:
    """π_fast, π_slow for I2/I1 = ratio (I1 fixed)."""
    mgr = DEFAULT.m * DEFAULT.g * DEFAULT.r
    pi_fast = float(np.sqrt(mgr / DEFAULT.I1))
    pi_slow = float(np.sqrt(mgr / (DEFAULT.I1 * ratio)))
    return pi_fast, pi_slow


def plot_controllability_sweep(rows: list[dict], out_path: Path) -> None:
    """Show WHY the silver ratio is special: volume peaks from a timescale tradeoff."""
    ratios = np.array([r["ratio"] for r in rows], dtype=float)
    vols = np.array([r["paper_vol"] for r in rows], dtype=float)
    vols_n = vols / (vols.max() + 1e-30)

    sep = []
    prod = []
    for r in ratios:
        pf, ps = _pi_pair(float(r))
        sep.append(abs(pf - ps) / (pf + ps + 1e-30))
        prod.append(pf * ps)
    sep = np.asarray(sep)
    prod = np.asarray(prod)
    sep_n = sep / (sep.max() + 1e-30)
    prod_n = prod / (prod.max() + 1e-30)

    peak_i = int(np.argmax(vols_n))
    peak_r = float(ratios[peak_i])

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 7.2), sharex=True)
    fig.patch.set_facecolor("#f7f6f3")
    for ax in axes:
        ax.set_facecolor("#f7f6f3")
        ax.grid(True, alpha=0.25)

    # --- Tradeoff that creates the peak ---
    axes[0].plot(ratios, sep_n, color="#2f3e46", lw=2.0, label=r"mode separation $|\pi_1-\pi_2|/(\pi_1+\pi_2)$")
    axes[0].plot(ratios, prod_n, color="#6c757d", lw=2.0, ls="--", label=r"joint strength $\pi_1\pi_2$ (norm.)")
    axes[0].axvline(SILVER_INERTIA_RATIO, color="#c36f2d", ls="--", lw=1.3)
    axes[0].set_ylabel("normalized")
    axes[0].legend(frameon=False, loc="center right", fontsize=9)
    axes[0].set_title(
        "Tradeoff: separate the tips, but keep both responsive to one $u$",
        fontweight="semibold",
    )

    # --- Volume peaks at silver ---
    axes[1].plot(ratios, vols_n, color="#c36f2d", lw=2.4, label=r"unit-energy reachable volume vol$(X)$ (norm.)")
    if abs(DEFAULT.inertia_ratio - SILVER_INERTIA_RATIO) < 1e-3:
        axes[1].axvline(
            SILVER_INERTIA_RATIO,
            color="#2a6f6f",
            ls="--",
            lw=1.4,
            label=rf"this plant / silver $I_2/I_1=(1+\sqrt{{2}})^2\approx{SILVER_INERTIA_RATIO:.2f}$",
        )
    else:
        axes[1].axvline(
            SILVER_INERTIA_RATIO,
            color="#2f3e46",
            ls="--",
            lw=1.3,
            label=rf"silver $I_2/I_1=(1+\sqrt{{2}})^2\approx{SILVER_INERTIA_RATIO:.2f}$",
        )
        axes[1].axvline(
            DEFAULT.inertia_ratio,
            color="#2a6f6f",
            ls=":",
            lw=1.4,
            label=f"this plant I2/I1={DEFAULT.inertia_ratio:.2f}",
        )
    axes[1].plot([peak_r], [vols_n[peak_i]], "o", color="#c36f2d", ms=8, zorder=5)
    axes[1].annotate(
        "maximum\ncontrollability volume",
        xy=(peak_r, vols_n[peak_i]),
        xytext=(peak_r + 1.8, 0.55),
        fontsize=9,
        color="#2f3e46",
        arrowprops=dict(arrowstyle="->", color="#2f3e46", lw=1.0),
    )
    axes[1].set_xlabel(r"inertia ratio $I_2 / I_1$")
    axes[1].set_ylabel("normalized volume")
    axes[1].legend(frameon=False, loc="lower right", fontsize=9)
    axes[1].set_ylim(-0.02, 1.08)

    fig.suptitle(
        r"Why the silver ratio: max state volume reachable with $\int u^2 \leq 1$",
        fontsize=12,
        fontweight="semibold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def effort_metrics(traj) -> dict:
    """Closed-loop effort on a successful (or attempted) rollout."""
    dt = float(np.median(np.diff(traj.t))) if len(traj.t) > 1 else 0.001
    energy = float(np.sum(traj.u**2) * dt)
    peak_u = float(np.max(np.abs(traj.u))) if len(traj.u) else float("nan")
    tip = np.hypot(traj.x[:, 0], traj.x[:, 1])
    # settle: first time |tip| < 2° and stays (approx: first crossing)
    below = np.where(tip < np.deg2rad(2.0))[0]
    t_settle = float(traj.t[below[0]]) if len(below) else float("nan")
    return {"energy": energy, "peak_u": peak_u, "t_settle": t_settle, "fell": bool(traj.fell)}


def sweep_effort(
    ratios: np.ndarray,
    tip_x0: float,
    tip_y0: float,
    duration: float,
) -> list[dict]:
    rows = []
    for ratio in ratios:
        traj, meta = closed_loop_for_ratio(float(ratio), tip_x0, tip_y0, duration)
        eff = effort_metrics(traj)
        rows.append(
            {
                "ratio": float(ratio),
                "lqr_ok": bool(meta.get("lqr_ok")),
                "rank": meta["rank"],
                **eff,
            }
        )
        status = "fell" if eff["fell"] else ("CARE-fail" if not meta.get("lqr_ok") else "ok")
        print(
            f"  effort I2/I1={ratio:6.3f}  {status:8}  "
            f"E={{:.4f}}  |u|_peak={{:.3f}}  t_s={{:.2f}}".format(
                eff["energy"], eff["peak_u"], eff["t_settle"]
            )
            if meta.get("lqr_ok")
            else f"  effort I2/I1={ratio:6.3f}  {status}"
        )
    return rows


def plot_effort_sweep(rows: list[dict], out_path: Path) -> None:
    ok = [r for r in rows if r["lqr_ok"] and not r["fell"]]
    if not ok:
        return
    ratios = np.array([r["ratio"] for r in ok])
    energy = np.array([r["energy"] for r in ok])
    peak = np.array([r["peak_u"] for r in ok])

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    fig.patch.set_facecolor("#f7f6f3")
    for ax in axes:
        ax.set_facecolor("#f7f6f3")
        ax.grid(True, alpha=0.25)

    axes[0].plot(ratios, energy, color="#c36f2d", lw=2.0, marker="o", ms=4, label=r"$\int u^2\,dt$")
    if abs(DEFAULT.inertia_ratio - SILVER_INERTIA_RATIO) < 1e-3:
        axes[0].axvline(
            SILVER_INERTIA_RATIO,
            color="#2a6f6f",
            ls="--",
            lw=1.4,
            label=rf"this plant / silver $I_2/I_1\approx{SILVER_INERTIA_RATIO:.2f}$",
        )
    else:
        axes[0].axvline(SILVER_INERTIA_RATIO, color="#2f3e46", ls="--", lw=1.2, label=r"silver $I$ ratio")
        axes[0].axvline(
            DEFAULT.inertia_ratio,
            color="#2a6f6f",
            ls=":",
            lw=1.4,
            label=f"this plant I2/I1={DEFAULT.inertia_ratio:.2f}",
        )
    axes[0].set_ylabel(r"control energy $\int u^2 dt$")
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    axes[0].set_title("LQR control effort vs inertia ratio (same tip IC)", fontweight="semibold")

    axes[1].plot(ratios, peak, color="#4a5759", lw=2.0, marker="o", ms=4, label=r"peak $|u|$")
    axes[1].axvline(SILVER_INERTIA_RATIO, color="#2a6f6f", ls="--", lw=1.4)
    axes[1].axhline(DEFAULT.u_max, color="#a33", ls="--", lw=1.0, alpha=0.7, label=rf"$u_{{\max}}={DEFAULT.u_max}$")
    axes[1].set_xlabel(r"inertia ratio $I_2 / I_1$")
    axes[1].set_ylabel(r"peak $|u|$ [N·m]")
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_reachable_tip_sets(out_path: Path, energy: float = 0.01) -> None:
    """Map energy-budget reachable tip states (zero-rate slice) for several I ratios.

    ``energy`` is ∫u²; E=0.01 keeps angles near the linearization regime while
    preserving relative ellipse shapes/areas across ratios.
    """
    configs = [
        (1.05, "#adb5bd", r"$I_2/I_1\approx 1$ (thin)"),
        (2.0, "#6c757d", r"$I_2/I_1=2$"),
        (SILVER_INERTIA_RATIO, "#2a6f6f", rf"this plant $I_2/I_1\approx{SILVER_INERTIA_RATIO:.2f}$"),
        (12.0, "#2f3e46", r"$I_2/I_1=12$"),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    fig.patch.set_facecolor("#f7f6f3")
    ax.set_facecolor("#f7f6f3")
    ax.grid(True, alpha=0.25)
    ax.set_aspect("equal", adjustable="box")

    for ratio, color, label in configs:
        q1, q2 = zero_rate_reachable_tips(float(ratio), energy=energy)
        if len(q1) < 2:
            ax.plot([0], [0], "o", color=color, ms=4, label=label)
            continue
        x_deg = np.rad2deg(q1)
        y_deg = np.rad2deg(q2)
        # Fill only silver / plant so nested outlines stay readable
        if abs(ratio - SILVER_INERTIA_RATIO) < 1e-9:
            ax.fill(x_deg, y_deg, color=color, alpha=0.10, linewidth=0)
        ax.plot(x_deg, y_deg, color=color, lw=2.0, label=label)

    ax.axhline(0.0, color="#bbb", lw=0.8)
    ax.axvline(0.0, color="#bbb", lw=0.8)
    ax.set_xlabel(r"tip_x [deg]  (rates $=0$)")
    ax.set_ylabel(r"tip_y [deg]  (rates $=0$)")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title(
        rf"Reachable tip plane  ($\int u^2\leq{energy:g}$, zero-rate slice of $X$)",
        fontweight="semibold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_ratio_compare(traj_sym, traj_asym, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    fig.patch.set_facecolor("#f7f6f3")
    for ax in axes:
        ax.set_facecolor("#f7f6f3")
        ax.grid(True, alpha=0.25)

    tip_s = np.rad2deg(np.hypot(traj_sym.x[:, 0], traj_sym.x[:, 1]))
    tip_a = np.rad2deg(np.hypot(traj_asym.x[:, 0], traj_asym.x[:, 1]))

    label_sym = r"$I_2/I_1=1$ (LQR CARE failed → open-loop)" if np.allclose(traj_sym.u, 0.0) else r"LQR, $I_2/I_1=1$"
    axes[0].plot(traj_sym.t, tip_s, color="#6c757d", label=label_sym)
    axes[0].plot(
        traj_asym.t,
        tip_a,
        color="#c36f2d",
        label=rf"LQR, $I_2/I_1\approx{DEFAULT.inertia_ratio:.2f}$",
    )
    axes[0].set_ylabel("|tip| [deg]")
    axes[0].legend(frameon=False, loc="upper right")

    axes[1].plot(traj_sym.t, traj_sym.u, color="#6c757d", alpha=0.8)
    axes[1].plot(traj_asym.t, traj_asym.u, color="#c36f2d")
    axes[1].set_ylabel("torque [N·m]")
    axes[1].set_xlabel("time [s]")

    fig.suptitle(
        "Same IC — symmetric inertia breaks LQR design; asymmetric recovers",
        fontsize=12,
        fontweight="semibold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def closed_loop_for_ratio(ratio: float, tip_x0: float, tip_y0: float, duration: float):
    params = plant_with_ratio(ratio)
    A, B = linearize(params)
    meta = analyze_ratio(ratio)
    try:
        K = design(A, B)["K"]
        lqr_ok = True
    except Exception as exc:  # CARE can fail when the ratio destroys stabilizability numerics
        K = None
        lqr_ok = False
        meta = {**meta, "lqr_error": str(exc)}
    traj = rollout(
        duration=duration,
        tip_x0=tip_x0,
        tip_y0=tip_y0,
        K=K,
        params=params,
    )
    meta["lqr_ok"] = lqr_ok
    return traj, meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4 inertia / controllability analysis")
    parser.add_argument("--tip-x0", type=float, default=0.10)
    parser.add_argument("--tip-y0", type=float, default=-0.07)
    parser.add_argument("--duration", type=float, default=4.0)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"silver ratio δ_s = {SILVER_RATIO:.6f}")
    print(f"silver inertia ratio (1+√2)² = {SILVER_INERTIA_RATIO:.6f}")
    print(f"this plant I2/I1 = {DEFAULT.inertia_ratio:.6f}")

    rows = sweep_ratios()
    # peak of paper volume in the sweep
    best = max(rows, key=lambda r: r["paper_vol"])
    print(
        f"sweep peak paper vol at I2/I1 = {best['ratio']:.3f} "
        f"(π_slow/π_fast = {best['pi_ratio']:.3f})"
    )

    out_sweep = RESULTS_DIR / "phase4_controllability_vs_ratio.png"
    plot_controllability_sweep(rows, out_sweep)
    print(f"wrote {out_sweep}")

    out_map = RESULTS_DIR / "phase4_reachable_tip_map.png"
    plot_reachable_tip_sets(out_map)
    print(f"wrote {out_map}")

    traj1, meta1 = closed_loop_for_ratio(1.0, args.tip_x0, args.tip_y0, args.duration)
    traj6, meta6 = closed_loop_for_ratio(DEFAULT.inertia_ratio, args.tip_x0, args.tip_y0, args.duration)

    def _tip_final(tr):
        return float(np.rad2deg(np.hypot(tr.x[-1, 0], tr.x[-1, 1])))

    print(
        f"ratio=1:   rank={meta1['rank']}/5  lqr_ok={meta1.get('lqr_ok')}  "
        f"fell={traj1.fell}  final|tip|={_tip_final(traj1):.2f}°"
    )
    if meta1.get("lqr_error"):
        print(f"  LQR design failed: {meta1['lqr_error']}")
    print(
        f"ratio={DEFAULT.inertia_ratio:.2f}:  rank={meta6['rank']}/5  lqr_ok={meta6.get('lqr_ok')}  "
        f"fell={traj6.fell}  final|tip|={_tip_final(traj6):.2f}°"
    )

    out_cmp = RESULTS_DIR / "phase4_ratio_compare.png"
    plot_ratio_compare(traj1, traj6, out_cmp)
    print(f"wrote {out_cmp}")

    print("closed-loop effort sweep (LQR redesigned per ratio):")
    effort_ratios = np.array(
        [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, SILVER_INERTIA_RATIO, 7.0, 8.0, 10.0, 12.0]
    )
    effort_rows = sweep_effort(effort_ratios, args.tip_x0, args.tip_y0, args.duration)
    out_eff = RESULTS_DIR / "phase4_effort_vs_ratio.png"
    plot_effort_sweep(effort_rows, out_eff)
    print(f"wrote {out_eff}")

    ok_rows = [r for r in effort_rows if r["lqr_ok"] and not r["fell"]]
    if ok_rows:
        best_e = min(ok_rows, key=lambda r: r["energy"])
        print(
            f"lowest energy among successful ratios: I2/I1={best_e['ratio']:.3f}  "
            f"E={best_e['energy']:.4f}"
        )

    # Success: asymmetric recovers, and silver neighborhood is near our design
    ok_asym = (not traj6.fell) and meta6["rank"] == 5
    near_silver = abs(DEFAULT.inertia_ratio - SILVER_INERTIA_RATIO) < 0.5
    return 0 if ok_asym and near_silver else 1


if __name__ == "__main__":
    raise SystemExit(main())
