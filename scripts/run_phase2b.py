#!/usr/bin/env python3
"""Phase 2b: NMPC min-effort recovery vs LQR-only on a large tip IC."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.cbf_qp import SafetyLimits  # noqa: E402
from one_wheel_cubli.lqr_design import design, design_recovery  # noqa: E402
from one_wheel_cubli.params import DEFAULT  # noqa: E402
from one_wheel_cubli.paths import RESULTS_DIR  # noqa: E402
from one_wheel_cubli.plant import linearize, load_model, rk4_step, sync_mujoco  # noqa: E402
from one_wheel_cubli.recovery import HybridController, tip_norm  # noqa: E402
from one_wheel_cubli.viz import _annotate_frame  # noqa: E402


def ic_from_tip_deg(tip_deg: float) -> tuple[float, float]:
    r = np.deg2rad(tip_deg)
    tip_x0, tip_y0 = 0.6 * r, -0.4 * r
    n = np.hypot(tip_x0, tip_y0)
    return float(tip_x0 / n * r), float(tip_y0 / n * r)


def rollout_lqr(K, tip_x0, tip_y0, duration, dt):
    x = np.array([tip_x0, tip_y0, 0.0, 0.0, 0.0])
    t, tips, us, modes = [], [], [], []
    for i in range(int(duration / dt)):
        u = float(np.clip((-K @ x).ravel()[0], -DEFAULT.u_max, DEFAULT.u_max))
        t.append(i * dt)
        tips.append(tip_norm(x))
        us.append(u)
        modes.append("lqr")
        x = rk4_step(x, u, dt, DEFAULT)
        # True fall: tip disk beyond ~80° (recovery may transiently exceed 50°)
        if tip_norm(x) > np.deg2rad(80.0):
            return {
                "t": np.asarray(t),
                "tip": np.asarray(tips),
                "u": np.asarray(us),
                "mode": modes,
                "fell": True,
                "final": tip_norm(x),
            }
    return {
        "t": np.asarray(t),
        "tip": np.asarray(tips),
        "u": np.asarray(us),
        "mode": modes,
        "fell": False,
        "final": tip_norm(x),
    }


def rollout_hybrid(ctrl: HybridController, tip_x0, tip_y0, duration, dt):
    x = np.array([tip_x0, tip_y0, 0.0, 0.0, 0.0])
    ctrl.reset(x)
    t, tips, us, modes, filt = [], [], [], [], []
    for i in range(int(duration / dt)):
        out = ctrl.command(x)
        t.append(i * dt)
        tips.append(tip_norm(x))
        us.append(out["u"])
        modes.append(out["mode"])
        filt.append(out["filter_active"])
        x = rk4_step(x, out["u"], dt, DEFAULT)
        if tip_norm(x) > np.deg2rad(80.0):
            return {
                "t": np.asarray(t),
                "tip": np.asarray(tips),
                "u": np.asarray(us),
                "mode": modes,
                "filt": np.asarray(filt),
                "fell": True,
                "final": tip_norm(x),
            }
    return {
        "t": np.asarray(t),
        "tip": np.asarray(tips),
        "u": np.asarray(us),
        "mode": modes,
        "filt": np.asarray(filt),
        "fell": False,
        "final": tip_norm(x),
    }


def plot_compare(base, hyb, tip_deg, out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    fig.patch.set_facecolor("#f7f6f3")
    for ax in axes:
        ax.set_facecolor("#f7f6f3")
        ax.grid(True, alpha=0.25)

    axes[0].plot(base["t"], np.rad2deg(base["tip"]), color="#6c757d", label="LQR only")
    axes[0].plot(hyb["t"], np.rad2deg(hyb["tip"]), color="#c36f2d", label="NMPC → LQR")
    axes[0].axhline(16.0, color="#2f3e46", ls="--", lw=1, label="catch 16°")
    axes[0].set_ylabel("|tip| [deg]")
    axes[0].legend(frameon=False, loc="upper right")

    axes[1].plot(base["t"], base["u"], color="#6c757d", alpha=0.7)
    axes[1].plot(hyb["t"], hyb["u"], color="#c36f2d")
    axes[1].set_ylabel("torque [N·m]")

    mode_y = np.array([0.0 if m == "recover" else 1.0 for m in hyb["mode"]])
    axes[2].step(hyb["t"], mode_y, color="#2f3e46", where="post")
    axes[2].set_yticks([0, 1], ["recover", "balance"])
    axes[2].set_ylabel("mode")
    axes[2].set_xlabel("time [s]")

    fig.suptitle(
        f"Phase 2b — large tip ({tip_deg:g}°) recovery",
        fontsize=13,
        fontweight="semibold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _append_frame(
    *,
    frames,
    renderer,
    model,
    data,
    cam,
    x,
    wheel_angle,
    tip_hist,
    hist_len,
    u,
    subtitle,
    filter_active=False,
    state_override=None,
    u_gauge_max=None,
):
    sync_mujoco(model, data, x, wheel_angle)
    renderer.update_scene(data, camera=cam)
    tip = (float(np.rad2deg(x[0])), float(np.rad2deg(x[1])))
    tip_hist.append(tip)
    del tip_hist[:-hist_len]
    frames.append(
        _annotate_frame(
            renderer.render().copy(),
            tip_deg=tip,
            wheel_rps=float(x[4]),
            torque=u,
            u_max=u_gauge_max if u_gauge_max is not None else DEFAULT.u_max,
            tip_hist_deg=np.asarray(tip_hist, dtype=float),
            subtitle=subtitle,
            filter_active=filter_active,
            state_override=state_override,
        )
    )


def render_phase2b_gif(
    ctrl: HybridController,
    tip_x0,
    tip_y0,
    duration,
    out_path: Path,
    hold_s: float = 1.25,
    settle_s: float = 1.0,
) -> Path:
    """Hero clip: dwell at large tip → recover → brief upright settle."""
    import imageio.v2 as imageio

    model, data = load_model()
    model.vis.quality.offsamples = 8
    model.vis.quality.shadowsize = 4096
    renderer = mujoco.Renderer(model, height=720, width=960)
    if hasattr(renderer, "enable_shadows"):
        renderer.enable_shadows = True

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth = 132
    cam.elevation = -24
    cam.distance = 0.58
    cam.lookat[:] = np.array([0.0, 0.0, 0.18])

    dt = 0.001
    fps = 24
    frame_every = max(1, int(round(1.0 / (fps * dt))))
    x = np.array([tip_x0, tip_y0, 0.0, 0.0, 0.0])
    ctrl.reset(x)
    tip_hist: list = []
    frames: list = []
    wheel_angle = 0.0
    hist_len = int(2.0 * fps)

    hold_steps = max(0, int(round(hold_s / dt)))
    total_motion = max(1, int(duration / dt))
    # Slow orbit across hold + recover + settle
    total_viz = hold_steps + total_motion + max(0, int(round(settle_s / dt)))
    frame_i = 0

    def _cam_step() -> None:
        nonlocal frame_i
        cam.azimuth = 118 + 28 * (frame_i / max(total_viz - 1, 1))
        frame_i += 1

    # --- Hold at large tip (frozen pose) so the lean reads clearly ---
    for i in range(hold_steps):
        if i % frame_every == 0:
            _cam_step()
            _append_frame(
                frames=frames,
                renderer=renderer,
                model=model,
                data=data,
                cam=cam,
                x=x,
                wheel_angle=wheel_angle,
                tip_hist=tip_hist,
                hist_len=hist_len,
                u=0.0,
                subtitle="large tip held  ·  then recover → LQR",
                state_override=("Hold", (120, 120, 125)),
            )

    # --- High-authority recovery → LQR ---
    settled_steps = 0
    settle_need = max(0, int(round(settle_s / dt)))
    for i in range(total_motion):
        out = ctrl.command(x)
        u = out["u"]
        x = rk4_step(x, u, dt, DEFAULT)
        wheel_angle += x[4] * dt

        if i % frame_every == 0:
            _cam_step()
            mode = out["mode"]
            if mode == "recover":
                subtitle = "NMPC min-effort  ·  catch → LQR"
                state_override = ("Recover", (180, 110, 55))
            elif out["filter_active"]:
                subtitle = "LQR balance  ·  safety filter active"
                state_override = ("Filter", (46, 107, 122))
            else:
                subtitle = "LQR balance  ·  after recovery handoff"
                state_override = None
            _append_frame(
                frames=frames,
                renderer=renderer,
                model=model,
                data=data,
                cam=cam,
                x=x,
                wheel_angle=wheel_angle,
                tip_hist=tip_hist,
                hist_len=hist_len,
                u=u,
                subtitle=subtitle,
                filter_active=out["filter_active"],
                state_override=state_override,
                u_gauge_max=ctrl.recovery.u_recover if mode == "recover" else DEFAULT.u_max,
            )

        if tip_norm(x) > np.deg2rad(80.0):
            break

        # After handoff and near upright, count settle time then stop
        if out["mode"] == "balance" and tip_norm(x) < np.deg2rad(2.0):
            settled_steps += 1
            if settled_steps >= settle_need:
                break
        else:
            settled_steps = 0

    # Extra upright dwell if we exited early on fall / short settle
    for i in range(max(0, settle_need - settled_steps)):
        if tip_norm(x) > np.deg2rad(5.0):
            break
        out = ctrl.command(x)
        u = out["u"]
        x = rk4_step(x, u, dt, DEFAULT)
        wheel_angle += x[4] * dt
        if i % frame_every == 0:
            _cam_step()
            _append_frame(
                frames=frames,
                renderer=renderer,
                model=model,
                data=data,
                cam=cam,
                x=x,
                wheel_angle=wheel_angle,
                tip_hist=tip_hist,
                hist_len=hist_len,
                u=u,
                subtitle="upright  ·  LQR holding",
                filter_active=out["filter_active"],
            )

    renderer.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, frames, fps=fps, loop=0)
    try:
        imageio.mimsave(out_path.with_suffix(".mp4"), frames, fps=fps, codec="libx264", quality=8)
    except Exception:
        pass
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2b NMPC recovery demo")
    parser.add_argument("--tip-deg", type=float, default=28.0, help="Initial |tip| in degrees")
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--hold-s", type=float, default=1.25, help="GIF: freeze at large tip before recover")
    parser.add_argument("--settle-s", type=float, default=1.0, help="GIF: upright dwell after catch")
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--no-filter", action="store_true", help="Disable Phase-2a filter in balance mode")
    args = parser.parse_args()

    tip_x0, tip_y0 = ic_from_tip_deg(args.tip_deg)
    A, B = linearize(DEFAULT)
    lqr_out = design(A, B)
    K = lqr_out["K"]
    P = lqr_out["P"]
    K_warm = design_recovery(A, B)
    safety = None if args.no_filter else SafetyLimits()
    ctrl = HybridController(K=K, K_warm=K_warm, P_term=P, safety=safety)

    base = rollout_lqr(K, tip_x0, tip_y0, args.duration, 0.001)
    hyb = rollout_hybrid(ctrl, tip_x0, tip_y0, args.duration, 0.001)

    print(f"IC |tip|={args.tip_deg:g}°  ({tip_x0:+.3f}, {tip_y0:+.3f})")
    print(
        f"LQR only:  fell={base['fell']}  peak={np.rad2deg(base['tip'].max()):.1f}°  "
        f"final={np.rad2deg(base['final']):.1f}°"
    )
    print(
        f"Hybrid:    fell={hyb['fell']}  peak={np.rad2deg(hyb['tip'].max()):.1f}°  "
        f"final={np.rad2deg(hyb['final']):.1f}°"
    )
    if not hyb["fell"]:
        # first time in balance mode
        for i, m in enumerate(hyb["mode"]):
            if m == "balance":
                print(f"handoff to LQR at t={hyb['t'][i]:.2f}s  |tip|={np.rad2deg(hyb['tip'][i]):.1f}°")
                break

    out = RESULTS_DIR / "phase2b_recovery_compare.png"
    plot_compare(base, hyb, args.tip_deg, out)
    print(f"wrote {out}")

    if args.gif:
        ctrl2 = HybridController(K=K, K_warm=K_warm, P_term=P, safety=safety)
        gif = render_phase2b_gif(
            ctrl2,
            tip_x0,
            tip_y0,
            args.duration,
            RESULTS_DIR / "phase2b_recovery.gif",
            hold_s=args.hold_s,
            settle_s=args.settle_s,
        )
        print(f"wrote {gif}")

    return 0 if (not hyb["fell"] and base["fell"]) else (0 if not hyb["fell"] else 1)


if __name__ == "__main__":
    raise SystemExit(main())
