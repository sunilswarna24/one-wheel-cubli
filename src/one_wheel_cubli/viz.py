"""Plots + studio MuJoCo GIF with interactive HUD overlays."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .params import DEFAULT, PlantParams
from .paths import RESULTS_DIR
from .plant import load_model, rk4_step, sync_mujoco
from .simulate import Trajectory


def plot_recovery(traj: Trajectory, out_path: Path | None = None) -> Path:
    out = out_path or (RESULTS_DIR / "phase1_recovery.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    fig.patch.set_facecolor("#f7f6f3")
    for ax in axes:
        ax.set_facecolor("#f7f6f3")
        ax.grid(True, alpha=0.25)

    axes[0].plot(traj.t, np.rad2deg(traj.x[:, 0]), color="#2f3e46", label="tip_x")
    axes[0].plot(traj.t, np.rad2deg(traj.x[:, 1]), color="#c36f2d", label="tip_y")
    axes[0].set_ylabel("tip [deg]")
    axes[0].legend(frameon=False, loc="upper right")

    axes[1].plot(traj.t, traj.x[:, 4], color="#4a5759")
    axes[1].set_ylabel("wheel speed [rad/s]")

    axes[2].plot(traj.t, traj.u, color="#1c1c1c")
    axes[2].set_ylabel("torque [N·m]")
    axes[2].set_xlabel("time [s]")

    title = "One-Wheel Cubli — closed-loop recovery" if not traj.fell else "One-Wheel Cubli — fell"
    fig.suptitle(title, fontsize=13, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("segoeui.ttf", "SegoeUI.ttf", "calibri.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _text_w(font: ImageFont.ImageFont, text: str) -> int:
    if hasattr(font, "getlength"):
        return int(font.getlength(text))
    box = font.getbbox(text) if hasattr(font, "getbbox") else (0, 0, 8 * len(text), 12)
    return int(box[2] - box[0])


def _round_rect(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill, radius: int = 8) -> None:
    try:
        draw.rounded_rectangle(box, radius=radius, fill=fill)
    except Exception:
        draw.rectangle(box, fill=fill)


def balance_state(
    tip_deg: tuple[float, float],
    filter_active: bool = False,
) -> tuple[str, tuple[int, int, int]]:
    tip_norm = float(np.hypot(tip_deg[0], tip_deg[1]))
    if filter_active:
        return "Filter", (46, 107, 122)
    if tip_norm < 1.0:
        return "Balanced", (46, 130, 118)
    if tip_norm > 40.0:
        return "Falling", (160, 70, 62)
    return "Recovering", (180, 110, 55)


def _annotate_frame(
    rgb: np.ndarray,
    tip_deg: tuple[float, float],
    wheel_rps: float,
    torque: float = 0.0,
    u_max: float = 1.2,
    tip_hist_deg: np.ndarray | None = None,
    *,
    subtitle: str | None = None,
    filter_active: bool = False,
    omega_max: float | None = None,
    state_override: tuple[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Minimal studio HUD: title block + one metrics card (shared Phase 1/2 layout)."""
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    m = 24  # outer margin

    font_title = _font(26)
    font_sub = _font(14)
    font_label = _font(12)
    font_value = _font(18)
    font_state = _font(13)

    # --- Left title (no full-width bar) ---
    title = "One-Wheel Cubli"
    sub = subtitle or "Corner balance  ·  one wheel  ·  I₂/I₁ ≈ 5.83"
    # Soft scrim behind title for readability on bright floors
    tw = max(_text_w(font_title, title), _text_w(font_sub, sub))
    _round_rect(draw, (m - 8, m - 6, m + tw + 14, m + 58), (255, 255, 255, 170), radius=10)
    draw.text((m, m), title, font=font_title, fill=(32, 34, 36, 255))
    draw.text((m, m + 32), sub, font=font_sub, fill=(90, 94, 98, 255))

    # Quiet color key (dots, not badges)
    key_y = m + 64
    for label, color in (
        ("mass", (46, 107, 122)),
        ("wheel", (199, 117, 61)),
        ("pivot", (90, 92, 96)),
    ):
        draw.ellipse((m, key_y + 3, m + 8, key_y + 11), fill=color + (255,))
        draw.text((m + 14, key_y), label, font=font_label, fill=(90, 94, 98, 255))
        key_y += 18

    # --- Bottom-right metrics card ---
    panel_w, panel_h = 268, 196
    px0, py0 = w - panel_w - m, h - panel_h - m
    px1, py1 = px0 + panel_w, py0 + panel_h
    pad = 18

    _round_rect(draw, (px0, py0, px1, py1), (255, 255, 255, 210), radius=12)
    # hairline border
    try:
        draw.rounded_rectangle((px0, py0, px1, py1), radius=12, outline=(0, 0, 0, 28), width=1)
    except Exception:
        pass

    if state_override is not None:
        state, state_rgb = state_override
    else:
        state, state_rgb = balance_state(tip_deg, filter_active=filter_active)
    tip_norm = float(np.hypot(tip_deg[0], tip_deg[1]))

    # Row 1: state pill + primary tip metric
    pill_w = _text_w(font_state, state) + 20
    _round_rect(
        draw,
        (px0 + pad, py0 + pad, px0 + pad + pill_w, py0 + pad + 24),
        state_rgb + (235,),
        radius=12,
    )
    draw.text((px0 + pad + 10, py0 + pad + 4), state, font=font_state, fill=(255, 255, 255, 255))

    tip_str = f"{tip_norm:.1f}°"
    draw.text(
        (px1 - pad - _text_w(font_value, tip_str), py0 + pad + 2),
        tip_str,
        font=font_value,
        fill=(32, 34, 36, 255),
    )
    draw.text(
        (px1 - pad - _text_w(font_label, "|tip|") - _text_w(font_value, tip_str) - 8, py0 + pad + 7),
        "|tip|",
        font=font_label,
        fill=(120, 124, 128, 255),
    )

    # Divider
    div_y = py0 + pad + 36
    draw.line((px0 + pad, div_y, px1 - pad, div_y), fill=(0, 0, 0, 20), width=1)

    # Row 2: torque
    ty = div_y + 12
    draw.text((px0 + pad, ty), "Torque", font=font_label, fill=(120, 124, 128, 255))
    tval = f"{torque:+.2f} N·m"
    if abs(torque) >= 0.95 * u_max:
        tval += "  sat"
    draw.text(
        (px1 - pad - _text_w(font_label, tval), ty),
        tval,
        font=font_label,
        fill=(32, 34, 36, 255),
    )

    bar_x0, bar_y0 = px0 + pad, ty + 20
    bar_x1, bar_y1 = px1 - pad, ty + 30
    _round_rect(draw, (bar_x0, bar_y0, bar_x1, bar_y1), (230, 232, 234, 255), radius=5)
    mid = (bar_x0 + bar_x1) // 2
    draw.line((mid, bar_y0 + 1, mid, bar_y1 - 1), fill=(170, 174, 178, 255), width=1)

    u_ratio = float(np.clip(torque / max(u_max, 1e-6), -1.0, 1.0))
    fill_x = int(mid + u_ratio * ((bar_x1 - mid) if u_ratio >= 0 else (mid - bar_x0)))
    left, right = (mid, fill_x) if fill_x >= mid else (fill_x, mid)
    if right - left >= 1:
        fill = (160, 70, 62, 230) if abs(u_ratio) > 0.95 else (180, 110, 55, 230)
        draw.rectangle((left, bar_y0 + 2, right, bar_y1 - 2), fill=fill)

    # Row 3: sparkline header
    sy = bar_y1 + 14
    draw.text((px0 + pad, sy), "Tip", font=font_label, fill=(120, 124, 128, 255))
    # tiny legend
    lx = px0 + pad + 36
    draw.line((lx, sy + 8, lx + 14, sy + 8), fill=(90, 94, 98, 255), width=2)
    draw.text((lx + 18, sy), "x", font=font_label, fill=(120, 124, 128, 255))
    lx2 = lx + 36
    draw.line((lx2, sy + 8, lx2 + 14, sy + 8), fill=(180, 110, 55, 255), width=2)
    draw.text((lx2 + 18, sy), "y", font=font_label, fill=(120, 124, 128, 255))

    if omega_max is not None:
        wheel_str = f"ω {wheel_rps:+.1f}/{omega_max:.0f}"
    else:
        wheel_str = f"ω {wheel_rps:+.0f}"
    draw.text(
        (px1 - pad - _text_w(font_label, wheel_str), sy),
        wheel_str,
        font=font_label,
        fill=(120, 124, 128, 255),
    )

    spark_x0, spark_y0 = px0 + pad, sy + 18
    spark_x1, spark_y1 = px1 - pad, py1 - pad
    _round_rect(draw, (spark_x0, spark_y0, spark_x1, spark_y1), (245, 246, 247, 255), radius=6)

    hist = tip_hist_deg if tip_hist_deg is not None else np.array([[tip_deg[0], tip_deg[1]]], dtype=float)
    if hist.ndim == 1:
        hist = hist.reshape(1, 2)
    if len(hist) >= 2:
        ymin = min(-4.0, float(np.min(hist)) - 0.8)
        ymax = max(4.0, float(np.max(hist)) + 0.8)
        if abs(ymax - ymin) < 1e-3:
            ymax = ymin + 1.0

        def _pt(i: int, val: float) -> tuple[int, int]:
            t = i / max(len(hist) - 1, 1)
            x = int(spark_x0 + 6 + t * (spark_x1 - spark_x0 - 12))
            y = int(spark_y1 - 5 - (val - ymin) / (ymax - ymin) * (spark_y1 - spark_y0 - 10))
            return x, y

        if ymin < 0.0 < ymax:
            z = _pt(0, 0.0)[1]
            draw.line((spark_x0 + 4, z, spark_x1 - 4, z), fill=(0, 0, 0, 28), width=1)

        for col, color in ((0, (70, 74, 78, 255)), (1, (180, 110, 55, 255))):
            pts = [_pt(i, float(hist[i, col])) for i in range(len(hist))]
            if len(pts) >= 2:
                draw.line(pts, fill=color, width=2)

    return np.asarray(img)


def render_gif(
    K: np.ndarray,
    out_path: Path | None = None,
    duration: float = 4.0,
    tip_x0: float = 0.06,
    tip_y0: float = -0.04,
    fps: int = 24,
    width: int = 960,
    height: int = 720,
    dt: float = 0.001,
    params: PlantParams = DEFAULT,
    sparkline_seconds: float = 2.0,
    *,
    use_cbf: bool = False,
    safety_limits=None,
    subtitle: str | None = None,
) -> Path:
    from .cbf_qp import SafetyLimits, filter_torque

    lim = safety_limits if safety_limits is not None else SafetyLimits()
    if out_path is None:
        out = RESULTS_DIR / ("phase2_balance.gif" if use_cbf else "phase1_balance.gif")
    else:
        out = out_path
    out.parent.mkdir(parents=True, exist_ok=True)

    if subtitle is None and use_cbf:
        subtitle = f"LQR + safety filter  ·  ω ≤ {lim.omega_max:.0f}  ·  tip ≤ {np.rad2deg(lim.tip_max_rad):.0f}°"

    model, data = load_model()
    model.vis.quality.offsamples = 8
    model.vis.quality.shadowsize = 4096

    renderer = mujoco.Renderer(model, height=height, width=width)
    if hasattr(renderer, "enable_shadows"):
        renderer.enable_shadows = True

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth = 132
    cam.elevation = -24
    cam.distance = 0.58
    cam.lookat[:] = np.array([0.0, 0.0, 0.18])

    frame_every = max(1, int(round(1.0 / (fps * dt))))
    n_steps = int(duration / dt)
    hist_len = max(8, int(sparkline_seconds * fps))
    tip_hist: list[tuple[float, float]] = []
    frames: list[np.ndarray] = []

    x = np.array([tip_x0, tip_y0, 0.0, 0.0, 0.0], dtype=float)
    wheel_angle = 0.0

    for i in range(n_steps):
        u_star = float((-K @ x).ravel()[0])
        if use_cbf:
            out_f = filter_torque(x, u_star, params, lim)
            u = float(out_f["u"])
            filt_on = abs(u - u_star) > 1e-9
        else:
            u = float(np.clip(u_star, -params.u_max, params.u_max))
            filt_on = False

        x = rk4_step(x, u, dt, params)
        wheel_angle += x[4] * dt

        if i % frame_every == 0:
            progress = i / max(n_steps - 1, 1)
            cam.azimuth = 118 + 28 * progress
            sync_mujoco(model, data, x, wheel_angle)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render().copy()

            tip = (float(np.rad2deg(x[0])), float(np.rad2deg(x[1])))
            tip_hist.append(tip)
            if len(tip_hist) > hist_len:
                tip_hist = tip_hist[-hist_len:]

            frames.append(
                _annotate_frame(
                    rgb,
                    tip_deg=tip,
                    wheel_rps=float(x[4]),
                    torque=u,
                    u_max=params.u_max,
                    tip_hist_deg=np.asarray(tip_hist, dtype=float),
                    subtitle=subtitle,
                    filter_active=filt_on,
                    omega_max=float(lim.omega_max) if use_cbf else None,
                )
            )

        if abs(x[0]) > 0.75 or abs(x[1]) > 0.75:
            break

    renderer.close()
    imageio.mimsave(out, frames, fps=fps, loop=0)

    mp4 = out.with_suffix(".mp4")
    try:
        imageio.mimsave(mp4, frames, fps=fps, codec="libx264", quality=8)
        print(f"wrote {mp4}")
    except Exception:
        pass

    return out
