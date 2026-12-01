#!/usr/bin/env python3
"""Render a still of the architecture viz for quick visual QA."""

from __future__ import annotations

import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_wheel_cubli.params import DEFAULT  # noqa: E402
from one_wheel_cubli.paths import RESULTS_DIR  # noqa: E402
from one_wheel_cubli.plant import load_model, sync_mujoco  # noqa: E402
from one_wheel_cubli.viz import _annotate_frame  # noqa: E402


def main() -> None:
    model, data = load_model()
    model.vis.quality.offsamples = 8
    model.vis.quality.shadowsize = 4096

    x = np.array([0.05, -0.03, 0.0, 0.0, 0.0])
    sync_mujoco(model, data, x, wheel_angle=0.7)

    renderer = mujoco.Renderer(model, height=720, width=960)
    if hasattr(renderer, "enable_shadows"):
        renderer.enable_shadows = True

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth = 128
    cam.elevation = -24
    cam.distance = 0.58
    cam.lookat[:] = np.array([0.0, 0.0, 0.18])

    renderer.update_scene(data, camera=cam)
    tip = (float(np.rad2deg(x[0])), float(np.rad2deg(x[1])))
    # Fake short sparkline so the still matches GIF HUD layout
    t = np.linspace(0, 1, 24)
    hist = np.column_stack([tip[0] * (1 - 0.7 * t), tip[1] * (1 - 0.7 * t)])
    rgb = _annotate_frame(
        renderer.render().copy(),
        tip_deg=tip,
        wheel_rps=0.0,
        torque=0.85,
        u_max=DEFAULT.u_max,
        tip_hist_deg=hist,
    )
    renderer.close()

    out = RESULTS_DIR / "phase1_architecture.png"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(out, rgb)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
