"""Open- and closed-loop rollouts on the analytical plant."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import DEFAULT, PlantParams
from .plant import rk4_step


@dataclass
class Trajectory:
    t: np.ndarray
    x: np.ndarray
    u: np.ndarray
    wheel_angle: np.ndarray
    fell: bool


def rollout(
    duration: float = 4.0,
    tip_x0: float = 0.08,
    tip_y0: float = -0.05,
    K: np.ndarray | None = None,
    dt: float = 0.001,
    params: PlantParams = DEFAULT,
) -> Trajectory:
    n_steps = int(duration / dt)
    t = np.zeros(n_steps)
    x_hist = np.zeros((n_steps, 5))
    u_hist = np.zeros(n_steps)
    ang_hist = np.zeros(n_steps)

    x = np.array([tip_x0, tip_y0, 0.0, 0.0, 0.0], dtype=float)
    wheel_angle = 0.0
    fell = False

    for i in range(n_steps):
        if K is None:
            u = 0.0
        else:
            u = float((-K @ x).ravel()[0])
            u = float(np.clip(u, -params.u_max, params.u_max))

        t[i] = i * dt
        x_hist[i] = x
        u_hist[i] = u
        ang_hist[i] = wheel_angle

        x = rk4_step(x, u, dt, params)
        wheel_angle += x[4] * dt  # use updated speed (semi-implicit OK for viz)

        if abs(x[0]) > 0.75 or abs(x[1]) > 0.75:
            fell = True
            t = t[: i + 1]
            x_hist = x_hist[: i + 1]
            u_hist = u_hist[: i + 1]
            ang_hist = ang_hist[: i + 1]
            break

    return Trajectory(t=t, x=x_hist, u=u_hist, wheel_angle=ang_hist, fell=fell)
