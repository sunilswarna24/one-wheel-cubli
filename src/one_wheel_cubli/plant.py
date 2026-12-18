"""Analytical one-wheel plant + MuJoCo kinematic puppet for rendering."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .params import DEFAULT, PlantParams
from .paths import MODEL_PATH

if TYPE_CHECKING:
    import mujoco

STATE_DIM = 5  # tip_x, tip_y, tip_x_dot, tip_y_dot, wheel_dot
CTRL_DIM = 1


def load_model(model_path=None) -> tuple["mujoco.MjModel", "mujoco.MjData"]:
    import mujoco

    path = str(model_path or MODEL_PATH)
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)
    return model, data


def joint_ids(model: "mujoco.MjModel") -> dict[str, int]:
    import mujoco

    names = ("tip_x", "tip_y", "wheel")
    return {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names}


def linearize(params: PlantParams = DEFAULT) -> tuple[np.ndarray, np.ndarray]:
    """Linearize upright: sin(q)≈q, ω≈0 (no gyroscopics)."""
    p = params
    mgr = p.m * p.g * p.r
    A = np.array(
        [
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [mgr / p.I1, 0.0, -p.b_tip / p.I1, 0.0, 0.0],
            [0.0, mgr / p.I2, 0.0, -p.b_tip / p.I2, 0.0],
            [0.0, 0.0, 0.0, 0.0, -p.b_wheel / p.Iw],
        ]
    )
    B = np.array(
        [
            [0.0],
            [0.0],
            [-p.c_alpha / p.I1],
            [-p.s_alpha / p.I2],
            [1.0 / p.Iw],
        ]
    )
    return A, B


def dynamics(x: np.ndarray, u: float, params: PlantParams = DEFAULT) -> np.ndarray:
    """Nonlinear tip model with sin(·); reaction-wheel torque along (cα, sα).

    Controllers are responsible for saturating u (so recovery can use a higher cap).
    """
    p = params
    tip_x, tip_y, tip_x_dot, tip_y_dot, wheel_dot = x
    tau = float(u)
    mgr = p.m * p.g * p.r

    tip_x_acc = (mgr * np.sin(tip_x) - p.b_tip * tip_x_dot - p.c_alpha * tau) / p.I1
    tip_y_acc = (mgr * np.sin(tip_y) - p.b_tip * tip_y_dot - p.s_alpha * tau) / p.I2
    wheel_acc = (tau - p.b_wheel * wheel_dot) / p.Iw

    return np.array([tip_x_dot, tip_y_dot, tip_x_acc, tip_y_acc, wheel_acc], dtype=float)


def rk4_step(x: np.ndarray, u: float, dt: float, params: PlantParams = DEFAULT) -> np.ndarray:
    k1 = dynamics(x, u, params)
    k2 = dynamics(x + 0.5 * dt * k1, u, params)
    k3 = dynamics(x + 0.5 * dt * k2, u, params)
    k4 = dynamics(x + dt * k3, u, params)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def sync_mujoco(
    model: "mujoco.MjModel",
    data: "mujoco.MjData",
    x: np.ndarray,
    wheel_angle: float,
) -> None:
    """Write analytical state into MuJoCo for rendering only."""
    import mujoco

    ids = joint_ids(model)
    data.qpos[ids["tip_x"]] = x[0]
    data.qpos[ids["tip_y"]] = x[1]
    data.qpos[ids["wheel"]] = wheel_angle
    data.qvel[ids["tip_x"]] = x[2]
    data.qvel[ids["tip_y"]] = x[3]
    data.qvel[ids["wheel"]] = x[4]
    mujoco.mj_forward(model, data)
