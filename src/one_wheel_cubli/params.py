"""Physical parameters for the Phase-1 analytical plant."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlantParams:
    m: float = 0.80          # body mass [kg]
    r: float = 0.05          # CoM height above pivot [m]
    g: float = 9.81
    I1: float = 0.0050       # tip-x inertia [kg·m²]  (fast / light axis)
    I2: float = 0.0300       # tip-y inertia [kg·m²]  (slow / heavy; I2/I1=6 ≈ (1+√2)²)
    Iw: float = 0.0040       # wheel spin inertia [kg·m²] (heavier → lower ω for same impulse)
    alpha: float = np.pi / 4 # wheel axis in tip plane [rad]
    b_tip: float = 0.003     # tip viscous damping [N·m·s/rad]
    b_wheel: float = 0.0008  # wheel viscous damping
    u_max: float = 1.2       # torque limit [N·m]

    @property
    def c_alpha(self) -> float:
        return float(np.cos(self.alpha))

    @property
    def s_alpha(self) -> float:
        return float(np.sin(self.alpha))

    @property
    def inertia_ratio(self) -> float:
        return self.I2 / self.I1


DEFAULT = PlantParams()
