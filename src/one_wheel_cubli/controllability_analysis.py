"""Inertia-ratio / timescale controllability analysis (One-Wheel Cubli idea).

Near upright, two tip channels share one input. Controllability improves when
the tip timescales differ. The silver-ratio note maximizes a unit-energy
reachable volume when π_slow/π_fast = 1+√2, i.e. I_heavy/I_light = (1+√2)².
"""

from __future__ import annotations

import numpy as np
from numpy.linalg import matrix_rank, svd

from .lqr_design import controllability_matrix
from .params import DEFAULT, PlantParams
from .plant import linearize

SILVER_RATIO = 1.0 + np.sqrt(2.0)
SILVER_INERTIA_RATIO = SILVER_RATIO**2  # ≈ 5.828


def tip_natural_rates(params: PlantParams = DEFAULT) -> tuple[float, float]:
    """π_i = sqrt(mgr / I_i)  (unstable tip rates, rad/s)."""
    mgr = params.m * params.g * params.r
    return float(np.sqrt(mgr / params.I1)), float(np.sqrt(mgr / params.I2))


def paper_volume_factor(pi1: float, pi2: float) -> float:
    """Proportional to vol(X) in Muehlebach's silver-ratio note (v1=v2=1).

    vol ~ [π1 π2 (π1-π2) / (π1+π2)]²   (absolute value on the difference).
    """
    a, b = abs(pi1), abs(pi2)
    if a > b:
        a, b = b, a
    if b < 1e-12:
        return 0.0
    return float(((a * b / 4.0) * (b - a) / (a + b)) ** 2)


def plant_with_ratio(ratio: float, base: PlantParams = DEFAULT) -> PlantParams:
    """Fix I1, set I2 = ratio * I1 (same m, r, alpha, wheel)."""
    return PlantParams(
        m=base.m,
        r=base.r,
        g=base.g,
        I1=base.I1,
        I2=base.I1 * float(ratio),
        Iw=base.Iw,
        alpha=base.alpha,
        b_tip=base.b_tip,
        b_wheel=base.b_wheel,
        u_max=base.u_max,
    )


def analyze_ratio(ratio: float, base: PlantParams = DEFAULT) -> dict:
    params = plant_with_ratio(ratio, base)
    A, B = linearize(params)
    C = controllability_matrix(A, B)
    s = svd(C, compute_uv=False)
    pi1, pi2 = tip_natural_rates(params)
    return {
        "ratio": float(ratio),
        "params": params,
        "A": A,
        "B": B,
        "rank": int(matrix_rank(C, tol=1e-8)),
        "pi1": pi1,
        "pi2": pi2,
        "pi_ratio": float(max(pi1, pi2) / max(min(pi1, pi2), 1e-12)),
        "paper_vol": paper_volume_factor(pi1, pi2),
        "log_ctrb_vol": float(np.sum(np.log(s + 1e-30))),
        "min_sv": float(s.min()),
        "cond_sv": float(s.max() / (s.min() + 1e-30)),
    }


def sweep_ratios(
    ratios: np.ndarray | None = None,
    base: PlantParams = DEFAULT,
) -> list[dict]:
    if ratios is None:
        ratios = np.concatenate(
            [
                np.linspace(1.0, 3.0, 21),
                np.linspace(3.0, 12.0, 37)[1:],
            ]
        )
    return [analyze_ratio(float(r), base) for r in ratios]


def _paper_P(pi1: float, pi2: float, v1: float = 1.0, v2: float = 1.0) -> np.ndarray:
    """2x2 matrix P from the silver-ratio note (unstable-pair block)."""
    a, b = float(pi1), float(pi2)
    # Scale input channels by v (paper eq. 16)
    s1 = abs(v1) * np.sqrt(1.0 + a * a)
    s2 = abs(v2) * np.sqrt(1.0 + b * b)
    return 0.25 * np.array(
        [
            [0.5 * a * (1.0 + a * a) * (v1 * v1), a * b * s1 * s2 / (a + b + 1e-30)],
            [a * b * s1 * s2 / (a + b + 1e-30), 0.5 * b * (1.0 + b * b) * (v2 * v2)],
        ],
        dtype=float,
    )


def zero_rate_reachable_tips(
    ratio: float,
    base: PlantParams = DEFAULT,
    energy: float = 1.0,
    n: int = 180,
) -> tuple[np.ndarray, np.ndarray]:
    """Boundary of energy-budget set X sliced at tip rates = 0, in (tip_x, tip_y) [rad].

    Silver-ratio note construction for two tips sharing one input. ``energy``
    scales the set as sqrt(E) (paper uses E=1 for ∫u²≤1).
    """
    params = plant_with_ratio(ratio, base)
    pi1, pi2 = tip_natural_rates(params)
    mgr = params.m * params.g * params.r
    # ẍ = π² q - (proj/I) u  ⇒  π² v = proj/I  ⇒  v = proj / (m g r)
    v1 = float(params.c_alpha / mgr)
    v2 = float(params.s_alpha / mgr)
    e = max(float(energy), 0.0)

    # Degenerate when π1≈π2: ellipse collapses
    if abs(pi1 - pi2) < 1e-9 * max(pi1, pi2) or e <= 0.0:
        return np.zeros(1), np.zeros(1)

    P = _paper_P(pi1, pi2, v1, v2)
    # Zero-rate slice: η_stable = η_unstable per tip ⇒ 2 η_u^T P^{-1} η_u ≤ E
    try:
        Pinv = np.linalg.inv(P)
    except np.linalg.LinAlgError:
        return np.zeros(1), np.zeros(1)

    eigvals, eigvecs = np.linalg.eigh(Pinv)
    eigvals = np.maximum(eigvals, 1e-18)
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=True)
    circle = np.stack([np.cos(theta), np.sin(theta)], axis=0)
    # η^T Pinv η = E/2  ⇒  scale = sqrt(E/2 / λ)
    scale = np.sqrt(0.5 * e) / np.sqrt(eigvals)
    eta = eigvecs @ (scale[:, None] * circle)

    # Zero rate: q_i = 2 / sqrt(1+π_i²) * η_i
    q1 = 2.0 / np.sqrt(1.0 + pi1 * pi1) * eta[0]
    q2 = 2.0 / np.sqrt(1.0 + pi2 * pi2) * eta[1]
    return q1, q2
