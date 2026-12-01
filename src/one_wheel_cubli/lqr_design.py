"""Controllability check + continuous-time LQR."""

from __future__ import annotations

import numpy as np
from scipy import linalg

from .plant import STATE_DIM


def controllability_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    blocks = []
    AkB = B.copy()
    for _ in range(A.shape[0]):
        blocks.append(AkB)
        AkB = A @ AkB
    return np.hstack(blocks)


def controllability_rank(A: np.ndarray, B: np.ndarray, tol: float = 1e-8) -> int:
    return int(np.linalg.matrix_rank(controllability_matrix(A, B), tol=tol))


def lqr(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    P = linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return K, P


def default_weights() -> tuple[np.ndarray, np.ndarray]:
    # Moderate gains so tip recovery fits inside u_max for Phase-1 ICs
    Q = np.diag([20.0, 20.0, 1.0, 1.0, 0.02])
    R = np.array([[2.0]])
    return Q, R


def design(A: np.ndarray, B: np.ndarray) -> dict:
    rank = controllability_rank(A, B)
    Q, R = default_weights()
    K, P = lqr(A, B, Q, R)
    return {
        "A": A,
        "B": B,
        "Q": Q,
        "R": R,
        "K": K,
        "P": P,
        "rank": rank,
        "eig_cl": np.linalg.eigvals(A - B @ K),
        "state_dim": STATE_DIM,
    }


def recovery_weights() -> tuple[np.ndarray, np.ndarray]:
    """Hotter tip/rate weights for large-tip recovery (before LQR handoff)."""
    Q = np.diag([60.0, 60.0, 10.0, 10.0, 0.02])
    R = np.array([[0.4]])
    return Q, R


def design_recovery(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    Q, R = recovery_weights()
    K, _ = lqr(A, B, Q, R)
    return K
