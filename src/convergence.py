"""Error relativo porcentual y criterio de parada (Ecuación 2 de la guía).

    eps_a[i, j] = | (u_actual[i, j] - u_anterior[i, j]) / (u_actual[i, j] + 1e-8) | * 100
    eps_a_max   = max_{i, j} eps_a[i, j]

Se evalúa al terminar cada iteración *completa*; el algoritmo se detiene cuando
``eps_a_max < eps_s`` o cuando se alcanza ``max_iter``.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

EPS_DENOMINATOR = 1e-8  # evita división por cero si un píxel vale 0

STATUS_CONVERGED = "convergió"
STATUS_MAX_ITER = "alcanzó el máximo de iteraciones sin cumplir la tolerancia"


def relative_error_map(u_new: np.ndarray, u_old: np.ndarray) -> np.ndarray:
    """Mapa de error relativo porcentual píxel a píxel."""
    u_new = np.asarray(u_new, dtype=np.float64)
    u_old = np.asarray(u_old, dtype=np.float64)
    if u_new.shape != u_old.shape:
        raise ValueError(f"Formas distintas: {u_new.shape} vs {u_old.shape}")
    return np.abs((u_new - u_old) / (u_new + EPS_DENOMINATOR)) * 100.0


def max_relative_error(u_new: np.ndarray, u_old: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Error máximo ``eps_a_max``.  Si hay máscara, solo cuenta donde ``mask == 1``."""
    err = relative_error_map(u_new, u_old)
    if mask is not None:
        sel = np.asarray(mask) == 1
        if not sel.any():
            return 0.0
        return float(err[sel].max())
    return float(err.max())


def has_converged(eps_max: float, eps_s: float) -> bool:
    """Criterio de parada estricto: ``eps_a_max < eps_s``."""
    return bool(eps_max < eps_s)
