"""Motor Gauss-Seidel de la Variación 3: Denoising α.

Fórmula oficial (guía, Variación 3):

    u[i,j] = ( f[i,j] + alpha * (u[i-1,j] + u[i+1,j] + u[i,j-1] + u[i,j+1]) ) / (1 + 4*alpha)

* ``f``  : imagen contaminada; permanece **fija** (solo lectura).
* ``u``  : imagen de trabajo que se actualiza iterativamente (valor inicial u0 = f).
* ``B``  : máscara; 1 en píxeles interiores, 0 en el borde.  Es *independiente*
           del mapa geométrico ``P`` que modula el ruido.

Actualización Gauss-Seidel: se recorre de arriba abajo y de izquierda a derecha;
el vecino superior ``u[i-1,j]`` y el izquierdo ``u[i,j-1]`` ya contienen el valor
nuevo de la iteración actual, mientras que el inferior y el derecho conservan
el de la iteración anterior.  La actualización es *in situ*.

Los tres canales RGB se procesan por separado (sin mezclar canales).  El criterio
de parada usa el error máximo sobre los tres canales: se detiene cuando los tres
cumplen ``eps_a_max < eps_s`` (decisión de diseño documentada en el README).

Motores
-------
* ``"python"`` (por defecto): bucles ``for`` explícitos en Python puro sobre
  listas de listas (más rápido que indexar arreglos NumPy elemento a elemento).
* ``"numba"`` (opcional): *exactamente los mismos bucles* compilados con
  ``numba.njit`` sobre arreglos NumPy.  Solo acelera; la prueba
  ``test_numba_equivalence`` verifica que da el mismo resultado.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .convergence import (
    STATUS_CONVERGED,
    STATUS_MAX_ITER,
    has_converged,
    max_relative_error,
)

try:  # numba es opcional
    from numba import njit

    _NUMBA = True
except Exception:  # pragma: no cover - depende del entorno
    njit = None
    _NUMBA = False


def numba_available() -> bool:
    return _NUMBA


# ---------------------------------------------------------------------------
# Máscara B
# ---------------------------------------------------------------------------
def make_mask(shape) -> np.ndarray:
    """Máscara B: 1 en los píxeles interiores, 0 en el borde de 1 píxel."""
    h, w = int(shape[0]), int(shape[1])
    if h < 3 or w < 3:
        raise ValueError("La imagen debe medir al menos 3x3 para tener píxeles interiores")
    B = np.zeros((h, w), dtype=np.int8)
    B[1:-1, 1:-1] = 1
    return B


# ---------------------------------------------------------------------------
# Núcleo: una pasada (iteración completa) de Gauss-Seidel
# ---------------------------------------------------------------------------
def gauss_seidel_sweep(u: List[List[float]], f: List[List[float]], B: List[List[int]], alpha: float) -> None:
    """Una iteración completa sobre una matriz (listas de listas), **in situ**.

    Dos ciclos ``for`` recorren las posiciones interiores; la máscara ``B``
    decide si el píxel se recalcula.  Los bordes nunca se modifican.
    """
    M = len(u)
    N = len(u[0])
    denom = 1.0 + 4.0 * alpha
    for i in range(1, M - 1):
        ui = u[i]          # fila actual (se actualiza)
        up = u[i - 1]      # fila superior (ya actualizada en esta iteración)
        dn = u[i + 1]      # fila inferior (valores de la iteración anterior)
        fi = f[i]
        Bi = B[i]
        for j in range(1, N - 1):
            if Bi[j] == 1:
                ui[j] = (fi[j] + alpha * (up[j] + dn[j] + ui[j - 1] + ui[j + 1])) / denom


if _NUMBA:

    @njit(cache=True)
    def _sweep_numba(u, f, B, alpha):  # pragma: no cover - cubierto por test si numba existe
        M, N = u.shape
        denom = 1.0 + 4.0 * alpha
        for i in range(1, M - 1):
            for j in range(1, N - 1):
                if B[i, j] == 1:
                    u[i, j] = (f[i, j] + alpha * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])) / denom


# ---------------------------------------------------------------------------
# Resultado
# ---------------------------------------------------------------------------
@dataclass
class DenoiseResult:
    u: np.ndarray                      # float64, misma forma que f
    u_uint8: np.ndarray                # redondeada y recortada a [0, 255]
    iterations: int
    converged: bool
    status: str
    history: List[float]               # eps_a_max (máx. sobre canales) por iteración
    history_per_channel: List[List[float]]
    elapsed_s: float
    alpha: float
    eps_s: float
    max_iter: int
    engine: str
    final_error: float = field(default=float("nan"))


# ---------------------------------------------------------------------------
# Función principal
# ---------------------------------------------------------------------------
def _validate(f: np.ndarray, alpha: float, eps_s: float, max_iter: int, engine: str) -> None:
    if f.ndim not in (2, 3) or (f.ndim == 3 and f.shape[2] < 1):
        raise ValueError("f debe ser (H, W) o (H, W, C)")
    if f.shape[0] < 3 or f.shape[1] < 3:
        raise ValueError("La imagen debe medir al menos 3x3")
    if not np.all(np.isfinite(f)):
        raise ValueError("f contiene valores no finitos")
    if not (np.isfinite(alpha) and alpha > 0):
        raise ValueError("alpha debe ser un número positivo")
    if not (np.isfinite(eps_s) and eps_s > 0):
        raise ValueError("eps_s debe ser un número positivo")
    if int(max_iter) != max_iter or max_iter < 1:
        raise ValueError("max_iter debe ser un entero >= 1")
    if engine not in ("python", "numba"):
        raise ValueError("engine debe ser 'python' o 'numba'")
    if engine == "numba" and not _NUMBA:
        raise RuntimeError("numba no está instalado; use engine='python'")


def denoise(
    f: np.ndarray,
    alpha: float,
    eps_s: float,
    max_iter: int = 1000,
    engine: str = "python",
    progress_callback: Optional[Callable[[int, float], None]] = None,
) -> DenoiseResult:
    """Aplica Denoising α (Gauss-Seidel) a la imagen contaminada ``f``.

    ``f`` no se modifica.  Se convierte a ``float64`` y cada canal se procesa
    por separado con su propia matriz de trabajo ``u`` (inicializada en ``f``).
    """
    f_arr = np.asarray(f)
    _validate(f_arr, alpha, eps_s, max_iter, engine)
    max_iter = int(max_iter)

    f64 = f_arr.astype(np.float64)           # copia: la entrada original queda intacta
    gray = f64.ndim == 2
    channels_f = [f64] if gray else [f64[..., c] for c in range(f64.shape[2])]
    B = make_mask(f64.shape[:2])
    n_ch = len(channels_f)

    t0 = time.perf_counter()

    if engine == "python":
        f_lists = [np.ascontiguousarray(ch).tolist() for ch in channels_f]
        B_list = B.tolist()
        u_lists = [[row[:] for row in fl] for fl in f_lists]      # u0 = f
        u_prev = [np.array(ul) for ul in u_lists]
    else:
        f_nb = [np.ascontiguousarray(ch) for ch in channels_f]
        u_nb = [ch.copy() for ch in f_nb]                         # u0 = f
        u_prev = [ch.copy() for ch in u_nb]

    history: List[float] = []
    history_ch: List[List[float]] = []
    converged = False

    for k in range(1, max_iter + 1):
        errs = []
        for c in range(n_ch):
            if engine == "python":
                gauss_seidel_sweep(u_lists[c], f_lists[c], B_list, alpha)
                u_new = np.array(u_lists[c])
            else:
                _sweep_numba(u_nb[c], f_nb[c], B, float(alpha))
                u_new = u_nb[c]
            errs.append(max_relative_error(u_new, u_prev[c], B))
            u_prev[c] = u_new.copy() if engine == "numba" else u_new
        eps_max = max(errs)
        history.append(eps_max)
        history_ch.append(errs)
        if progress_callback is not None:
            progress_callback(k, eps_max)
        if has_converged(eps_max, eps_s):
            converged = True
            break

    elapsed = time.perf_counter() - t0

    u_final = np.stack(u_prev, axis=-1) if not gray else u_prev[0]
    u_uint8 = np.clip(np.rint(u_final), 0, 255).astype(np.uint8)

    return DenoiseResult(
        u=u_final,
        u_uint8=u_uint8,
        iterations=len(history),
        converged=converged,
        status=STATUS_CONVERGED if converged else STATUS_MAX_ITER,
        history=history,
        history_per_channel=history_ch,
        elapsed_s=elapsed,
        alpha=float(alpha),
        eps_s=float(eps_s),
        max_iter=max_iter,
        engine=engine,
        final_error=history[-1],
    )
