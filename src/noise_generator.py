"""Generador de ruido gaussiano modulado por un mapa geométrico.

Modelo (sección 4.2 del enunciado):

    sigma(i, j) = sigma0 + sigma_p * P(i, j)
    f(i, j)     = clip( I(i, j) + sigma(i, j) * Z(i, j), 0, 255 )      Z ~ N(0, 1)

Decisiones de diseño documentadas
---------------------------------
* ``Z`` es una realización **independiente por canal** (R, G, B); el mapa
  ``sigma`` es el mismo para los tres canales.  Así cada canal es una
  "fotografía granulada" distinta pero con la misma estructura espacial.
* La imagen contaminada se redondea a ``uint8`` (es una fotografía real);
  ese ``f`` es el que recibe Gauss-Seidel y el que se usa en las métricas
  "iniciales".
* La imagen original nunca se modifica: todo se calcula sobre copias.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NoiseResult:
    noisy: np.ndarray        # uint8, misma forma que la imagen original
    sigma_map: np.ndarray    # float64 (H, W): sigma local
    seed: int
    sigma0: float
    sigma_p: float


def build_sigma_map(pattern_map: np.ndarray, sigma0: float, sigma_p: float) -> np.ndarray:
    """sigma(i, j) = sigma0 + sigma_p * P(i, j)."""
    if not sigma0 > 0:
        raise ValueError("sigma0 debe ser > 0 (ruido base presente en toda la imagen)")
    if sigma_p < 0:
        raise ValueError("sigma_p debe ser >= 0")
    P = np.asarray(pattern_map, dtype=np.float64)
    if P.min() < 0 or P.max() > 1:
        raise ValueError("El mapa de patrón debe estar normalizado en [0, 1]")
    return sigma0 + sigma_p * P


def add_modulated_noise(
    image: np.ndarray,
    pattern_map: np.ndarray,
    sigma0: float,
    sigma_p: float,
    seed: int = 0,
) -> NoiseResult:
    """Contamina ``image`` (uint8, (H,W) o (H,W,C)) con ruido gaussiano modulado."""
    img = np.asarray(image)
    if img.ndim not in (2, 3):
        raise ValueError("La imagen debe ser (H, W) o (H, W, C)")
    if pattern_map.shape != img.shape[:2]:
        raise ValueError(
            f"El mapa de patrón {pattern_map.shape} no coincide con la imagen {img.shape[:2]}"
        )
    sigma_map = build_sigma_map(pattern_map, sigma0, sigma_p)

    rng = np.random.default_rng(int(seed))
    Z = rng.standard_normal(img.shape)  # independiente por canal
    sigma = sigma_map if img.ndim == 2 else sigma_map[..., None]

    noisy = np.clip(img.astype(np.float64) + sigma * Z, 0.0, 255.0)
    noisy = np.rint(noisy).astype(np.uint8)
    return NoiseResult(noisy=noisy, sigma_map=sigma_map, seed=int(seed),
                       sigma0=float(sigma0), sigma_p=float(sigma_p))
