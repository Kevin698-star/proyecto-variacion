"""MSE y PSNR.

Criterio único en todo el proyecto: las métricas se calculan **conjuntamente
sobre todos los valores** (los tres canales RGB juntos, N = alto*ancho*canales)
y siempre comparando contra la fotografía original.  Las imágenes se comparan
como ``uint8`` (ya redondeadas), igual que en la guía.

    MSE  = (1/N) * sum (I_original - I_comparada)^2
    PSNR = 10 * log10(255^2 / MSE)        (infinito si MSE = 0)
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

MAX_VALUE = 255.0


def _check(a: np.ndarray, b: np.ndarray):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"Las imágenes deben tener la misma forma: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise ValueError("Imágenes vacías")
    return a.astype(np.float64), b.astype(np.float64)


def mse(original: np.ndarray, compared: np.ndarray) -> float:
    a, b = _check(original, compared)
    return float(np.mean((a - b) ** 2))


def psnr_from_mse(mse_value: float) -> float:
    if mse_value < 0:
        raise ValueError("MSE no puede ser negativo")
    if mse_value == 0:
        return math.inf
    return float(10.0 * math.log10((MAX_VALUE ** 2) / mse_value))


def psnr(original: np.ndarray, compared: np.ndarray) -> float:
    return psnr_from_mse(mse(original, compared))


def compare(original: np.ndarray, noisy: np.ndarray, processed: np.ndarray) -> Dict[str, float]:
    """MSE/PSNR inicial (original vs contaminada) y final (original vs procesada)."""
    m0, m1 = mse(original, noisy), mse(original, processed)
    return {
        "mse_inicial": m0,
        "mse_final": m1,
        "psnr_inicial": psnr_from_mse(m0),
        "psnr_final": psnr_from_mse(m1),
    }
