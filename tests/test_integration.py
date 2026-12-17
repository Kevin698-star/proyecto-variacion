"""Pruebas de integración: tubería completa pattern -> ruido -> Gauss-Seidel -> métricas."""
import numpy as np
import pytest

from src.gauss_seidel import denoise
from src.metrics import compare
from src.noise_generator import add_modulated_noise
from src.pattern_generator import generate_pattern_map, preset


def _synthetic_photo(h=48, w=64):
    y, x = np.mgrid[0:h, 0:w]
    r = 60 + 150 * x / w
    g = 60 + 150 * y / h
    b = 128 + 60 * np.sin(x / 6.0)
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def _run(seed=11, alpha=1.0, eps=0.1, pattern="X"):
    img = _synthetic_photo()
    P = generate_pattern_map(preset(pattern), img.shape[:2])
    nz = add_modulated_noise(img, P, sigma0=10, sigma_p=30, seed=seed)
    res = denoise(nz.noisy, alpha=alpha, eps_s=eps, max_iter=1000)
    return img, nz, res


def test_pipeline_runs_and_improves_psnr_for_moderate_alpha():
    img, nz, res = _run(alpha=0.5)
    m = compare(img, nz.noisy, res.u_uint8)
    assert res.converged
    assert m["mse_final"] < m["mse_inicial"]
    assert m["psnr_final"] > m["psnr_inicial"]


def test_pipeline_is_fully_reproducible_with_same_seed():
    _, _, a = _run(seed=5)
    _, _, b = _run(seed=5)
    assert a.history == b.history and np.array_equal(a.u_uint8, b.u_uint8)


def test_original_untouched_through_pipeline():
    img = _synthetic_photo()
    before = img.copy()
    P = generate_pattern_map(preset("figuras"), img.shape[:2])
    nz = add_modulated_noise(img, P, 10, 30, seed=1)
    denoise(nz.noisy, 1.0, 1.0, 100)
    assert np.array_equal(img, before)


def test_metrics_use_same_original_and_same_criterion():
    img, nz, res = _run()
    m = compare(img, nz.noisy, res.u_uint8)
    from src.metrics import mse
    assert m["mse_inicial"] == mse(img, nz.noisy) and m["mse_final"] == mse(img, res.u_uint8)


def test_pattern_modulation_is_visible_in_noisy_image():
    img = np.full((120, 120, 3), 128, dtype=np.uint8)
    P = generate_pattern_map(preset("X"), img.shape[:2])
    nz = add_modulated_noise(img, P, sigma0=5, sigma_p=40, seed=3)
    dev = np.abs(nz.noisy.astype(float) - 128).mean(axis=-1)
    assert dev[P > 0.99].mean() > 3 * dev[P == 0].mean()


def test_denoising_attenuates_pattern_contrast():
    img = np.full((120, 120, 3), 128, dtype=np.uint8)
    P = generate_pattern_map(preset("X"), img.shape[:2])
    nz = add_modulated_noise(img, P, sigma0=5, sigma_p=40, seed=3)
    res = denoise(nz.noisy, alpha=2.0, eps_s=0.1, max_iter=500)
    inside = (P > 0.99)
    inside[:2] = inside[-2:] = False
    before = np.abs(nz.noisy.astype(float) - 128)[inside].mean()
    after = np.abs(res.u - 128)[inside].mean()
    assert after < 0.5 * before
