import math

import numpy as np
import pytest
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio

from src.metrics import compare, mse, psnr, psnr_from_mse


def test_mse_by_hand():
    a = np.array([[0, 10], [20, 30]], dtype=np.uint8)
    b = np.array([[0, 12], [20, 26]], dtype=np.uint8)
    # diferencias 0, 2, 0, 4  ->  (0 + 4 + 0 + 16) / 4 = 5
    assert mse(a, b) == pytest.approx(5.0)


def test_constant_difference_gives_d_squared_and_known_psnr():
    a = np.full((10, 10, 3), 100, dtype=np.uint8)
    b = np.full((10, 10, 3), 110, dtype=np.uint8)
    assert mse(a, b) == pytest.approx(100.0)
    assert psnr(a, b) == pytest.approx(10 * math.log10(255 ** 2 / 100))   # 28.1308...
    assert psnr(a, b) == pytest.approx(28.1308, abs=1e-3)


def test_identical_images_have_zero_mse_and_infinite_psnr():
    a = np.random.default_rng(0).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    assert mse(a, a) == 0.0
    assert psnr(a, a) == math.inf
    assert psnr_from_mse(0.0) == math.inf


def test_no_uint8_overflow_in_difference():
    a = np.array([[0]], dtype=np.uint8)
    b = np.array([[255]], dtype=np.uint8)
    assert mse(a, b) == 255.0 ** 2          # una resta uint8 directa desbordaría


def test_matches_scikit_image_reference():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    b = np.clip(a.astype(int) + rng.integers(-30, 31, a.shape), 0, 255).astype(np.uint8)
    assert mse(a, b) == pytest.approx(mean_squared_error(a, b))
    assert psnr(a, b) == pytest.approx(peak_signal_noise_ratio(a, b, data_range=255))


def test_metrics_are_joint_over_all_channels():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = a.copy()
    b[..., 0] = 30                           # solo el canal R difiere
    assert mse(a, b) == pytest.approx(900 / 3)   # N = H*W*3


def test_compare_keys_and_consistency():
    rng = np.random.default_rng(2)
    o = rng.integers(0, 256, (10, 10), dtype=np.uint8)
    n = np.clip(o.astype(int) + 20, 0, 255).astype(np.uint8)
    p = np.clip(o.astype(int) + 5, 0, 255).astype(np.uint8)
    r = compare(o, n, p)
    assert set(r) == {"mse_inicial", "mse_final", "psnr_inicial", "psnr_final"}
    assert r["mse_final"] < r["mse_inicial"] and r["psnr_final"] > r["psnr_inicial"]


def test_invalid_inputs():
    with pytest.raises(ValueError):
        mse(np.zeros((3, 3)), np.zeros((3, 4)))
    with pytest.raises(ValueError):
        mse(np.zeros((0, 3)), np.zeros((0, 3)))
    with pytest.raises(ValueError):
        psnr_from_mse(-1.0)
