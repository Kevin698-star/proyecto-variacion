import numpy as np
import pytest

from src.noise_generator import add_modulated_noise, build_sigma_map
from src.pattern_generator import PatternSpec, generate_pattern_map

H = W = 300


def _zone_pattern():
    """Mitad izquierda del cuadro con P=1, mitad derecha con P=0 (zona de prueba limpia)."""
    P = np.zeros((H, W))
    P[:, : W // 2] = 1.0
    return P


def test_sigma_map_formula():
    P = np.array([[0.0, 0.5], [1.0, 0.25]])
    s = build_sigma_map(P, 5.0, 20.0)
    assert np.allclose(s, [[5.0, 15.0], [25.0, 10.0]])


def test_noise_present_everywhere_not_only_in_figures():
    img = np.full((H, W), 128, dtype=np.uint8)
    P = generate_pattern_map([PatternSpec("circle", size=0.4, filled=True)], (H, W))
    res = add_modulated_noise(img, P, sigma0=8.0, sigma_p=20.0, seed=1)
    changed = res.noisy != img
    assert changed[P == 0].mean() > 0.9     # fuera de la figura también hay ruido
    assert changed[P == 1].mean() > 0.9     # dentro, también


def test_pattern_zone_has_expected_extra_intensity():
    img = np.full((H, W), 128, dtype=np.uint8)
    res = add_modulated_noise(img, _zone_pattern(), sigma0=5.0, sigma_p=20.0, seed=7)
    d = res.noisy.astype(float) - 128.0
    std_in = d[:, : W // 2].std()
    std_out = d[:, W // 2 :].std()
    # varianza de cuantización de redondeo (1/12) es despreciable frente a 5² y 25²
    assert std_in == pytest.approx(25.0, rel=0.03)
    assert std_out == pytest.approx(5.0, rel=0.03)
    assert std_in / std_out == pytest.approx(5.0, rel=0.06)


def test_same_seed_reproduces_and_different_seed_differs():
    img = np.random.default_rng(0).integers(0, 256, (50, 60, 3), dtype=np.uint8)
    P = np.zeros((50, 60))
    a = add_modulated_noise(img, P, 10, 0, seed=123)
    b = add_modulated_noise(img, P, 10, 0, seed=123)
    c = add_modulated_noise(img, P, 10, 0, seed=124)
    assert np.array_equal(a.noisy, b.noisy)
    assert not np.array_equal(a.noisy, c.noisy)


def test_original_image_is_not_modified():
    img = np.random.default_rng(1).integers(0, 256, (40, 40, 3), dtype=np.uint8)
    before = img.copy()
    P = np.zeros((40, 40))
    res = add_modulated_noise(img, P, 20, 10, seed=5)
    assert np.array_equal(img, before)
    assert res.noisy is not img and not np.shares_memory(res.noisy, img)


def test_output_is_valid_uint8_range_even_with_huge_noise():
    img = np.full((60, 60, 3), 250, dtype=np.uint8)
    res = add_modulated_noise(img, np.zeros((60, 60)), 200, 0, seed=0)
    assert res.noisy.dtype == np.uint8
    assert res.noisy.min() >= 0 and res.noisy.max() <= 255
    assert (res.noisy == 255).any() and (res.noisy == 0).any()   # se recortó a ambos lados


def test_channels_use_independent_noise_realizations():
    img = np.full((200, 200, 3), 128, dtype=np.uint8)
    res = add_modulated_noise(img, np.zeros((200, 200)), 20, 0, seed=3)
    n = res.noisy.astype(float) - 128
    c01 = np.corrcoef(n[..., 0].ravel(), n[..., 1].ravel())[0, 1]
    c12 = np.corrcoef(n[..., 1].ravel(), n[..., 2].ravel())[0, 1]
    assert abs(c01) < 0.03 and abs(c12) < 0.03


def test_same_sigma_map_for_all_channels():
    img = np.full((H, W, 3), 128, dtype=np.uint8)
    res = add_modulated_noise(img, _zone_pattern(), 5, 20, seed=9)
    d = res.noisy.astype(float) - 128
    for c in range(3):
        assert d[:, : W // 2, c].std() == pytest.approx(25.0, rel=0.04)
        assert d[:, W // 2 :, c].std() == pytest.approx(5.0, rel=0.04)


def test_grayscale_images_supported():
    img = np.full((50, 50), 100, dtype=np.uint8)
    res = add_modulated_noise(img, np.zeros((50, 50)), 10, 0, seed=0)
    assert res.noisy.shape == (50, 50)


def test_sigma_p_zero_gives_uniform_noise():
    img = np.full((H, W), 128, dtype=np.uint8)
    P = generate_pattern_map([PatternSpec("x")], (H, W))
    res = add_modulated_noise(img, P, 10.0, 0.0, seed=2)
    assert np.all(res.sigma_map == 10.0)


@pytest.mark.parametrize(
    "kwargs",
    [dict(sigma0=0, sigma_p=1), dict(sigma0=-1, sigma_p=1), dict(sigma0=5, sigma_p=-1)],
)
def test_invalid_noise_parameters(kwargs):
    with pytest.raises(ValueError):
        add_modulated_noise(np.zeros((10, 10), np.uint8), np.zeros((10, 10)), **kwargs)


def test_invalid_pattern_map_or_image():
    img = np.zeros((10, 10), np.uint8)
    with pytest.raises(ValueError):
        add_modulated_noise(img, np.zeros((9, 10)), 5, 5)            # forma distinta
    with pytest.raises(ValueError):
        add_modulated_noise(img, np.full((10, 10), 1.5), 5, 5)       # P fuera de [0,1]
    with pytest.raises(ValueError):
        add_modulated_noise(np.zeros(10, np.uint8), np.zeros((10, 10)), 5, 5)  # imagen 1D
