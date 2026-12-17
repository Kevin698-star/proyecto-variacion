import io

import numpy as np
import pytest
from PIL import Image

from src.image_loader import load_image, save_image, to_png_bytes


def _bytes(img, fmt):
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_load_rgb_png_roundtrip(tmp_path):
    arr = np.random.default_rng(0).integers(0, 256, (210, 230, 3), dtype=np.uint8)
    path = tmp_path / "a.png"
    save_image(arr, path)
    li = load_image(path)
    assert li.mode == "RGB" and li.array.shape == (210, 230, 3) and li.array.dtype == np.uint8
    assert np.array_equal(li.array, arr)
    assert li.warnings == []


def test_jpeg_supported():
    arr = np.full((220, 220, 3), 120, dtype=np.uint8)
    li = load_image(_bytes(Image.fromarray(arr), "JPEG"))
    assert li.format == "JPEG" and li.array.shape == (220, 220, 3)


def test_grayscale_is_single_2d_matrix():
    arr = np.random.default_rng(1).integers(0, 256, (210, 210), dtype=np.uint8)
    li = load_image(_bytes(Image.fromarray(arr, "L"), "PNG"))
    assert li.mode == "L" and li.array.ndim == 2


def test_rgba_composited_on_white():
    rgba = np.zeros((220, 220, 4), dtype=np.uint8)       # negro totalmente transparente
    li = load_image(_bytes(Image.fromarray(rgba, "RGBA"), "PNG"))
    assert li.mode == "RGB" and np.all(li.array == 255)
    assert any("Transparencia" in w for w in li.warnings)


def test_palette_image_converted_to_rgb():
    p = Image.new("P", (210, 210))
    li = load_image(_bytes(p, "PNG"))
    assert li.mode == "RGB" and li.array.shape == (210, 210, 3)


def test_size_recommendation_warnings():
    small = load_image(_bytes(Image.new("RGB", (100, 100)), "PNG"))
    big = load_image(_bytes(Image.new("RGB", (700, 650)), "PNG"))
    ok = load_image(_bytes(Image.new("RGB", (300, 300)), "PNG"))
    assert small.warnings and big.warnings and not ok.warnings


@pytest.mark.parametrize("fmt", ["BMP", "GIF"])
def test_unsupported_formats_rejected(fmt):
    img = Image.new("RGB", (220, 220))
    with pytest.raises(ValueError, match="Formato no admitido"):
        load_image(_bytes(img, fmt))


def test_corrupt_and_missing_inputs():
    with pytest.raises(ValueError):
        load_image(b"esto no es una imagen")
    with pytest.raises(ValueError):
        load_image("/ruta/que/no/existe.png")


def test_too_small_image_rejected():
    with pytest.raises(ValueError):
        load_image(_bytes(Image.new("RGB", (2, 50)), "PNG"))


def test_loaded_array_is_independent_copy(tmp_path):
    arr = np.full((210, 210, 3), 77, dtype=np.uint8)
    path = tmp_path / "b.png"
    save_image(arr, path)
    li = load_image(path)
    li.array[0, 0] = 0
    assert np.array_equal(load_image(path).array, arr)    # el archivo no cambió


def test_png_bytes_roundtrip():
    arr = np.random.default_rng(2).integers(0, 256, (30, 30, 3), dtype=np.uint8)
    assert np.array_equal(np.array(Image.open(io.BytesIO(to_png_bytes(arr)))), arr)
