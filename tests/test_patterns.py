import numpy as np
import pytest

from src.gauss_seidel import make_mask
from src.pattern_generator import (
    PATTERN_KINDS,
    PRESET_NAMES,
    PatternSpec,
    generate_pattern_map,
    preset,
    render_pattern,
)

SHAPE = (101, 101)  # centro exacto en (50, 50)


@pytest.mark.parametrize("kind", PATTERN_KINDS)
def test_every_pattern_is_generated_and_normalized(kind):
    P = render_pattern(PatternSpec(kind), SHAPE)
    assert P.shape == SHAPE
    assert P.min() >= 0.0 and P.max() <= 1.0
    assert P.max() == pytest.approx(1.0)   # el trazo alcanza intensidad plena
    assert (P > 0).sum() > 0               # no está vacío
    assert (P == 0).sum() > 0              # no cubre toda la imagen


def test_x_has_both_diagonals_and_empty_corners_of_cross():
    P = render_pattern(PatternSpec("x", size=0.9, thickness=0.04), SHAPE)
    # size = longitud de cada diagonal: 0.9*101 ≈ 91 px => alcance de ±32 px en cada eje
    for k in (20, 35, 50, 65, 80):
        assert P[k, k] == pytest.approx(1.0)            # diagonal principal
        assert P[k, 100 - k] == pytest.approx(1.0)      # anti-diagonal
    assert P[2, 2] == 0.0                               # fuera del alcance del segmento
    assert P[50, 5] == 0.0 and P[5, 50] == 0.0          # lejos de las diagonales


def test_circle_ring_and_filled():
    ring = render_pattern(PatternSpec("circle", size=0.6, thickness=0.04), SHAPE)
    radius = 0.6 * 101 / 2
    assert ring[50, 50] == 0.0                           # el centro no está en el anillo
    assert ring[50, int(round(50 + radius))] == pytest.approx(1.0, abs=0.35)
    filled = render_pattern(PatternSpec("circle", size=0.6, thickness=0.04, filled=True), SHAPE)
    assert filled[50, 50] == 1.0
    assert filled.sum() > ring.sum()


def test_line_orientations():
    h = render_pattern(PatternSpec("line", thickness=0.05, angle=0), SHAPE)
    v = render_pattern(PatternSpec("line", thickness=0.05, angle=90), SHAPE)
    d = render_pattern(PatternSpec("line", thickness=0.05, angle=45), SHAPE)
    assert np.all(h[50, :] == 1.0) and h[10, 50] == 0.0     # horizontal por la fila central
    assert np.all(v[:, 50] == 1.0) and v[50, 10] == 0.0     # vertical por la columna central
    assert d[50, 50] == 1.0 and d[20, 20] == pytest.approx(1.0) and d[20, 80] == 0.0
    assert np.allclose(v, h.T, atol=1e-9)                   # 90° = transpuesta (imagen cuadrada)


def test_multiple_parallel_lines():
    P = render_pattern(PatternSpec("line", thickness=0.03, angle=0, count=3, spacing=0.3), SHAPE)
    rows_on = np.where(P[:, 50] == 1.0)[0]
    assert len(set(np.round(rows_on / 10))) >= 3             # tres bandas separadas


def test_closed_shapes_outline_vs_filled():
    for kind in ("triangle", "rectangle", "polygon"):
        outline = render_pattern(PatternSpec(kind, size=0.6, thickness=0.04), SHAPE)
        filled = render_pattern(PatternSpec(kind, size=0.6, thickness=0.04, filled=True), SHAPE)
        assert filled[50, 50] == 1.0
        assert outline[50, 50] == 0.0                         # contorno: el centro queda vacío
        assert filled.sum() > outline.sum()


def test_rectangle_aspect_and_rotation():
    wide = render_pattern(PatternSpec("rectangle", size=0.8, aspect=0.3, filled=True), SHAPE)
    rot = render_pattern(PatternSpec("rectangle", size=0.8, aspect=0.3, filled=True, angle=90), SHAPE)
    cols, rows = (wide > 0.99).any(axis=0).sum(), (wide > 0.99).any(axis=1).sum()
    assert cols > rows * 2                                   # más ancho que alto
    assert np.allclose(rot, wide.T, atol=1e-6)               # girado 90° = transpuesto


def test_polygon_sides_change_shape():
    tri = render_pattern(PatternSpec("polygon", size=0.7, sides=3, filled=True), SHAPE)
    hexa = render_pattern(PatternSpec("polygon", size=0.7, sides=6, filled=True), SHAPE)
    assert not np.allclose(tri, hexa)
    assert hexa.sum() > tri.sum()


def test_superposition_is_union_by_max_and_stays_normalized():
    a = PatternSpec("line", angle=0, thickness=0.05)
    b = PatternSpec("line", angle=90, thickness=0.05)
    Pa, Pb = render_pattern(a, SHAPE), render_pattern(b, SHAPE)
    P = generate_pattern_map([a, b], SHAPE)
    assert np.array_equal(P, np.maximum(Pa, Pb))
    assert P.min() >= 0 and P.max() <= 1


def test_intensity_scales_the_map():
    full = render_pattern(PatternSpec("x"), SHAPE)
    half = render_pattern(PatternSpec("x", intensity=0.5), SHAPE)
    assert np.allclose(half, 0.5 * full)


def test_no_figures_gives_zero_map():
    assert not generate_pattern_map([], SHAPE).any()


def test_resolution_independent_positions():
    spec = PatternSpec("circle", cx=0.5, cy=0.5, size=0.5, thickness=0.05, filled=True)
    for shape in ((60, 60), (200, 200), (100, 160)):
        assert render_pattern(spec, shape)[shape[0] // 2, shape[1] // 2] == 1.0


def test_position_control():
    P = render_pattern(PatternSpec("circle", cx=0.2, cy=0.8, size=0.2, filled=True), SHAPE)
    ys, xs = np.where(P > 0.99)
    assert abs(xs.mean() - 0.2 * 100) < 2 and abs(ys.mean() - 0.8 * 100) < 2


def test_presets_valid():
    for name in PRESET_NAMES:
        P = generate_pattern_map(preset(name), (120, 150))
        assert P.shape == (120, 150) and 0 <= P.min() and P.max() <= 1
    with pytest.raises(ValueError):
        preset("no_existe")


@pytest.mark.parametrize(
    "kwargs",
    [dict(kind="estrella"), dict(kind="x", cx=1.5), dict(kind="x", size=0), dict(kind="x", thickness=-1),
     dict(kind="x", intensity=2), dict(kind="polygon", sides=2), dict(kind="rectangle", aspect=0),
     dict(kind="line", count=0)],
)
def test_invalid_specs_rejected(kwargs):
    with pytest.raises(ValueError):
        render_pattern(PatternSpec(**kwargs), SHAPE)


def test_pattern_map_is_not_the_algorithm_mask():
    """P (modula ruido) y B (máscara de Gauss-Seidel) son estructuras distintas."""
    P = generate_pattern_map(preset("X"), SHAPE)
    B = make_mask(SHAPE)
    assert not np.array_equal(P, B)
    assert B.sum() == (SHAPE[0] - 2) * (SHAPE[1] - 2)       # B no depende de P
