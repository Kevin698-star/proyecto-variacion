import numpy as np
import pytest

from src.convergence import (
    has_converged,
    max_relative_error,
    relative_error_map,
)


def test_relative_error_simple_values():
    new = np.array([[2.0, 4.0]])
    old = np.array([[1.0, 2.0]])
    assert np.allclose(relative_error_map(new, old), [[50.0, 50.0]])   # |2-1|/2, |4-2|/4


def test_matches_official_guide_table_values():
    """Tabla 1 de la guía: valores de eps_a en k = 2 y k = 3."""
    k1 = np.array([50.0, 87.5, 87.5, 143.75])
    k2 = np.array([93.75, 134.375, 134.375, 167.1875])
    k3 = np.array([117.1875, 146.09375, 146.09375, 173.046875])
    e2 = relative_error_map(k2, k1)
    e3 = relative_error_map(k3, k2)
    assert e2 == pytest.approx([46.67, 34.88, 34.88, 14.02], abs=0.01)
    assert e3 == pytest.approx([20.00, 8.02, 8.02, 3.39], abs=0.01)
    assert e2.max() == pytest.approx(46.67, abs=0.01)
    assert e3.max() == pytest.approx(20.00, abs=0.01)


def test_denominator_constant_prevents_division_by_zero():
    new = np.array([[0.0]])
    old = np.array([[0.0]])
    assert relative_error_map(new, old)[0, 0] == 0.0            # 0/(0+1e-8) = 0, sin NaN
    big = relative_error_map(np.array([[0.0]]), np.array([[1.0]]))[0, 0]
    assert np.isfinite(big) and big == pytest.approx(1e10)      # |-1|/1e-8 * 100


def test_max_error_and_mask():
    new = np.array([[1.0, 2.0], [3.0, 4.0]])
    old = np.array([[1.0, 1.0], [3.0, 2.0]])
    assert max_relative_error(new, old) == pytest.approx(50.0)
    mask = np.array([[1, 0], [1, 0]])                           # solo columna 0 (error 0)
    assert max_relative_error(new, old, mask) == 0.0
    assert max_relative_error(new, old, np.zeros((2, 2))) == 0.0


def test_stopping_criterion_is_strict_less_than():
    assert has_converged(0.0999, 0.1)
    assert not has_converged(0.1, 0.1)
    assert not has_converged(5.0, 1.0)


def test_shape_mismatch():
    with pytest.raises(ValueError):
        relative_error_map(np.zeros((2, 2)), np.zeros((3, 3)))
