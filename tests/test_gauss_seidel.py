"""Verificación independiente del núcleo Gauss-Seidel (Variación 3)."""
import numpy as np
import pytest

from src.convergence import STATUS_CONVERGED, STATUS_MAX_ITER
from src.gauss_seidel import denoise, gauss_seidel_sweep, make_mask, numba_available


# --------------------------------------------------------------------------- máscara
def test_mask_is_one_inside_zero_on_border():
    B = make_mask((6, 8))
    assert B.shape == (6, 8)
    assert np.all(B[1:-1, 1:-1] == 1)
    assert np.all(B[0, :] == 0) and np.all(B[-1, :] == 0)
    assert np.all(B[:, 0] == 0) and np.all(B[:, -1] == 0)
    assert B.sum() == 4 * 6


def test_mask_rejects_too_small_images():
    with pytest.raises(ValueError):
        make_mask((2, 5))


# --------------------------------------------------------------------------- una iteración a mano
def _spike():
    f = np.zeros((4, 4))
    f[1, 1] = 100.0
    return f


def test_one_iteration_matches_hand_calculation_alpha_1():
    """f = 0 salvo f[1,1] = 100, alpha = 1, u0 = f.   Cálculo manual (denominador 5):

    u[1,1] = (100 + 0+0+0+0)         / 5 = 20
    u[1,2] = (  0 + 0+0+u11(20)+0)   / 5 = 4      <- usa el valor NUEVO de la izquierda
    u[2,1] = (  0 + u11(20)+0+0+0)   / 5 = 4      <- usa el valor NUEVO de arriba
    u[2,2] = (  0 + 4+0+4+0)         / 5 = 1.6
    (Con Jacobi saldría u[1,2] = u[2,1] = 20, así que esto distingue Gauss-Seidel.)
    """
    f = _spike()
    u = f.tolist()
    gauss_seidel_sweep(u, f.tolist(), make_mask(f.shape).tolist(), 1.0)
    expected = np.array([[0, 0, 0, 0], [0, 20, 4, 0], [0, 4, 1.6, 0], [0, 0, 0, 0]])
    assert np.allclose(np.array(u), expected)


def test_it_is_not_jacobi():
    f = _spike()
    # Jacobi (para contraste): todos los vecinos de la iteración anterior
    u0 = f.copy()
    jac = u0.copy()
    for i in (1, 2):
        for j in (1, 2):
            jac[i, j] = (f[i, j] + 1.0 * (u0[i-1, j] + u0[i+1, j] + u0[i, j-1] + u0[i, j+1])) / 5
    u = f.tolist()
    gauss_seidel_sweep(u, f.tolist(), make_mask(f.shape).tolist(), 1.0)
    assert not np.allclose(np.array(u), jac)
    assert jac[1, 2] == pytest.approx(20.0)           # Jacobi daría 20; Gauss-Seidel 4


def test_denoise_first_iteration_and_error_by_hand():
    f = _spike()
    res = denoise(f, alpha=1.0, eps_s=1e-9, max_iter=1)
    expected = np.array([[0, 0, 0, 0], [0, 20, 4, 0], [0, 4, 1.6, 0], [0, 0, 0, 0]])
    assert np.allclose(res.u, expected)
    # eps_a: u11: |20-100|/20 = 400 %; u12: |4-0|/4 = 100 %; u21 igual; u22: |1.6-0|/1.6 = 100 %
    assert res.history[0] == pytest.approx(400.0, rel=1e-6)


def test_alpha_formula_other_values():
    f = np.zeros((3, 3))
    f[1, 1] = 90.0   # un solo interior; vecinos = borde = 0
    for alpha in (0.5, 1.0, 2.0):
        res = denoise(f, alpha=alpha, eps_s=1e-12, max_iter=1)
        assert res.u[1, 1] == pytest.approx(90.0 / (1 + 4 * alpha))


# --------------------------------------------------------------------------- ejemplo oficial de la guía
GUIA = np.array(
    [[100, 100, 100, 100], [100, 0, 0, 200], [100, 0, 0, 200], [200, 200, 200, 200]], dtype=float
)


def test_reproduces_official_guide_example_tables():
    """El ejemplo de la guía usa la Ecuación (1) (promedio de 4 vecinos).  Nuestra
    fórmula con alpha -> infinito la reproduce (f/(1+4a) -> 0, a/(1+4a) -> 1/4),
    así que comprobamos el orden Gauss-Seidel contra la Tabla 1 oficial."""
    alpha = 1e12
    u = GUIA.tolist()
    f = GUIA.tolist()
    B = make_mask(GUIA.shape).tolist()
    tabla = [  # (x1, x2, x3, x4) tras k = 1, 2, 3
        (50.0, 87.5, 87.5, 143.75),
        (93.75, 134.375, 134.375, 167.1875),
        (117.1875, 146.09375, 146.09375, 173.046875),
    ]
    for esperado in tabla:
        gauss_seidel_sweep(u, f, B, alpha)
        got = (u[1][1], u[1][2], u[2][1], u[2][2])
        assert got == pytest.approx(esperado, abs=1e-4)
    for _ in range(40):
        gauss_seidel_sweep(u, f, B, alpha)
    assert (u[1][1], u[1][2], u[2][1], u[2][2]) == pytest.approx((125, 150, 150, 175), abs=1e-4)
    assert u[0] == [100, 100, 100, 100] and u[3] == [200, 200, 200, 200]   # bordes intactos


# --------------------------------------------------------------------------- solución exacta
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
def test_converged_solution_matches_direct_linear_solve(alpha):
    rng = np.random.default_rng(10)
    f = rng.uniform(0, 255, (6, 7))
    res = denoise(f, alpha=alpha, eps_s=1e-10, max_iter=5000)
    assert res.converged

    # Sistema denso: (1+4a) u_ij - a * sum(vecinos interiores) = f_ij + a * sum(vecinos de borde)
    inner = [(i, j) for i in range(1, 5 + 0 + 0 + 0 + 0) for j in range(1, 6)]
    inner = [(i, j) for i in range(1, f.shape[0] - 1) for j in range(1, f.shape[1] - 1)]
    idx = {p: k for k, p in enumerate(inner)}
    A = np.zeros((len(inner), len(inner)))
    b = np.zeros(len(inner))
    for (i, j), k in idx.items():
        A[k, k] = 1 + 4 * alpha
        b[k] = f[i, j]
        for q in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if q in idx:
                A[k, idx[q]] -= alpha
            else:
                b[k] += alpha * f[q]
    x = np.linalg.solve(A, b)
    ref = f.copy()
    for (i, j), k in idx.items():
        ref[i, j] = x[k]
    assert np.allclose(res.u, ref, atol=1e-6)


# --------------------------------------------------------------------------- bordes, f, canales
def test_borders_remain_fixed_and_f_is_untouched():
    rng = np.random.default_rng(0)
    f = rng.integers(0, 256, (20, 25, 3), dtype=np.uint8)
    f_before = f.copy()
    res = denoise(f, alpha=1.0, eps_s=0.01, max_iter=200)
    ff = f.astype(float)
    assert np.array_equal(f, f_before)                       # f no se modificó
    assert np.array_equal(res.u[0], ff[0]) and np.array_equal(res.u[-1], ff[-1])
    assert np.array_equal(res.u[:, 0], ff[:, 0]) and np.array_equal(res.u[:, -1], ff[:, -1])


def test_every_interior_pixel_is_processed_regardless_of_content():
    rng = np.random.default_rng(1)
    f = rng.integers(0, 256, (30, 30), dtype=np.uint8)
    res = denoise(f, alpha=1.0, eps_s=1e-9, max_iter=1)
    changed = res.u[1:-1, 1:-1] != f[1:-1, 1:-1].astype(float)
    assert changed.mean() > 0.97


def test_channels_are_processed_independently():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (15, 18, 3), dtype=np.uint8)
    joint = denoise(img, alpha=1.0, eps_s=1e-12, max_iter=5)
    for c in range(3):
        single = denoise(img[..., c], alpha=1.0, eps_s=1e-12, max_iter=5)
        assert np.array_equal(joint.u[..., c], single.u)


def test_grayscale_and_rgb_shapes():
    g = denoise(np.full((8, 9), 50, np.uint8), 1.0, 0.1, 10)
    c = denoise(np.full((8, 9, 3), 50, np.uint8), 1.0, 0.1, 10)
    assert g.u.shape == (8, 9) and c.u.shape == (8, 9, 3)
    assert g.u_uint8.dtype == np.uint8 and c.u_uint8.dtype == np.uint8


def test_working_matrix_is_float64():
    res = denoise(np.zeros((5, 5), np.uint8), 1.0, 0.1, 3)
    assert res.u.dtype == np.float64


def test_smoothing_reduces_noise_variance():
    rng = np.random.default_rng(3)
    clean = np.full((60, 60), 128.0)
    noisy = np.clip(clean + rng.normal(0, 20, clean.shape), 0, 255)
    res = denoise(noisy, alpha=1.0, eps_s=0.1, max_iter=500)
    assert res.u[1:-1, 1:-1].std() < 0.6 * noisy[1:-1, 1:-1].std()


# --------------------------------------------------------------------------- parada y estado
def test_converged_vs_max_iter_are_distinguished():
    rng = np.random.default_rng(4)
    f = rng.integers(0, 256, (30, 30), dtype=np.uint8)
    ok = denoise(f, alpha=1.0, eps_s=1.0, max_iter=1000)
    assert ok.converged and ok.status == STATUS_CONVERGED
    assert ok.history[-1] < 1.0 and all(e >= 1.0 for e in ok.history[:-1])
    stuck = denoise(f, alpha=1.0, eps_s=1e-6, max_iter=3)
    assert not stuck.converged and stuck.status == STATUS_MAX_ITER
    assert stuck.iterations == 3 and len(stuck.history) == 3


def test_stricter_tolerance_never_needs_fewer_iterations():
    rng = np.random.default_rng(5)
    f = rng.integers(0, 256, (30, 30, 3), dtype=np.uint8)
    its = [denoise(f, 1.0, eps, 2000).iterations for eps in (1.0, 0.1, 0.01)]
    assert its[0] <= its[1] <= its[2] and its[0] < its[2]


def test_progress_callback_called_every_iteration():
    calls = []
    res = denoise(np.random.default_rng(6).integers(0, 256, (12, 12), dtype=np.uint8), 1.0, 0.5, 50,
                  progress_callback=lambda k, e: calls.append((k, e)))
    assert [k for k, _ in calls] == list(range(1, res.iterations + 1))
    assert [e for _, e in calls] == res.history


# --------------------------------------------------------------------------- entradas inválidas
@pytest.mark.parametrize(
    "kwargs",
    [dict(alpha=0), dict(alpha=-1), dict(alpha=float("nan")), dict(eps_s=0), dict(eps_s=-0.1),
     dict(max_iter=0), dict(max_iter=2.5), dict(engine="opencv")],
)
def test_invalid_parameters_rejected(kwargs):
    base = dict(f=np.zeros((5, 5), np.uint8), alpha=1.0, eps_s=0.1, max_iter=10)
    base.update(kwargs)
    with pytest.raises((ValueError, RuntimeError)):
        denoise(**base)


def test_invalid_images_rejected():
    for bad in (np.zeros((2, 5)), np.zeros(10), np.full((5, 5), np.nan)):
        with pytest.raises(ValueError):
            denoise(bad, 1.0, 0.1, 5)


@pytest.mark.skipif(not numba_available(), reason="numba no instalado")
def test_numba_equivalence():
    rng = np.random.default_rng(7)
    f = rng.integers(0, 256, (25, 30, 3), dtype=np.uint8)
    a = denoise(f, 1.0, 0.01, 500, engine="python")
    b = denoise(f, 1.0, 0.01, 500, engine="numba")
    assert a.iterations == b.iterations
    assert np.allclose(a.u, b.u, atol=1e-9)
    assert np.allclose(a.history, b.history)
