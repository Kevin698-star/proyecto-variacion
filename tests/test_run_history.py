"""Historial de ejecuciones: cada ejecución se guarda como una fila nueva con todos sus datos."""
import numpy as np
import pytest

from src import run_history as rh
from src.gauss_seidel import denoise
from src.metrics import compare
from src.noise_generator import add_modulated_noise
from src.pattern_generator import generate_pattern_map, preset


def _one_run(tmp_path, pname="X", alpha=1.0, eps=1.0, name="foto"):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (24, 30, 3), dtype=np.uint8)
    figs = [s.to_dict() for s in preset(pname)]
    P = generate_pattern_map(preset(pname), img.shape[:2])
    nz = add_modulated_noise(img, P, 10.0, 40.0, seed=7)
    res = denoise(nz.noisy, alpha, eps, 200)
    m = compare(img, nz.noisy, res.u_uint8)
    row = rh.record_run(tmp_path, image_name=name, original=img, noisy=nz.noisy, result=res, metrics=m,
                        figures=figs, sigma0=10.0, sigma_p=40.0, seed=7, mode="RGB")
    return row, res, m


def test_each_run_appends_a_row_and_keeps_all_values(tmp_path):
    r1, res1, m1 = _one_run(tmp_path, "X", 0.5, 1.0)
    r2, res2, m2 = _one_run(tmp_path, "circulos", 2.0, 0.1, name="otra")
    r3, _, _ = _one_run(tmp_path, "figuras", 1.0, 0.01)
    df = rh.load_history(tmp_path)
    assert len(df) == 3 and df["id"].is_unique
    assert list(df.columns) == rh.COLUMNS
    assert list(df.patron) == ["X", "Círculos concéntricos", "Triángulo + rectángulo + polígono"]
    a = df.iloc[0]
    assert a.alpha == 0.5 and a.tolerancia_pct == 1.0 and a.iteraciones == res1.iterations
    assert a.mse_final == pytest.approx(m1["mse_final"]) and a.psnr_inicial == pytest.approx(m1["psnr_inicial"])
    assert df.iloc[1].imagen == "otra" and df.iloc[1].alpha == 2.0


def test_artifacts_saved_and_delete_removes_them(tmp_path):
    row, res, _ = _one_run(tmp_path)
    d = rh.run_dir(tmp_path, row["id"])
    for f in ("contaminada.png", "procesada.png", "historial_error.csv", "parametros.json"):
        assert (d / f).exists()
    assert rh.delete_runs(tmp_path, [row["id"]]) == 1
    assert not d.exists() and rh.load_history(tmp_path).empty


def test_clear_and_empty_history(tmp_path):
    assert rh.load_history(tmp_path).empty
    _one_run(tmp_path); _one_run(tmp_path, "lineas")
    assert rh.clear_history(tmp_path) == 2
    assert rh.load_history(tmp_path).empty


def test_describe_pattern_custom_and_empty():
    assert rh.describe_pattern([]) == "Sin patrón"
    figs = [{"kind": "circle"}, {"kind": "circle"}, {"kind": "x"}]
    assert rh.describe_pattern(figs) == "Personalizado: Círculo ×2 + X"


def test_delete_ignores_unsafe_ids(tmp_path):
    row, _, _ = _one_run(tmp_path)
    rh.delete_runs(tmp_path, ["../../etc"])
    assert len(rh.load_history(tmp_path)) == 1
