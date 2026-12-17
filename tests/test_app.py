"""Prueba de humo de la interfaz Streamlit (AppTest, sin navegador)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_and_executes_denoising():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    btn = [b for b in at.button if "Ejecutar" in b.label][0]
    btn.click()
    at.run()
    assert not at.exception
    res = at.session_state["result"]["res"]
    assert res.converged and res.iterations > 0
    assert any("Convergió" in m.value for m in at.markdown)


def test_app_reports_max_iter_status_without_claiming_convergence():
    at = AppTest.from_file(APP, default_timeout=120).run()
    # max_iter muy bajo -> estado "alcanzó max_iter" (no se declara convergencia)
    mi = [n for n in at.number_input if n.label == "max_iter"][0]
    mi.set_value(2)
    at.run()
    [b for b in at.button if "Ejecutar" in b.label][0].click()
    at.run()
    assert not at.exception
    res = at.session_state["result"]["res"]
    assert not res.converged and res.iterations == 2
    assert any("max_iter" in m.value and "badge-warn" in m.value for m in at.markdown)


def test_every_ui_run_is_stored_in_history(tmp_path, monkeypatch):  # sobreescribe el aislamiento por defecto
    """Cada pulsación de «Ejecutar» añade una fila nueva, con figuras y parámetros distintos."""
    monkeypatch.setenv("DENOISING_RESULTS_DIR", str(tmp_path))
    from src import run_history as rh

    at = AppTest.from_file(APP, default_timeout=180).run()
    run = lambda: ([b for b in at.button if "Ejecutar" in b.label][0].click(), at.run())

    run()                                                    # 1) preset X, α=1, ε=0.1
    # 2) otro preset y otro α
    [b for b in at.button if "Reemplazar" in b.label][0].click(); at.run()
    sel = [s for s in at.selectbox if s.label == "Cargar un preset"][0]
    sel.set_value("circulos"); at.run()
    [b for b in at.button if "Reemplazar" in b.label][0].click(); at.run()
    [r for r in at.radio if r.label.startswith("α")][0].set_value("2.0"); at.run()
    run()
    run()                                                    # 3) repetir la misma configuración también cuenta
    assert not at.exception
    df = rh.load_history(tmp_path)
    assert len(df) == 3
    assert df.patron.iloc[0] == "X" and df.patron.iloc[1] == "Círculos concéntricos"
    assert list(df.alpha) == [1.0, 2.0, 2.0]
    assert df.id.is_unique and df.mse_final.notna().all() and df.iteraciones.gt(0).all()
