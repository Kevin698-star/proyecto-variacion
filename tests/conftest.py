import sys
from pathlib import Path

# Permite ejecutar `pytest` desde la raíz del proyecto sin instalar el paquete.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_results_dir(tmp_path, monkeypatch):
    """Las pruebas de la interfaz nunca escriben en results/ real."""
    monkeypatch.setenv("DENOISING_RESULTS_DIR", str(tmp_path / "results_app"))
