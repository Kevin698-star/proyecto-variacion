import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from run_experiments import run_experiments  # noqa: E402

from src.image_loader import save_image  # noqa: E402


def _photo(path, seed):
    rng = np.random.default_rng(seed)
    base = np.linspace(40, 200, 60)[None, :, None] * np.ones((50, 1, 3))
    save_image(np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8), path)


def test_experiment_runner_produces_complete_reproducible_table(tmp_path):
    imgs = []
    for k in range(2):
        p = tmp_path / f"f{k}.png"
        _photo(p, k)
        imgs.append(p)
    kw = dict(patterns=("ninguno", "X"), alphas=(0.5, 2.0), eps_list=(1.0, 0.1), max_iter=300,
              save_images=False, verbose=False)
    a = run_experiments(imgs, tmp_path / "a", **kw)
    b = run_experiments(imgs, tmp_path / "b", **kw)
    assert len(a) == 2 * 2 * 2 * 2                     # fotos x patrones x alphas x tolerancias
    for col in ("imagen", "patron", "alpha", "tolerancia_pct", "iteraciones", "tiempo_s", "mse_inicial",
                "mse_final", "psnr_inicial", "psnr_final", "semilla", "sigma0", "sigma_p"):
        assert col in a.columns
    cols = ["iteraciones", "mse_inicial", "mse_final", "psnr_final"]
    assert a[cols].equals(b[cols])                     # misma semilla => mismos resultados
    assert (tmp_path / "a" / "tabla_comparativa.md").exists()
    assert (tmp_path / "a" / "parametros.json").exists()
