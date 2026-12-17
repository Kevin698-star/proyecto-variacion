"""Historial persistente de ejecuciones hechas desde la interfaz.

Cada vez que se pulsa «Ejecutar Denoising α» se añade UNA fila a
``results/historial_ejecuciones.csv`` (nunca se sobrescribe) con todos los
parámetros y resultados, y se guardan junto a ella la imagen contaminada, la
procesada y el historial de error en ``results/ejecuciones/<id>/``.

Es independiente de Streamlit para poder probarlo por separado.
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .image_loader import save_image
from .pattern_generator import KIND_LABELS, PRESET_NAMES, preset

HISTORY_NAME = "historial_ejecuciones.csv"
RUNS_DIRNAME = "ejecuciones"

COLUMNS = [
    "id", "fecha", "imagen", "tamano", "modo", "patron", "n_figuras", "figuras_json",
    "sigma0", "sigma_p", "semilla", "alpha", "tolerancia_pct", "max_iter", "motor",
    "iteraciones", "convergio", "estado", "tiempo_s", "error_final_pct",
    "mse_inicial", "mse_final", "psnr_inicial", "psnr_final",
]

PRESET_LABELS = {
    "ninguno": "Sin patrón", "X": "X", "circulos": "Círculos concéntricos",
    "lineas": "Líneas H/V/diagonal", "figuras": "Triángulo + rectángulo + polígono",
}


def describe_pattern(figures: Sequence[dict]) -> str:
    """Nombre legible del patrón: el del preset si coincide exactamente, o un resumen por tipo."""
    figures = [dict(f) for f in figures]
    if not figures:
        return PRESET_LABELS["ninguno"]
    for name in PRESET_NAMES:
        if name != "ninguno" and [s.to_dict() for s in preset(name)] == figures:
            return PRESET_LABELS[name]
    counts: Dict[str, int] = {}
    for f in figures:
        label = KIND_LABELS.get(f.get("kind"), str(f.get("kind")))
        counts[label] = counts.get(label, 0) + 1
    return "Personalizado: " + " + ".join(f"{k} ×{n}" if n > 1 else k for k, n in counts.items())


def _new_id(runs_dir: Path) -> str:
    base = time.strftime("%Y%m%d_%H%M%S")
    ms = int((time.time() % 1) * 1000)
    rid = f"run_{base}_{ms:03d}"
    k = 1
    while (runs_dir / rid).exists():          # improbable, pero garantiza unicidad
        k += 1
        rid = f"run_{base}_{ms:03d}_{k}"
    return rid


def record_run(
    results_dir: Path,
    *,
    image_name: str,
    original: np.ndarray,
    noisy: np.ndarray,
    result,                      # DenoiseResult
    metrics: Dict[str, float],   # salida de metrics.compare
    figures: Sequence[dict],
    sigma0: float,
    sigma_p: float,
    seed: int,
    mode: str,
    save_artifacts: bool = True,
) -> dict:
    """Añade una ejecución al historial en disco y devuelve la fila guardada."""
    results_dir = Path(results_dir)
    runs_dir = results_dir / RUNS_DIRNAME
    results_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    rid = _new_id(runs_dir)
    h, w = original.shape[:2]
    row = {
        "id": rid, "fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "imagen": image_name,
        "tamano": f"{w}x{h}", "modo": mode, "patron": describe_pattern(figures),
        "n_figuras": len(figures),
        "figuras_json": json.dumps([dict(f) for f in figures], ensure_ascii=False, separators=(",", ":")),
        "sigma0": float(sigma0), "sigma_p": float(sigma_p), "semilla": int(seed),
        "alpha": float(result.alpha), "tolerancia_pct": float(result.eps_s),
        "max_iter": int(result.max_iter), "motor": result.engine,
        "iteraciones": int(result.iterations), "convergio": bool(result.converged),
        "estado": result.status, "tiempo_s": round(float(result.elapsed_s), 4),
        "error_final_pct": float(result.final_error),
        "mse_inicial": float(metrics["mse_inicial"]), "mse_final": float(metrics["mse_final"]),
        "psnr_inicial": float(metrics["psnr_inicial"]), "psnr_final": float(metrics["psnr_final"]),
    }
    if save_artifacts:
        d = runs_dir / rid
        d.mkdir(parents=True)
        save_image(np.asarray(noisy, dtype=np.uint8), d / "contaminada.png")
        save_image(np.asarray(result.u_uint8, dtype=np.uint8), d / "procesada.png")
        pd.DataFrame({"iteracion": range(1, len(result.history) + 1),
                      "eps_a_max_pct": result.history}).to_csv(d / "historial_error.csv", index=False)
        (d / "parametros.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")

    csv = results_dir / HISTORY_NAME
    pd.DataFrame([row], columns=COLUMNS).to_csv(csv, mode="a", header=not csv.exists(), index=False)
    return row


def load_history(results_dir: Path) -> pd.DataFrame:
    """Lee el historial (vacío con las columnas correctas si aún no existe)."""
    csv = Path(results_dir) / HISTORY_NAME
    if not csv.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(csv)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df[COLUMNS]


def _rewrite(results_dir: Path, df: pd.DataFrame) -> None:
    csv = Path(results_dir) / HISTORY_NAME
    if df.empty:
        if csv.exists():
            csv.unlink()
    else:
        df.to_csv(csv, index=False)


def delete_runs(results_dir: Path, ids: Sequence[str]) -> int:
    """Borra las ejecuciones indicadas (fila + carpeta de artefactos). Devuelve cuántas se borraron."""
    results_dir = Path(results_dir)
    df = load_history(results_dir)
    ids = set(ids)
    keep = df[~df["id"].isin(ids)]
    removed = len(df) - len(keep)
    _rewrite(results_dir, keep)
    for rid in ids:
        # solo ids con la forma esperada, para no borrar nada ajeno
        if isinstance(rid, str) and rid.startswith("run_") and "/" not in rid and "\\" not in rid:
            shutil.rmtree(results_dir / RUNS_DIRNAME / rid, ignore_errors=True)
    return removed


def clear_history(results_dir: Path) -> int:
    df = load_history(results_dir)
    return delete_runs(results_dir, list(df["id"]))


def run_dir(results_dir: Path, run_id: str) -> Path:
    return Path(results_dir) / RUNS_DIRNAME / run_id
