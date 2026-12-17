"""Experimentos reproducibles de la Variación 3 (Denoising α).

Uso (desde la raíz del proyecto):

    python experiments/run_experiments.py                 # experimento completo
    python experiments/run_experiments.py --quick         # prueba rápida (1 patrón, 1 tolerancia)

Genera en ``results/``:
    experiment_results.csv      una fila por ejecución (todos los parámetros + resultados)
    tabla_comparativa.md        tabla pedida en el enunciado
    contraste_patrones.csv      contraste del ruido por patrón (antes/después)
    sensibilidad_ruido.csv      efecto del nivel de ruido base sobre el mejor α
    parametros.json / entorno.json
    imagenes/                   mapas P, σ, imágenes contaminadas, procesadas, galerías y convergencia

Las tablas contienen únicamente resultados de ejecuciones reales.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from src import visualization as viz  # noqa: E402
from src.gauss_seidel import denoise  # noqa: E402
from src.image_loader import load_image, save_image  # noqa: E402
from src.metrics import compare  # noqa: E402
from src.noise_generator import add_modulated_noise  # noqa: E402
from src.pattern_generator import generate_pattern_map, preset  # noqa: E402

DEFAULT_PATTERNS = ("ninguno", "X", "circulos", "lineas", "figuras")
DEFAULT_ALPHAS = (0.5, 1.0, 2.0)
DEFAULT_EPS = (1.0, 0.1, 0.01)
PATTERN_LABEL = {"ninguno": "Ninguno (σp=0)", "X": "X", "circulos": "Círculos",
                 "lineas": "Líneas H/V/diag", "figuras": "Triáng.+Rect.+Políg."}


def _find_image(folder: Path) -> Path:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not files:
        raise FileNotFoundError(f"No hay imágenes en {folder}")
    return files[0]


def _contrast(original, observed, P) -> float:
    """Razón entre la desviación media absoluta dentro del patrón (P>0.5) y fuera (P==0)."""
    dev = np.abs(observed.astype(np.float64) - original.astype(np.float64))
    if dev.ndim == 3:
        dev = dev.mean(axis=-1)
    inside, outside = dev[P > 0.5], dev[P == 0]
    if inside.size == 0 or outside.size == 0 or outside.mean() == 0:
        return float("nan")
    return float(inside.mean() / outside.mean())


def run_experiments(
    image_paths: Sequence[Path],
    out_dir: Path,
    patterns: Sequence[str] = DEFAULT_PATTERNS,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    eps_list: Sequence[float] = DEFAULT_EPS,
    sigma0: float = 10.0,
    sigma_p: float = 40.0,
    base_seed: int = 2026,
    max_iter: int = 1000,
    engine: str = "python",
    save_images: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    out_dir = Path(out_dir)
    img_dir = out_dir / "imagenes"
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_images:
        img_dir.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    contrast_rows: List[dict] = []
    gallery_noisy: Dict[str, Dict[str, np.ndarray]] = {}

    for idx, path in enumerate(image_paths):
        path = Path(path)
        photo = path.stem
        li = load_image(path)
        original = li.array
        seed = base_seed + idx
        gallery_noisy[photo] = {}
        for pname in patterns:
            P = generate_pattern_map(preset(pname), original.shape[:2])
            sp = 0.0 if pname == "ninguno" else sigma_p
            nz = add_modulated_noise(original, P, sigma0, sp, seed=seed)
            gallery_noisy[photo][pname] = nz.noisy
            tag = f"{photo}__{pname}"

            runs: Dict[tuple, object] = {}
            for alpha in alphas:
                for eps in eps_list:
                    res = denoise(nz.noisy, alpha, eps, max_iter, engine=engine)
                    runs[(alpha, eps)] = res
                    m = compare(original, nz.noisy, res.u_uint8)
                    rows.append({
                        "imagen": photo, "tamano": f"{original.shape[1]}x{original.shape[0]}",
                        "patron": pname, "sigma0": sigma0, "sigma_p": sp, "semilla": seed,
                        "alpha": alpha, "tolerancia_pct": eps, "max_iter": max_iter,
                        "iteraciones": res.iterations, "convergio": res.converged,
                        "estado": res.status, "tiempo_s": round(res.elapsed_s, 4),
                        "error_final_pct": res.final_error, "motor": engine,
                        **m,
                    })
                    if verbose:
                        print(f"[{photo} | {pname:8s} | α={alpha:<3} | ε={eps:<5}] "
                              f"it={res.iterations:4d} t={res.elapsed_s:6.2f}s conv={res.converged} "
                              f"PSNR {m['psnr_inicial']:.2f}->{m['psnr_final']:.2f}", flush=True)

            ref = runs[(alphas[min(1, len(alphas) - 1)], eps_list[min(1, len(eps_list) - 1)])]
            contrast_rows.append({
                "imagen": photo, "patron": pname,
                "area_patron_pct": 100.0 * float((P > 0.5).mean()),
                "contraste_inicial": _contrast(original, nz.noisy, P) if sp > 0 else float("nan"),
                "contraste_tras_procesar": _contrast(original, ref.u_uint8, P) if sp > 0 else float("nan"),
                "alpha_ref": ref.alpha, "tolerancia_ref_pct": ref.eps_s,
            })

            if save_images:
                d = img_dir / photo
                d.mkdir(exist_ok=True)
                save_image(nz.noisy, d / f"{pname}_contaminada.png")
                eps_ref = eps_list[min(1, len(eps_list) - 1)]
                for alpha in alphas:
                    save_image(runs[(alpha, eps_ref)].u_uint8, d / f"{pname}_procesada_alpha{alpha:g}.png")
                fig = viz.plot_pattern_map(P, f"P(i,j) — {PATTERN_LABEL.get(pname, pname)}")
                fig.savefig(d / f"{pname}_mapa_P.png", bbox_inches="tight"); plt.close(fig)
                fig = viz.plot_sigma_map(nz.sigma_map)
                fig.savefig(d / f"{pname}_mapa_sigma.png", bbox_inches="tight"); plt.close(fig)

                procs = {a: runs[(a, eps_ref)].u_uint8 for a in alphas}
                mets = {a: compare(original, nz.noisy, procs[a]) for a in alphas}
                fig = viz.plot_alpha_gallery(
                    original, nz.noisy, procs, mets,
                    suptitle=f"{photo} · patrón {PATTERN_LABEL.get(pname, pname)} · ε_s = {eps_ref:g} %")
                fig.savefig(d / f"{pname}_comparacion_alpha.png", bbox_inches="tight"); plt.close(fig)
                _convergence_figure(runs, alphas, eps_list, f"{photo} · {PATTERN_LABEL.get(pname, pname)}",
                                    d / f"{pname}_convergencia.png")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "experiment_results.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(out_dir / "contraste_patrones.csv", index=False)
    _write_markdown_table(df, out_dir / "tabla_comparativa.md")

    if save_images:
        _noise_gallery(gallery_noisy, patterns, image_paths, img_dir / "galeria_ruido.png")

    (out_dir / "parametros.json").write_text(json.dumps({
        "imagenes": [str(p) for p in image_paths], "patrones": list(patterns), "alphas": list(alphas),
        "tolerancias_pct": list(eps_list), "sigma0": sigma0, "sigma_p": sigma_p,
        "semilla_base": base_seed, "semillas_por_imagen": {Path(p).stem: base_seed + i for i, p in enumerate(image_paths)},
        "max_iter": max_iter, "motor": engine}, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "entorno.json").write_text(json.dumps({
        "python": platform.python_version(), "plataforma": platform.platform(),
        "numpy": np.__version__, "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2), encoding="utf-8")
    return df


def _convergence_figure(runs, alphas, eps_list, title, path):
    eps_min = min(eps_list)
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=130)
    colors = ["#1F4E79", "#2E8B57", "#D1495B", "#8D6AB8"]
    for k, alpha in enumerate(alphas):
        h = runs[(alpha, eps_min)].history
        ax.plot(range(1, len(h) + 1), h, color=colors[k % 4], lw=2, label=f"α = {alpha:g}")
    for eps in eps_list:
        ax.axhline(eps, color="#8D99AE", ls="--", lw=1)
        ax.text(ax.get_xlim()[1], eps, f" ε_s={eps:g}%", va="center", fontsize=8, color="#5C6773")
    ax.set_yscale("log")
    ax.set_xlabel("Iteración"); ax.set_ylabel("ε_a,max (%)")
    ax.set_title(f"Convergencia · {title}", loc="left", fontsize=11)
    viz._style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _noise_gallery(gallery, patterns, image_paths, path):
    photos = [Path(p).stem for p in image_paths]
    fig, axes = plt.subplots(len(photos), len(patterns), figsize=(3.0 * len(patterns), 3.2 * len(photos)), dpi=120,
                             squeeze=False)
    for r, photo in enumerate(photos):
        for c, pname in enumerate(patterns):
            ax = axes[r][c]
            ax.imshow(gallery[photo][pname], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(PATTERN_LABEL.get(pname, pname), fontsize=10)
            if c == 0:
                ax.set_ylabel(photo, fontsize=9)
    fig.suptitle("Imágenes contaminadas: ruido gaussiano presente en toda la foto, modulado por patrones",
                 fontsize=11, y=0.995)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    lines = [
        "| Imagen | Patrón | α | Tolerancia (%) | Iteraciones | Convergió | Error final ε_a,max (%) | Tiempo (s) | MSE inicial | MSE final | PSNR inicial (dB) | PSNR final (dB) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples():
        lines.append(
            f"| {r.imagen} | {PATTERN_LABEL.get(r.patron, r.patron)} | {r.alpha:g} | {r.tolerancia_pct:g} | "
            f"{r.iteraciones} | {'sí' if r.convergio else 'NO (max_iter)'} | {r.error_final_pct:.4f} | {r.tiempo_s:.3f} | "
            f"{r.mse_inicial:.2f} | {r.mse_final:.2f} | {r.psnr_inicial:.2f} | {r.psnr_final:.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_noise_sensitivity(image_paths, out_dir, sigma0_list=(3.0, 10.0, 25.0), sigma_p=40.0, pattern="X",
                          alphas=DEFAULT_ALPHAS, eps=0.1, base_seed=2026, max_iter=1000, verbose=True) -> pd.DataFrame:
    """¿Cambia el mejor α con el nivel de ruido base?  (comprueba que 'mayor α' no siempre es mejor)."""
    rows = []
    for idx, path in enumerate(image_paths):
        li = load_image(path)
        P = generate_pattern_map(preset(pattern), li.array.shape[:2])
        for s0 in sigma0_list:
            nz = add_modulated_noise(li.array, P, s0, sigma_p, seed=base_seed + idx)
            for a in alphas:
                res = denoise(nz.noisy, a, eps, max_iter)
                m = compare(li.array, nz.noisy, res.u_uint8)
                rows.append({"imagen": Path(path).stem, "patron": pattern, "sigma0": s0, "sigma_p": sigma_p,
                             "semilla": base_seed + idx, "alpha": a, "tolerancia_pct": eps,
                             "iteraciones": res.iterations, "convergio": res.converged,
                             "tiempo_s": round(res.elapsed_s, 4), **m})
                if verbose:
                    print(f"[sens {Path(path).stem} σ0={s0} α={a}] PSNR {m['psnr_inicial']:.2f}->{m['psnr_final']:.2f}",
                          flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(Path(out_dir) / "sensibilidad_ruido.csv", index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="prueba rápida: 1 patrón, α=1, ε=1 %%")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--sigma0", type=float, default=10.0)
    ap.add_argument("--sigma-p", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--engine", choices=["python", "numba"], default="python")
    args = ap.parse_args(argv)

    imgs = [_find_image(ROOT / "images" / "test_1"), _find_image(ROOT / "images" / "test_2")]
    out = Path(args.out)
    if args.quick:
        run_experiments(imgs, out, patterns=("X",), alphas=(1.0,), eps_list=(1.0,), sigma0=args.sigma0,
                        sigma_p=args.sigma_p, base_seed=args.seed, max_iter=args.max_iter, engine=args.engine)
        return
    run_experiments(imgs, out, sigma0=args.sigma0, sigma_p=args.sigma_p, base_seed=args.seed,
                    max_iter=args.max_iter, engine=args.engine)
    run_noise_sensitivity(imgs, out, sigma_p=args.sigma_p, base_seed=args.seed, max_iter=args.max_iter)
    print("Listo. Resultados en", out)


if __name__ == "__main__":
    main()
