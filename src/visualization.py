"""Gráficas y comparaciones (Matplotlib, backend sin pantalla)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = {
    "primary": "#1F4E79",
    "accent": "#D1495B",
    "muted": "#8D99AE",
    "ok": "#2E8B57",
    "grid": "#D9DEE7",
    "text": "#1B2430",
}
CHANNEL_COLORS = ["#D1495B", "#2E8B57", "#1F77B4"]
CHANNEL_NAMES = ["R", "G", "B"]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=PALETTE["text"], labelsize=9)


def _show(ax, img, title, cmap=None, vmin=None, vmax=None):
    kwargs = {}
    if np.asarray(img).ndim == 2:
        kwargs.update(cmap=cmap or "gray", vmin=0 if vmin is None else vmin, vmax=255 if vmax is None else vmax)
    ax.imshow(img, interpolation="nearest", **kwargs)
    ax.set_title(title, fontsize=10, color=PALETTE["text"], pad=6)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_convergence(
    history: Sequence[float],
    eps_s: float,
    per_channel: Optional[Sequence[Sequence[float]]] = None,
    title: str = "Convergencia de Gauss-Seidel",
    converged: Optional[bool] = None,
):
    """Error máximo ε_a,max frente a la iteración (eje Y logarítmico) con la tolerancia."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=130)
    its = np.arange(1, len(history) + 1)
    if per_channel is not None and len(per_channel) and len(per_channel[0]) > 1:
        arr = np.array(per_channel)
        for c in range(arr.shape[1]):
            ax.plot(its, arr[:, c], color=CHANNEL_COLORS[c], lw=1.0, alpha=0.55, label=f"canal {CHANNEL_NAMES[c]}")
    ax.plot(its, history, color=PALETTE["primary"], lw=2.2, marker="o", ms=3.2, label="ε_a,max (máx. de canales)")
    ax.axhline(eps_s, color=PALETTE["accent"], ls="--", lw=1.4, label=f"tolerancia ε_s = {eps_s:g} %")
    ax.set_yscale("log")
    ax.set_xlabel("Iteración", fontsize=10)
    ax.set_ylabel("Error relativo máximo ε_a,max (%)", fontsize=10)
    sub = ""
    if converged is not None:
        sub = " · convergió" if converged else " · alcanzó max_iter"
    ax.set_title(title + sub, fontsize=11, color=PALETTE["text"], loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_pattern_map(P: np.ndarray, title: str = "Mapa geométrico P(i,j)"):
    fig, ax = plt.subplots(figsize=(4.2, 3.9), dpi=130)
    im = ax.imshow(P, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=10, color=PALETTE["text"])
    ax.set_xticks([])
    ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def plot_sigma_map(sigma: np.ndarray, title: str = "Desviación estándar local σ(i,j)"):
    fig, ax = plt.subplots(figsize=(4.4, 3.9), dpi=130)
    im = ax.imshow(sigma, cmap="viridis", interpolation="nearest")
    ax.set_title(title, fontsize=10, color=PALETTE["text"])
    ax.set_xticks([])
    ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("σ (niveles de gris)", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def plot_comparison(
    original: np.ndarray,
    noisy: np.ndarray,
    processed: np.ndarray,
    pattern_map: Optional[np.ndarray] = None,
    metrics: Optional[Dict[str, float]] = None,
    suptitle: Optional[str] = None,
):
    """Original | Mapa P | Contaminada | Procesada, con MSE/PSNR bajo cada imagen."""
    panels = [("Original", original)]
    if pattern_map is not None:
        panels.append(("Mapa de patrón P", pattern_map))
    panels += [("Contaminada f", noisy), ("Procesada u", processed)]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.9), dpi=130)
    for ax, (name, img) in zip(axes, panels):
        if name.startswith("Mapa"):
            ax.imshow(img, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(name, fontsize=10, color=PALETTE["text"], pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            _show(ax, img, name)
    if metrics:
        notes = {
            "Contaminada f": f"MSE {metrics['mse_inicial']:.1f} · PSNR {metrics['psnr_inicial']:.2f} dB",
            "Procesada u": f"MSE {metrics['mse_final']:.1f} · PSNR {metrics['psnr_final']:.2f} dB",
        }
        for ax, (name, _) in zip(axes, panels):
            if name in notes:
                ax.set_xlabel(notes[name], fontsize=9, color=PALETTE["muted"])
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, color=PALETTE["text"], y=0.995)
    fig.tight_layout()
    return fig


def plot_alpha_gallery(
    original: np.ndarray, noisy: np.ndarray, processed_by_alpha: Dict[float, np.ndarray],
    metrics_by_alpha: Optional[Dict[float, Dict[str, float]]] = None, suptitle: Optional[str] = None,
):
    """Original, contaminada y una columna por valor de α."""
    panels = [("Original", original, None), ("Contaminada f", noisy, None)]
    for a, img in processed_by_alpha.items():
        note = None
        if metrics_by_alpha and a in metrics_by_alpha:
            note = f"PSNR {metrics_by_alpha[a]['psnr_final']:.2f} dB"
        panels.append((f"α = {a:g}", img, note))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.8), dpi=130)
    for ax, (name, img, note) in zip(axes, panels):
        _show(ax, img, name)
        if note:
            ax.set_xlabel(note, fontsize=9, color=PALETTE["muted"])
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, color=PALETTE["text"], y=0.995)
    fig.tight_layout()
    return fig


def plot_bars(labels: List[str], values: List[float], ylabel: str, title: str, color: str = None):
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=130)
    ax.bar(labels, values, color=color or PALETTE["primary"], width=0.6)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, color=PALETTE["text"], loc="left")
    _style(ax)
    fig.tight_layout()
    return fig


def fig_to_png_bytes(fig) -> bytes:
    import io

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    return buf.getvalue()
