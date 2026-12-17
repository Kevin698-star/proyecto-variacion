"""Interfaz Streamlit — Variación 3: Denoising α (Gauss-Seidel) con ruido modulado por patrones.

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import visualization as viz
from src.gauss_seidel import denoise, numba_available
from src.image_loader import load_image, to_png_bytes
from src.metrics import compare
from src import run_history as rh
from src.noise_generator import add_modulated_noise
from src.pattern_generator import (
    KIND_LABELS,
    PRESET_NAMES,
    PatternSpec,
    generate_pattern_map,
    preset,
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = Path(os.environ.get("DENOISING_RESULTS_DIR", ROOT / "results"))
EXAMPLES = {
    "Foto 1 · astronauta": ROOT / "images" / "test_1" / "foto_1_astronauta.png",
    "Foto 2 · gato": ROOT / "images" / "test_2" / "foto_2_gato.png",
}
PRESET_LABELS = {"ninguno": "Sin patrón (ruido uniforme)", "X": "X", "circulos": "Círculos concéntricos",
                 "lineas": "Líneas H / V / diagonal", "figuras": "Triángulo + rectángulo + polígono"}

st.set_page_config(page_title="Denoising α · Gauss-Seidel", page_icon="🔬", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1280px;}
      .hero {background: linear-gradient(120deg,#1F4E79 0%,#2d6aa3 100%); color: #fff; border-radius: 14px;
             padding: 20px 26px; margin-bottom: 14px;}
      .hero h1 {font-size: 1.55rem; margin: 0 0 4px 0; color:#fff;}
      .hero p {margin: 0; opacity: .92; font-size: .95rem;}
      .card {background:#F3F6FA; border:1px solid #E1E7EF; border-radius:12px; padding:12px 16px;}
      .card .lbl {font-size:.74rem; color:#5C6773; text-transform:uppercase; letter-spacing:.04em;}
      .card .val {font-size:1.5rem; font-weight:650; color:#1B2430; line-height:1.25;}
      .card .sub {font-size:.78rem; color:#5C6773;}
      .badge-ok {background:#E3F4EA; color:#1E6B43; padding:3px 12px; border-radius:999px; font-weight:600;}
      .badge-warn {background:#FDECEC; color:#A32A3A; padding:3px 12px; border-radius:999px; font-weight:600;}
    </style>
    <div class="hero">
      <h1>Variación 3 · Denoising α con Gauss-Seidel</h1>
      <p>Ruido gaussiano en toda la fotografía, modulado por patrones geométricos, y suavizado con
      u = (f + α·Σ vecinos) / (1 + 4α) programado con bucles explícitos.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def card(label: str, value: str, sub: str = "") -> str:
    return f'<div class="card"><div class="lbl">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>'


def fmt_psnr(v: float) -> str:
    return "∞" if np.isinf(v) else f"{v:.2f} dB"


# ----------------------------------------------------------------------------- estado
if "figures" not in st.session_state:
    st.session_state.figures = [s.to_dict() for s in preset("X")]
if "result" not in st.session_state:
    st.session_state.result = None

# ----------------------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("Parámetros")
    st.subheader("Ruido")
    sigma0 = st.slider("σ₀ · ruido base (toda la foto)", 1.0, 60.0, 10.0, 0.5,
                       help="Desviación estándar del ruido presente en TODA la imagen.")
    sigma_p = st.slider("σp · ruido adicional en patrones", 0.0, 120.0, 40.0, 1.0,
                        help="σ(i,j) = σ₀ + σp·P(i,j). Con 0 el ruido es uniforme.")
    seed = st.number_input("Semilla aleatoria", min_value=0, max_value=2**31 - 1, value=2026, step=1,
                           help="La misma semilla reproduce exactamente el mismo ruido.")

    st.subheader("Gauss-Seidel")
    alpha_choice = st.radio("α (suavizado)", ["0.5", "1.0", "2.0", "Otro"], horizontal=True, index=1)
    if alpha_choice == "Otro":
        alpha = st.number_input("α personalizado (> 0)", min_value=0.01, max_value=50.0, value=1.5, step=0.1)
    else:
        alpha = float(alpha_choice)
    eps_choice = st.radio("Tolerancia ε_s (%)", ["1.0", "0.1", "0.01", "Otra"], horizontal=True, index=1)
    if eps_choice == "Otra":
        eps_s = st.number_input("ε_s personalizada (% > 0)", min_value=0.0001, max_value=50.0, value=0.05,
                                step=0.01, format="%.4f")
    else:
        eps_s = float(eps_choice)
    max_iter = st.number_input("max_iter", min_value=1, max_value=20000, value=1000, step=50)
    engines = ["python"] + (["numba"] if numba_available() else [])
    engine = st.selectbox("Motor", engines, index=0,
                          help="'python': bucles for en Python puro (referencia). 'numba': los mismos bucles compilados.")
    st.caption("σ (ruido) y α (suavizado) son parámetros distintos.")

# ----------------------------------------------------------------------------- pestañas
tab_img, tab_pat, tab_noise, tab_run, tab_exp = st.tabs(
    ["① Imagen", "② Patrones", "③ Ruido", "④ Gauss-Seidel y resultados", "⑤ Experimentos"]
)

# ① imagen -------------------------------------------------------------------
with tab_img:
    src_mode = st.radio("Fuente", ["Foto de ejemplo", "Subir archivo"], horizontal=True)
    loaded = None
    image_name = None
    if src_mode == "Foto de ejemplo":
        name = st.selectbox("Fotografía", list(EXAMPLES))
        try:
            loaded = load_image(EXAMPLES[name])
            image_name = EXAMPLES[name].stem
        except Exception as exc:  # noqa: BLE001
            st.error(f"No se pudo cargar la foto de ejemplo: {exc}")
    else:
        up = st.file_uploader("PNG o JPG (recomendado entre 200×200 y 600×600 px)", type=["png", "jpg", "jpeg"])
        if up is not None:
            try:
                loaded = load_image(up.getvalue())
                image_name = Path(up.name).stem
            except ValueError as exc:
                st.error(str(exc))
        else:
            st.info("Sube una imagen o usa una foto de ejemplo.")
    if loaded is not None:
        for w in loaded.warnings:
            st.warning(w)
        c1, c2 = st.columns([2, 1])
        with c1:
            st.image(loaded.array, caption="Fotografía original (no se modifica)", use_container_width=True)
        with c2:
            st.markdown(card("Tamaño", f"{loaded.width} × {loaded.height}", "px"), unsafe_allow_html=True)
            st.markdown("")
            modo = "RGB · 3 matrices (R, G, B)" if loaded.mode == "RGB" else "Escala de grises · 1 matriz"
            st.markdown(card("Modo de procesamiento", modo, f"formato {loaded.format}"), unsafe_allow_html=True)
            st.markdown("")
            st.caption("Se convierte a float64 para iterar y cada canal se procesa por separado.")

# ② patrones -----------------------------------------------------------------
with tab_pat:
    if loaded is None:
        st.info("Primero carga una imagen en la pestaña ①.")
    else:
        left, right = st.columns([1, 1])
        with left:
            st.markdown("**Figuras activas**")
            ps = st.selectbox("Cargar un preset", PRESET_NAMES, format_func=lambda k: PRESET_LABELS[k])
            if st.button("Reemplazar figuras por este preset"):
                st.session_state.figures = [s.to_dict() for s in preset(ps)]
                st.rerun()

            with st.expander("➕ Añadir una figura", expanded=False):
                kind = st.selectbox("Tipo", list(KIND_LABELS), format_func=lambda k: KIND_LABELS[k])
                c1, c2 = st.columns(2)
                cx = c1.slider("Posición X (0–1)", 0.0, 1.0, 0.5, 0.01)
                cy = c2.slider("Posición Y (0–1)", 0.0, 1.0, 0.5, 0.01)
                size = c1.slider("Tamaño", 0.05, 1.6, 0.5, 0.01)
                thick = c2.slider("Grosor", 0.005, 0.25, 0.04, 0.005)
                angle = c1.slider("Orientación (°)", -180, 180, 0, 5)
                intensity = c2.slider("Intensidad relativa", 0.1, 1.0, 1.0, 0.05)
                extra = {}
                if kind in ("circle", "triangle", "rectangle", "polygon"):
                    extra["filled"] = st.checkbox("Relleno (interior con intensidad plena)", value=False)
                if kind == "polygon":
                    extra["sides"] = st.slider("Lados", 3, 12, 5)
                if kind == "rectangle":
                    extra["aspect"] = st.slider("Alto / ancho", 0.1, 2.0, 0.6, 0.05)
                if kind == "line":
                    extra["count"] = st.slider("Número de líneas paralelas", 1, 8, 1)
                    extra["spacing"] = st.slider("Separación", 0.03, 0.5, 0.15, 0.01)
                    extra["infinite"] = st.checkbox("Atraviesa toda la imagen", value=True)
                if st.button("Añadir figura"):
                    st.session_state.figures.append(
                        PatternSpec(kind, cx, cy, size, thick, float(angle), intensity, **extra).to_dict())
                    st.rerun()

            if not st.session_state.figures:
                st.caption("Sin figuras: el ruido será uniforme (caso base de la guía).")
            for n, fig_d in enumerate(st.session_state.figures):
                cc1, cc2 = st.columns([5, 1])
                cc1.markdown(
                    f"**{n + 1}. {KIND_LABELS[fig_d['kind']]}** — centro ({fig_d['cx']:.2f}, {fig_d['cy']:.2f}), "
                    f"tamaño {fig_d['size']:.2f}, grosor {fig_d['thickness']:.3f}, {fig_d['angle']:.0f}°")
                if cc2.button("✕", key=f"del{n}", help="Quitar figura"):
                    st.session_state.figures.pop(n)
                    st.rerun()
            st.caption("Las figuras se combinan por unión (máximo), así P permanece en [0, 1].")
        with right:
            try:
                specs = [PatternSpec(**d) for d in st.session_state.figures]
                P_prev = generate_pattern_map(specs, loaded.array.shape[:2])
                st.pyplot(viz.plot_pattern_map(P_prev, "Mapa P(i,j) que modula el ruido"), clear_figure=True)
            except ValueError as exc:
                st.error(f"Parámetros de figura inválidos: {exc}")

# ③ ruido --------------------------------------------------------------------
noisy_ready = False
if loaded is not None:
    try:
        specs = [PatternSpec(**d) for d in st.session_state.figures]
        P = generate_pattern_map(specs, loaded.array.shape[:2])
        nz = add_modulated_noise(loaded.array, P, sigma0, sigma_p, seed=int(seed))
        noisy_ready = True
    except ValueError as exc:
        st.error(f"No se pudo generar el ruido: {exc}")

with tab_noise:
    if not noisy_ready:
        st.info("Carga una imagen y configura patrones para generar el ruido.")
    else:
        m0 = compare(loaded.array, nz.noisy, nz.noisy)
        k1, k2, k3 = st.columns(3)
        k1.markdown(card("Ruido base σ₀", f"{sigma0:g}", "en toda la imagen"), unsafe_allow_html=True)
        k2.markdown(card("Dentro de las figuras", f"{sigma0 + sigma_p:g}", "σ₀ + σp (donde P = 1)"), unsafe_allow_html=True)
        k3.markdown(card("MSE / PSNR inicial", f"{m0['mse_inicial']:.1f}", fmt_psnr(m0['psnr_inicial'])),
                    unsafe_allow_html=True)
        st.markdown("")
        c1, c2, c3 = st.columns(3)
        c1.image(loaded.array, caption="Original", use_container_width=True)
        c2.pyplot(viz.plot_sigma_map(nz.sigma_map), clear_figure=True)
        c3.image(nz.noisy, caption="Contaminada f = clip(I + σ·Z)", use_container_width=True)
        st.caption(f"Semilla {nz.seed}. Realización independiente de Z por canal; el mapa σ es el mismo para R, G y B.")

# ④ Gauss-Seidel -------------------------------------------------------------
with tab_run:
    if not noisy_ready:
        st.info("Primero carga una imagen y genera el ruido.")
    else:
        est = loaded.width * loaded.height * (3 if loaded.mode == "RGB" else 1)
        if engine == "python" and est > 600 * 600 * 3 * 0.5:
            st.warning("Imagen grande con bucles en Python puro: puede tardar. Considera el motor numba o una imagen menor.")
        go = st.button("▶ Ejecutar Denoising α", type="primary")
        if go:
            bar = st.progress(0.0, text="Iterando…")

            def _cb(k, e):
                bar.progress(min(k / int(max_iter), 1.0), text=f"Iteración {k} · ε_a,max = {e:.4g} %")

            try:
                res = denoise(nz.noisy, alpha, eps_s, int(max_iter), engine=engine, progress_callback=_cb)
                bar.empty()
                st.session_state.result = {
                    "res": res, "noisy": nz.noisy, "original": loaded.array, "P": P, "seed": int(seed),
                    "sigma0": sigma0, "sigma_p": sigma_p, "mode": loaded.mode,
                    "figures": [dict(d) for d in st.session_state.figures],
                    "image_name": image_name or "imagen",
                }
                # Guardado automático de ESTA ejecución en el historial (una fila por cada pulsación)
                try:
                    met_now = compare(loaded.array, nz.noisy, res.u_uint8)
                    saved = rh.record_run(
                        RESULTS_DIR, image_name=image_name or "imagen", original=loaded.array,
                        noisy=nz.noisy, result=res, metrics=met_now,
                        figures=st.session_state.figures, sigma0=sigma0, sigma_p=sigma_p,
                        seed=int(seed), mode=loaded.mode)
                    st.session_state.last_saved = saved["id"]
                    st.session_state.save_error = None
                except OSError as exc:
                    st.session_state.last_saved = None
                    st.session_state.save_error = str(exc)
            except (ValueError, RuntimeError) as exc:
                bar.empty()
                st.error(f"Entrada inválida: {exc}")

        out = st.session_state.result
        if st.session_state.get("save_error"):
            st.error(f"La ejecución NO se pudo guardar en el historial: {st.session_state.save_error}")
        elif st.session_state.get("last_saved"):
            st.success(f"✔ Ejecución guardada en la pestaña ⑤ (id `{st.session_state.last_saved}`).")
        if out is not None:
            res = out["res"]
            met = compare(out["original"], out["noisy"], res.u_uint8)
            badge = ('<span class="badge-ok">✔ Convergió</span>' if res.converged else
                     '<span class="badge-warn">⚠ Alcanzó max_iter sin cumplir la tolerancia</span>')
            st.markdown(f"**Estado:** {badge}", unsafe_allow_html=True)
            c = st.columns(5)
            c[0].markdown(card("Iteraciones", str(res.iterations), f"máx. {res.max_iter}"), unsafe_allow_html=True)
            c[1].markdown(card("Tiempo", f"{res.elapsed_s:.2f} s", f"motor {res.engine}"), unsafe_allow_html=True)
            c[2].markdown(card("Error máx. final", f"{res.final_error:.4g} %", f"ε_s = {res.eps_s:g} %"), unsafe_allow_html=True)
            c[3].markdown(card("MSE", f"{met['mse_final']:.1f}", f"inicial {met['mse_inicial']:.1f}"), unsafe_allow_html=True)
            c[4].markdown(card("PSNR", fmt_psnr(met['psnr_final']), f"inicial {fmt_psnr(met['psnr_inicial'])}"),
                          unsafe_allow_html=True)
            if met["mse_final"] > met["mse_inicial"]:
                st.warning("Con estos parámetros el MSE final es mayor que el inicial: el suavizado perdió más "
                           "detalle del que eliminó de ruido.")
            st.markdown("")
            st.pyplot(viz.plot_comparison(out["original"], out["noisy"], res.u_uint8, out["P"], met),
                      clear_figure=True)
            g1, g2 = st.columns([3, 2])
            with g1:
                st.pyplot(viz.plot_convergence(res.history, res.eps_s, res.history_per_channel,
                                               converged=res.converged), clear_figure=True)
            with g2:
                st.markdown("**Tabla de parámetros**")
                params = {
                    "α": res.alpha, "ε_s (%)": res.eps_s, "max_iter": res.max_iter, "motor": res.engine,
                    "σ₀": out["sigma0"], "σp": out["sigma_p"], "semilla": out["seed"],
                    "figuras": len(out["figures"]), "modo": out["mode"],
                    "iteraciones": res.iterations, "convergió": "sí" if res.converged else "no (max_iter)",
                    "tiempo (s)": round(res.elapsed_s, 4),
                    "MSE inicial": round(met["mse_inicial"], 3), "MSE final": round(met["mse_final"], 3),
                    "PSNR inicial (dB)": round(met["psnr_inicial"], 3), "PSNR final (dB)": round(met["psnr_final"], 3),
                }
                st.dataframe(pd.DataFrame({"parámetro": list(params), "valor": [str(v) for v in params.values()]}),
                             hide_index=True, use_container_width=True)

            st.markdown("**Descargas**")
            d1, d2, d3, d4 = st.columns(4)
            d1.download_button("🖼 Imagen procesada (PNG)", to_png_bytes(res.u_uint8), "imagen_procesada.png", "image/png")
            d2.download_button("🖼 Imagen contaminada (PNG)", to_png_bytes(out["noisy"]), "imagen_contaminada.png", "image/png")
            hist_df = pd.DataFrame({"iteracion": range(1, res.iterations + 1), "eps_a_max_pct": res.history})
            d3.download_button("📈 Historial de error (CSV)", hist_df.to_csv(index=False), "historial_error.csv", "text/csv")
            payload = {"parametros": {k: str(v) for k, v in params.items()}, "figuras": out["figures"],
                       "estado": res.status}
            d4.download_button("🧾 Resultados (JSON)", json.dumps(payload, indent=2, ensure_ascii=False),
                               "resultados.json", "application/json")

# ⑤ experimentos --------------------------------------------------------------
ERR_CFG = {"error_final_pct": st.column_config.NumberColumn(
    "Error final ε_a,max (%)", format="%.4f",
    help="Error relativo porcentual máximo de la última iteración (el que se compara con la tolerancia ε_s).")}


def _fmt_df(d: pd.DataFrame) -> pd.DataFrame:
    return d.round(6)


with tab_exp:
    hist = rh.load_history(RESULTS_DIR)
    sub_hist, sub_batch = st.tabs([f"🗂 Mis ejecuciones ({len(hist)})", "📊 Experimentos por lote (script)"])

    # ---- historial de la interfaz: una fila por cada ejecución --------------------------------
    with sub_hist:
        if hist.empty:
            st.info("Aún no hay ejecuciones. Cada vez que pulses «▶ Ejecutar Denoising α» en la pestaña ④ "
                    "se guardará aquí automáticamente con sus parámetros y resultados.")
        else:
            st.markdown(f"**{len(hist)} ejecuciones guardadas** en `results/{rh.HISTORY_NAME}` "
                        "(se conservan al cerrar la aplicación).")
            f1, f2, f3, f4 = st.columns(4)
            h_img = f1.multiselect("Foto", sorted(hist.imagen.dropna().unique()),
                                   default=sorted(hist.imagen.dropna().unique()), key="h_img")
            h_pat = f2.multiselect("Patrón", sorted(hist.patron.dropna().unique()),
                                   default=sorted(hist.patron.dropna().unique()), key="h_pat")
            h_alp = f3.multiselect("α", sorted(hist.alpha.dropna().unique()),
                                   default=sorted(hist.alpha.dropna().unique()), key="h_alp")
            h_eps = f4.multiselect("Tolerancia (%)", sorted(hist.tolerancia_pct.dropna().unique()),
                                   default=sorted(hist.tolerancia_pct.dropna().unique()), key="h_eps")
            hsel = hist[hist.imagen.isin(h_img) & hist.patron.isin(h_pat) & hist.alpha.isin(h_alp)
                        & hist.tolerancia_pct.isin(h_eps)]
            cols_show = ["id", "fecha", "imagen", "patron", "sigma0", "sigma_p", "semilla", "alpha",
                         "tolerancia_pct", "max_iter", "iteraciones", "convergio", "error_final_pct", "tiempo_s",
                         "mse_inicial", "mse_final", "psnr_inicial", "psnr_final"]
            st.dataframe(_fmt_df(hsel[cols_show].iloc[::-1]), hide_index=True, use_container_width=True, height=340,
                         column_config=ERR_CFG)

            d1, d2 = st.columns(2)
            d1.download_button("⬇ Descargar historial completo (CSV)", (RESULTS_DIR / rh.HISTORY_NAME).read_bytes(),
                               rh.HISTORY_NAME, "text/csv")
            d2.download_button("⬇ Descargar selección filtrada (CSV)", hsel.to_csv(index=False),
                               "historial_filtrado.csv", "text/csv")

            with st.expander("🔍 Ver una ejecución (imágenes y figuras usadas)"):
                rid = st.selectbox("Ejecución", list(hist["id"].iloc[::-1]), key="h_view")
                row = hist[hist["id"] == rid].iloc[0]
                rd = rh.run_dir(RESULTS_DIR, rid)
                if (rd / "procesada.png").exists():
                    v1, v2 = st.columns(2)
                    v1.image(str(rd / "contaminada.png"), caption="Contaminada", use_container_width=True)
                    v2.image(str(rd / "procesada.png"),
                             caption=f"Procesada · α={row.alpha:g} · ε_s={row.tolerancia_pct:g} % · "
                                     f"{int(row.iteraciones)} it.", use_container_width=True)
                else:
                    st.caption("No hay imágenes guardadas para esta ejecución.")
                st.caption(f"Patrón: {row.patron}")
                st.json(json.loads(row.figuras_json) if isinstance(row.figuras_json, str) else [])

            with st.expander("🗑 Eliminar ejecuciones"):
                to_del = st.multiselect("Selecciona las ejecuciones a borrar", list(hist["id"].iloc[::-1]), key="h_del")
                b1, b2 = st.columns(2)
                if b1.button("Borrar seleccionadas", disabled=not to_del):
                    rh.delete_runs(RESULTS_DIR, to_del)
                    st.rerun()
                confirm = b2.checkbox("Confirmo que quiero vaciar TODO el historial")
                if b2.button("Vaciar historial", disabled=not confirm):
                    rh.clear_history(RESULTS_DIR)
                    st.session_state.last_saved = None
                    st.rerun()

    # ---- experimentos por lote (script) ------------------------------------------------------------
    with sub_batch:
        csv = RESULTS_DIR / "experiment_results.csv"
        if not csv.exists():
            st.info("Aún no hay resultados por lote. Ejecuta: `python experiments/run_experiments.py`")
        else:
            df = pd.read_csv(csv)
            st.markdown(f"**{len(df)} ejecuciones reales** (semillas registradas en `results/parametros.json`).")
            f1, f2, f3 = st.columns(3)
            photos = f1.multiselect("Foto", sorted(df.imagen.unique()), default=sorted(df.imagen.unique()), key="b_img")
            pats = f2.multiselect("Patrón", sorted(df.patron.unique()), default=sorted(df.patron.unique()), key="b_pat")
            alphas = f3.multiselect("α", sorted(df.alpha.unique()), default=sorted(df.alpha.unique()), key="b_alp")
            sel = df[df.imagen.isin(photos) & df.patron.isin(pats) & df.alpha.isin(alphas)]
            show = sel[["imagen", "patron", "alpha", "tolerancia_pct", "iteraciones", "convergio", "error_final_pct", "tiempo_s",
                        "mse_inicial", "mse_final", "psnr_inicial", "psnr_final"]]
            st.dataframe(show.round(3), hide_index=True, use_container_width=True, height=360, column_config=ERR_CFG)
            st.download_button("Descargar CSV completo", csv.read_bytes(), "experiment_results.csv", "text/csv")
            gal = RESULTS_DIR / "imagenes" / "galeria_ruido.png"
            if gal.exists():
                st.image(str(gal), caption="Imágenes contaminadas por patrón (resultados de los experimentos)",
                         use_container_width=True)
