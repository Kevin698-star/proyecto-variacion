# Variación 3 · Denoising α con Gauss-Seidel y ruido modulado por patrones

Proyecto Final — Algoritmos Numéricos para Ingeniería (167403), Universidad de Pamplona.

Aplicación en Python (Streamlit) que:

1. carga una fotografía (PNG/JPG),
2. genera un mapa geométrico `P(i,j) ∈ [0,1]` (X, círculos, líneas, triángulos, rectángulos, polígonos),
3. contamina **toda** la foto con ruido gaussiano cuya desviación local es `σ(i,j) = σ₀ + σp·P(i,j)`
   (las figuras se perciben por la concentración del ruido; no se dibuja nada encima),
4. suaviza con la fórmula oficial de la Variación 3, programada con bucles `for` explícitos (Gauss-Seidel):

   `u[i,j] = ( f[i,j] + α·(u[i-1,j] + u[i+1,j] + u[i,j-1] + u[i,j+1]) ) / (1 + 4α)`

5. mide iteraciones, tiempo, error ε_a,max, MSE y PSNR, y muestra/descarga los resultados.

## Instalación y ejecución

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py                 # interfaz gráfica
```

Pruebas y experimentos:

```bash
pip install -r requirements-dev.txt  # pytest + scikit-image (referencia) + numba (opcional)
python -m pytest -q                  # 106 pruebas
python experiments/run_experiments.py            # experimento completo (≈ 1 min) -> results/
python experiments/run_experiments.py --quick    # prueba rápida
```

## Estructura

```
app.py                      interfaz Streamlit (solo UI; sin lógica matemática)
src/
  image_loader.py           carga/validación; RGB (3 matrices) o gris (1 matriz); original intacta
  pattern_generator.py      figuras -> P(i,j) en [0,1] (independiente de la máscara B)
  noise_generator.py        σ(i,j), Z ~ N(0,1), f = clip(I + σZ)
  gauss_seidel.py           máscara B + barrido Gauss-Seidel (bucles explícitos) + bucle de iteraciones
  convergence.py            ε_a, ε_a,max y criterio de parada
  metrics.py                MSE, PSNR
  visualization.py          gráficas (Matplotlib)
tests/                      106 pruebas (unitarias, integración, interfaz)
experiments/run_experiments.py   experimentos reproducibles
images/test_1, test_2       2 fotografías de prueba
results/                    resultados REALES: CSV, tabla, imágenes, gráficas
docs/                       especificación, análisis de resultados, guion de sustentación
```

Se añadió `experiments/` y `tests/test_integration.py`, `test_image_loader.py`, `test_experiments.py`,
`test_app.py` respecto a la estructura sugerida en el enunciado, para que los experimentos sean un
comando reproducible y la interfaz tenga prueba de humo.

## Qué viene de la guía y qué es decisión de diseño

**Requisitos de la guía oficial (`explicacion_proyecto.pdf`)**

- Fórmula de la Variación 3 y máscara `B = 1` en **todos** los píxeles interiores.
- Dos ciclos `for` sobre cada capa R, G, B; `float64`; actualización inmediata (Gauss-Seidel); bordes fijos.
- Error `ε_a = |(u_act − u_ant)/(u_act + 1e-8)|·100`, máximo global, parada con `ε_a,max < ε_s` o `max_iter`.
- α ∈ {0.5, 1.0, 2.0}; ε_s ∈ {1.0, 0.1, 0.01} %; 2 imágenes reales; MSE, PSNR, tiempo, iteraciones,
  gráfica de ε_a vs iteración, botón de descarga, interfaz Streamlit o Tkinter.

**Extensión pedida para este grupo (no está en la guía)**: modulación del ruido por patrones geométricos.
El caso base de la guía (ruido uniforme) se obtiene con σp = 0 o sin figuras y se incluye en los experimentos.

**Decisiones de diseño (documentadas, no impuestas por la guía)**

| Tema | Decisión |
|---|---|
| Valor inicial | `u⁰ = f`; ε_a se evalúa desde la iteración 1 |
| Ruido por canal | `Z` independiente en R, G y B; mismo mapa σ para los tres |
| Imagen contaminada | se redondea a `uint8` (es una fotografía) y ese `f` entra al algoritmo |
| Parada con 3 canales | `ε_a,max` = máximo sobre los tres canales; se detiene cuando los tres cumplen |
| Conversión final | `np.rint` + `clip` + `uint8` (la guía usa `astype`, que trunca) |
| Métricas | conjuntas sobre los tres canales (`N = H·W·3`), siempre contra la original |
| Escala de grises | una sola matriz 2D (sin replicar a RGB) |
| Superposición de figuras | unión por máximo; trazo con borde suave de 1.5 px |
| Motor | bucle Python puro por defecto; `numba` opcional con los mismos bucles |
| MSE/PSNR | implementación propia (3 líneas de NumPy); scikit-image solo como referencia en pruebas |

## Verificación

- `tests/test_gauss_seidel.py` incluye: cálculo manual de una iteración (distingue Gauss-Seidel de Jacobi),
  **reproducción de la Tabla 1 oficial de la guía** (con α → ∞ la fórmula se reduce a la Ecuación 1),
  comparación de la solución convergida contra `numpy.linalg.solve`, bordes fijos, `f` intacta y
  distinción entre "convergió" y "alcanzó max_iter".
- `tests/test_metrics.py` contrasta MSE/PSNR con scikit-image y con casos calculados a mano.
- `tests/test_noise.py` comprueba que el ruido está en toda la imagen, que la desviación dentro de las figuras
  es σ₀+σp y fuera σ₀, la reproducibilidad por semilla y que la original no cambia.

## Resultados experimentales

Ver `results/tabla_comparativa.md` (90 ejecuciones reales), `results/experiment_results.csv`,
`results/imagenes/` y el análisis en `docs/ANALISIS_RESULTADOS.md`.

## Limitaciones conocidas

- El suavizado es un filtro pasa-bajos: reduce ruido pero también detalle; no restaura la foto original.
  Con ruido bajo y α alto el PSNR final puede ser **menor** que el de la imagen contaminada (se observó).
- El criterio relativo de ε_a es sensible a píxeles casi negros (denominador ≈ 1e-8).
- El recorte a [0,255] sesga el ruido cerca de negro/blanco puro; las figuras se ven menos allí.
- Los tiempos dependen de la máquina; los de `results/` se midieron en el entorno de desarrollo (CPU de 2 núcleos).
- Con bucles en Python puro, imágenes mayores a ~600×600 px pueden tardar (la interfaz avisa).
- Las fotos de prueba son muestras del paquete scikit-image (astronauta: dominio público NASA; gato: CC0),
  reducidas a ≤ 320 px. Pueden sustituirse por fotos propias en `images/test_1` y `images/test_2`
  y volver a ejecutar `experiments/run_experiments.py`.

## Historial de ejecuciones (pestaña ⑤)

Cada vez que se pulsa **▶ Ejecutar Denoising α** se guarda automáticamente una fila nueva en
`results/historial_ejecuciones.csv` (nunca se sobrescribe) con: foto, patrón/figuras usadas, σ₀, σp, semilla,
α, tolerancia, max_iter, motor, iteraciones, estado de convergencia, tiempo, error final, MSE y PSNR
(inicial y final). Además, `results/ejecuciones/<id>/` conserva la imagen contaminada, la procesada, el
historial de error y los parámetros de esa ejecución.

La pestaña ⑤ tiene dos sub-pestañas: **Mis ejecuciones** (historial de la interfaz, con filtros, vista
detallada, descarga y borrado) y **Experimentos por lote** (resultados del script `run_experiments.py`).
La carpeta de resultados puede cambiarse con la variable de entorno `DENOISING_RESULTS_DIR`.
