# Análisis de resultados (datos reales)

Fuente: `results/experiment_results.csv` (90 ejecuciones), `results/contraste_patrones.csv` y
`results/sensibilidad_ruido.csv`. Reproducible con `python experiments/run_experiments.py`.

**Configuración.** 2 fotos (`foto_1_astronauta` 320×320, semilla 2026; `foto_2_gato` 320×213, semilla 2027),
5 patrones (ninguno, X, círculos, líneas, triángulo+rectángulo+polígono), σ₀ = 10, σp = 40 (0 en "ninguno"),
α ∈ {0.5, 1, 2}, ε_s ∈ {1, 0.1, 0.01} %, `max_iter` = 1000, motor `python`.
Las 90 ejecuciones convergieron (máximo 39 iteraciones); ninguna llegó a `max_iter`.
Los tiempos se midieron en el entorno de desarrollo (CPU de 2 núcleos) y cambiarán en otra máquina.

## 1. Influencia de α en el suavizado

PSNR final (dB) con ε_s = 0.1 %:

| Foto | Patrón | PSNR inicial | α = 0.5 | α = 1 | α = 2 |
|---|---|---|---|---|---|
| astronauta | ninguno | 28.57 | **28.82** | 26.68 | 24.52 |
| astronauta | X | 21.68 | **25.88** | 25.22 | 23.78 |
| astronauta | círculos | 20.83 | **25.48** | 25.04 | 23.71 |
| astronauta | líneas | 20.20 | **24.88** | 24.60 | 23.42 |
| astronauta | figuras | 21.68 | **25.85** | 25.18 | 23.74 |
| gato | ninguno | 28.14 | **32.43** | 31.66 | 30.17 |
| gato | X | 22.08 | 28.37 | **29.30** | 29.04 |
| gato | círculos | 21.51 | 28.02 | **29.12** | 29.01 |
| gato | líneas | 20.08 | 26.70 | 28.05 | **28.28** |
| gato | figuras | 22.11 | 28.51 | **29.47** | 29.20 |

- Un α mayor suaviza más: reduce más la varianza del ruido, pero también emborrona el detalle real.
- **Mayor α no es siempre mejor.** En el astronauta el mejor α fue 0.5 en todos los patrones. Con ruido uniforme
  moderado (σ₀ = 10) los valores α = 1 y α = 2 dejaron la imagen **peor** que la contaminada
  (PSNR 26.68 y 24.52 frente a 28.57 dB).
- El mejor α depende de la foto y de la cantidad de ruido. En la prueba de sensibilidad (patrón X, σp = 40,
  ε_s = 0.1 %) el gato pasó de α = 1 (σ₀ = 3: 30.39 dB) a α = 2 (σ₀ = 25: 27.24 dB), es decir, más ruido
  favorece un α mayor. En el astronauta el mejor α fue 0.5 para σ₀ = 3 y σ₀ = 10, y 1 para σ₀ = 25.
- Probable explicación (no verificada experimentalmente aquí): el astronauta tiene más bordes y texturas finas
  por píxel, así que el emborronamiento le cuesta más.

## 2. Influencia de la tolerancia en las iteraciones

Promedio sobre las 10 ejecuciones de cada celda (2 fotos × 5 patrones) (iteraciones / tiempo en s):

| α | ε_s = 1 % | ε_s = 0.1 % | ε_s = 0.01 % |
|---|---|---|---|
| 0.5 | 8.8 / 0.23 | 11.4 / 0.29 | 14.5 / 0.36 |
| 1.0 | 11.7 / 0.30 | 16.7 / 0.42 | 21.7 / 0.55 |
| 2.0 | 16.3 / 0.42 | 25.5 / 0.65 | 34.7 / 0.91 |

- Bajar la tolerancia siempre exige igual o más iteraciones, y mayor α exige más iteraciones.
- La caída del error es geométrica (recta en escala logarítmica, ver `*_convergencia.png`). La razón entre errores
  consecutivos en la cola, medida en astronauta + X, fue 0.434 / 0.631 / 0.787 para α = 0.5 / 1 / 2, muy cercana
  al radio espectral teórico de Gauss-Seidel para este esquema, ρ_GS ≈ (4α/(1+4α))² · cos²(π/N) = 0.444 / 0.64 / 0.79.
  Por eso α grande converge más lento.
- **La tolerancia casi no cambia la calidad.** Entre ε_s = 1 % y 0.01 % el PSNR final varió como máximo 0.018 dB
  (promedio 0.004 dB), mientras que el tiempo medio pasó de 0.315 s a 0.605 s. Una tolerancia más estricta no
  produce una imagen mejor; solo cuesta más.

## 3. Tiempo de ejecución

El tiempo es proporcional a (iteraciones × píxeles × canales). Por iteración: ≈ 0.031 s (astronauta, 320×320×3)
y ≈ 0.018 s (gato, 320×213×3). Las 90 ejecuciones sumaron 41 s.

## 4. Patrones y contraste del ruido

Razón entre el error absoluto medio |f − I| dentro del patrón (P > 0.5) y fuera (P = 0):

| Patrón | Área con P > 0.5 (astronauta / gato) | Contraste inicial (astr. / gato) | Tras procesar, α = 1, ε = 0.1 % |
|---|---|---|---|
| X | 19.6 % / 14.6 % | 4.50 / 4.69 | 2.09 / 2.70 |
| Círculos | 24.8 % / 17.1 % | 4.58 / 4.68 | 2.09 / 2.84 |
| Líneas | 30.8 % / 26.1 % | 4.38 / 4.64 | 2.24 / 2.75 |
| Figuras | 20.3 % / 14.0 % | 4.37 / 4.72 | 2.18 / 2.63 |

- El contraste entre ruido dentro y fuera es parecido para todos los patrones (≈ 4.4–4.7). Lo fija el cociente
  (σ₀+σp)/σ₀ = 5, reducido por el recorte a [0, 255]; la forma de la figura casi no influye.
- La forma sí cambia **cuánta imagen** queda con ruido fuerte: las líneas cubren más área (26–31 %) y fueron el
  patrón con menor PSNR final en ambas fotos.
- Tras el suavizado el contraste baja a ≈ 2.1–2.8: las figuras siguen siendo detectables pero mucho más tenues,
  y esa diferencia residual incluye también el detalle perdido de la foto.

## 5. ¿Se reduce el ruido sin destruir detalles?

Con ruido moderado y patrones, sí en términos de PSNR: el MSE bajó, en promedio, 3.2–3.6 veces entre la imagen
contaminada y la procesada (ε_s = 0.1 %), pero a costa de suavizar bordes (ver `*_comparacion_alpha.png`).
Con ruido bajo y uniforme el suavizado puede perjudicar (sección 1).

## 6. Configuración con mejor equilibrio

No hay una configuración universal; con estos datos:

- **ε_s = 0.1 %** es suficiente (la calidad con 0.01 % es prácticamente idéntica y cuesta ≈ 33 % más de tiempo).
- **α = 0.5 a 1** fue lo más seguro. α = 0.5 ganó en el astronauta y con ruido uniforme; α = 1 ganó en el gato con patrones.
  α = 2 solo ganó con ruido alto (σ₀ = 25, gato) y en el patrón de líneas del gato.

## Limitaciones del análisis

Solo dos fotos, una semilla por foto y un único par (σ₀, σp) en el experimento principal; no se calcularon
intervalos de confianza. Las conclusiones valen para estas condiciones y deben contrastarse con más fotos
antes de generalizarse.
