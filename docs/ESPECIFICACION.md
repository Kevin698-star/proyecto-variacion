# Especificación y diseño (Fases 1 y 2)

## Objetivo
Contaminar una fotografía con ruido gaussiano en toda su extensión, con desviación local modulada por un mapa
geométrico, y suavizarla con la **Variación 3 (Denoising α)** mediante Gauss-Seidel.
No se dibujan figuras sobre la foto ni se rellenan regiones (eso sería la Variación 1).

## Modelo matemático
- Patrón: `P(i,j) ∈ [0,1]`. Ruido: `σ(i,j) = σ₀ + σp·P(i,j)`, `Z ~ N(0,1)`,
  `f = clip(I + σ·Z, 0, 255)`, redondeada a `uint8`. `σ₀ > 0`, `σp ≥ 0`.
- Máscara: `B = 1` en interiores, `0` en el borde de 1 píxel. **No** es el mapa `P`.
- Actualización (in situ, orden fila a fila): `u[i,j] = (f[i,j] + α·(u[i-1,j] + u[i+1,j] + u[i,j-1] + u[i,j+1])) / (1+4α)`.
- Error: `ε_a[i,j] = |(u_act − u_ant)/(u_act + 1e-8)|·100`; `ε_a,max = max ε_a`; se evalúa al terminar cada iteración.
  Parada: `ε_a,max < ε_s` o `max_iter`. "Convergió" y "alcanzó max_iter" se reportan por separado.
- Métricas: `MSE = (1/N)Σ(I−J)²`, `PSNR = 10·log₁₀(255²/MSE)` (∞ si MSE = 0), conjuntas en RGB, siempre contra la original.

## Por qué converge
La ecuación de cada píxel interior tiene diagonal `1+4α` y suma de los coeficientes fuera de la diagonal `4α`.
Como `1+4α > 4α`, la matriz es estrictamente diagonal dominante y Gauss-Seidel converge para todo α > 0.
El radio espectral de Gauss-Seidel es el cuadrado del de Jacobi: ρ_J ≈ 4α/(1+4α)·cos(π/N), así que
ρ_GS ≈ 0.44 (α = 0.5), 0.64 (α = 1), 0.79 (α = 2); coincide con lo medido (ver `ANALISIS_RESULTADOS.md`).

## Cómo aparecen las figuras
Cada figura se define con distancia al trazo (segmentos, circunferencias, aristas de polígonos convexos) y se convierte
en intensidad con un borde suave. Varias figuras se unen por máximo. Donde `P = 1` el ruido tiene desviación `σ₀+σp`;
fuera, `σ₀`. La figura se percibe como zona más granulada y no como un color distinto.

## Riesgos y límites
Suavizado pasa-bajos (pierde detalle), sensibilidad del error relativo a píxeles casi negros, recorte del ruido en
negro/blanco puro y costo de los bucles en Python para imágenes grandes. Detalle en el README.

## Decisiones confirmadas
Las del cuadro "Decisiones de diseño" del README (aprobadas con las opciones recomendadas en la Fase 1).
