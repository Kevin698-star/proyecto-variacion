# Guion de sustentación (15 min: 10 de demo + 5 de preguntas)

## Demo en vivo (≈ 10 min)
1. **(1 min) Problema.** Foto con ruido en toda la imagen; queremos suavizarla sin borrarla. Fórmula de la Variación 3 y papel de α.
2. **(1 min) Pestaña ① Imagen.** Cargar foto; se convierte a `float64` y cada canal R, G, B se procesa por separado.
3. **(2 min) Pestañas ② y ③.** Elegir "X" o "Círculos": el mapa `P` y el mapa σ. Subir σp y mostrar que el ruido
   está en toda la foto pero más intenso en la figura. Cambiar la semilla y volver a la misma (reproducibilidad).
4. **(3 min) Pestaña ④.** Ejecutar con α = 1, ε_s = 0.1 %: iteraciones, tiempo, estado "Convergió", MSE/PSNR y gráfica de ε_a.
   Repetir con α = 0.5 y 2; comparar suavizado y PSNR. Poner `max_iter = 3` y mostrar el aviso de "no convergió".
5. **(1 min) Código.** Abrir `gauss_seidel.py`: los dos `for`, el `if B[i][j] == 1`, uso de `up[j]` (nuevo) y `dn[j]` (viejo).
6. **(2 min) Resultados.** Pestaña ⑤ y `results/tabla_comparativa.md`: efecto de α y de ε_s, y el caso de α alto que empeora la foto.

## Preguntas probables
- **¿Qué hace α?** Es el peso de los vecinos frente al dato ruidoso `f`. α pequeño: se parece más a `f` (poco suavizado);
  α grande: más promedio de vecinos (más suavizado, más desenfoque).
- **¿Qué es Gauss-Seidel y en qué se distingue de Jacobi?** Usa de inmediato los valores recién calculados (arriba e izquierda)
  en la misma pasada. La prueba `test_it_is_not_jacobi` lo demuestra con una iteración hecha a mano.
- **¿Por qué converge?** Matriz estrictamente diagonal dominante: diagonal `1+4α` frente a `4α`.
- **¿Por qué α grande tarda más?** El radio espectral `(4α/(1+4α))²` se acerca a 1: 0.44, 0.64, 0.79 para α = 0.5, 1, 2.
- **¿Qué es la máscara B aquí?** 1 en todo el interior y 0 en el borde; el borde queda fijo. No es el patrón geométrico.
- **¿Para qué sirve `+1e-8`?** Evitar división por cero si un píxel vale 0. Un píxel casi negro puede inflar ε_a.
- **¿Qué significa "alcanzó max_iter"?** Se acabó el presupuesto de iteraciones sin cumplir la tolerancia; no se declara convergencia.
- **¿Qué es σ y en qué se distingue de α?** σ es la desviación del ruido que se añade; α es el parámetro del suavizado.
- **¿Se restaura la foto original?** No. El suavizado es pasa-bajos; reduce ruido pero también detalle. Con poco ruido y α alto el PSNR baja.
- **¿Por qué MSE/PSNR sobre los tres canales?** Un único criterio (N = H·W·3) para comparar todos los experimentos.
- **¿Cómo se verificó el algoritmo?** Iteración a mano, Tabla 1 de la guía reproducida, comparación con `numpy.linalg.solve`,
  MSE/PSNR contra scikit-image.
- **¿Por qué una tolerancia más estricta no mejora la imagen?** El PSNR cambió ≤ 0.018 dB entre 1 % y 0.01 %; solo sube el costo.

## Cierre
Resultado reproducible (`python experiments/run_experiments.py`), 106 pruebas pasando, límites conocidos expuestos.
