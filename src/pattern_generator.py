"""Generador de patrones geométricos.

Produce un mapa ``P(i, j)`` en [0, 1] que describe *dónde* el ruido será más
intenso.  Es una estructura independiente de la máscara ``B`` de Gauss-Seidel.

Convenciones
------------
* Las posiciones ``cx, cy`` se dan en coordenadas normalizadas (0..1), por lo que
  el mismo patrón sirve para cualquier resolución.  ``cx`` recorre columnas y
  ``cy`` recorre filas.
* ``size`` y ``thickness`` son fracciones de ``min(alto, ancho)``.
* ``angle`` está en grados, medido en sentido horario en pantalla
  (0° = horizontal, 90° = vertical, 45° = diagonal).
* Cada trazo tiene intensidad 1 dentro de su grosor y cae linealmente a 0 en un
  borde suave de ``feather`` píxeles (antialiasing).
* La superposición de varias figuras es la **unión por máximo**, lo que mantiene
  ``P`` dentro de [0, 1] sin saturar artificialmente.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, List, Sequence, Tuple

import numpy as np

PATTERN_KINDS = ("x", "circle", "line", "triangle", "rectangle", "polygon")

KIND_LABELS = {
    "x": "X",
    "circle": "Círculo",
    "line": "Líneas",
    "triangle": "Triángulo",
    "rectangle": "Rectángulo",
    "polygon": "Polígono",
}


@dataclass
class PatternSpec:
    """Descripción de una figura.

    Parámetros comunes
    ------------------
    kind       : uno de ``PATTERN_KINDS``.
    cx, cy     : centro normalizado (0..1).
    size       : tamaño característico (fracción de min(alto, ancho)).
                 x: longitud de cada diagonal; circle: diámetro; line: longitud
                 del segmento (si ``infinite`` es False); triangle/polygon:
                 diámetro de la circunferencia circunscrita; rectangle: ancho.
    thickness  : grosor del trazo (fracción de min(alto, ancho)).
    angle      : orientación en grados.
    intensity  : factor 0..1 que multiplica el mapa de esta figura.
    filled     : si True, el interior de la figura cerrada vale 1.

    Parámetros específicos
    ----------------------
    sides      : número de lados del polígono regular (>= 3).
    aspect     : alto/ancho del rectángulo.
    count      : número de líneas paralelas (kind="line").
    spacing    : separación entre líneas paralelas (fracción de min(alto, ancho)).
    infinite   : si True la línea atraviesa toda la imagen.
    """

    kind: str
    cx: float = 0.5
    cy: float = 0.5
    size: float = 0.5
    thickness: float = 0.03
    angle: float = 0.0
    intensity: float = 1.0
    filled: bool = False
    sides: int = 5
    aspect: float = 0.6
    count: int = 1
    spacing: float = 0.15
    infinite: bool = True

    def validate(self) -> None:
        if self.kind not in PATTERN_KINDS:
            raise ValueError(f"Tipo de patrón desconocido: {self.kind!r}. Opciones: {PATTERN_KINDS}")
        for name in ("cx", "cy"):
            v = getattr(self, name)
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"{name} debe estar en [0, 1], recibido {v}")
        if self.size <= 0:
            raise ValueError("size debe ser > 0")
        if self.thickness <= 0:
            raise ValueError("thickness debe ser > 0")
        if not (0.0 <= self.intensity <= 1.0):
            raise ValueError("intensity debe estar en [0, 1]")
        if self.kind == "polygon" and int(self.sides) < 3:
            raise ValueError("Un polígono necesita al menos 3 lados")
        if self.kind == "rectangle" and self.aspect <= 0:
            raise ValueError("aspect debe ser > 0")
        if self.kind == "line" and int(self.count) < 1:
            raise ValueError("count debe ser >= 1")

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Geometría auxiliar (todo vectorizado sobre la malla de píxeles)
# ---------------------------------------------------------------------------
def _grid(shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Devuelve (X, Y) con las coordenadas de columna y fila de cada píxel."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    return xx.astype(np.float64), yy.astype(np.float64)


def _dist_to_segment(X, Y, p0, p1) -> np.ndarray:
    """Distancia euclídea de cada píxel al segmento p0-p1."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    seg2 = dx * dx + dy * dy
    if seg2 == 0:
        return np.hypot(X - x0, Y - y0)
    t = ((X - x0) * dx + (Y - y0) * dy) / seg2
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(X - (x0 + t * dx), Y - (y0 + t * dy))


def _dist_to_infinite_line(X, Y, point, angle_rad) -> np.ndarray:
    dx, dy = np.cos(angle_rad), np.sin(angle_rad)
    return np.abs((X - point[0]) * dy - (Y - point[1]) * dx)


def _polygon_distance(X, Y, vertices: Sequence[Tuple[float, float]], filled: bool) -> np.ndarray:
    """Distancia al contorno de un polígono convexo; 0 en el interior si ``filled``."""
    n = len(vertices)
    d = np.full(X.shape, np.inf)
    for k in range(n):
        d = np.minimum(d, _dist_to_segment(X, Y, vertices[k], vertices[(k + 1) % n]))
    if filled:
        # Punto interior de un polígono convexo: todos los productos cruzados
        # tienen el mismo signo.
        signs = []
        for k in range(n):
            x0, y0 = vertices[k]
            x1, y1 = vertices[(k + 1) % n]
            signs.append((x1 - x0) * (Y - y0) - (y1 - y0) * (X - x0))
        signs = np.stack(signs)
        inside = np.all(signs >= 0, axis=0) | np.all(signs <= 0, axis=0)
        d = np.where(inside, 0.0, d)
    return d


def _regular_polygon_vertices(cx, cy, radius, sides, angle_rad):
    # Vértice 0 apuntando "hacia arriba" (-y en pantalla) antes de girar.
    return [
        (
            cx + radius * np.cos(angle_rad - np.pi / 2 + 2 * np.pi * k / sides),
            cy + radius * np.sin(angle_rad - np.pi / 2 + 2 * np.pi * k / sides),
        )
        for k in range(sides)
    ]


def _rectangle_vertices(cx, cy, width, height, angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    corners = [(-width / 2, -height / 2), (width / 2, -height / 2),
               (width / 2, height / 2), (-width / 2, height / 2)]
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in corners]


def _profile(distance: np.ndarray, thickness_px: float, feather_px: float) -> np.ndarray:
    """Convierte distancia al trazo en intensidad [0, 1] con borde suave."""
    half = thickness_px / 2.0
    feather = max(feather_px, 1e-9)
    return np.clip((half + feather - distance) / feather, 0.0, 1.0)


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------
def render_pattern(spec: PatternSpec, shape: Tuple[int, int], feather: float = 1.5) -> np.ndarray:
    """Mapa [0, 1] de una sola figura (forma ``shape = (alto, ancho)``)."""
    spec.validate()
    h, w = shape
    if h < 1 or w < 1:
        raise ValueError("La forma debe tener dimensiones positivas")
    scale = float(min(h, w))
    X, Y = _grid(shape)
    cx, cy = spec.cx * (w - 1), spec.cy * (h - 1)
    size = spec.size * scale
    thick = max(spec.thickness * scale, 1.0)
    ang = np.deg2rad(spec.angle)

    if spec.kind == "x":
        half = size / 2.0
        d = np.full(shape, np.inf)
        for base in (np.pi / 4, -np.pi / 4):
            a = ang + base
            p0 = (cx - half * np.cos(a), cy - half * np.sin(a))
            p1 = (cx + half * np.cos(a), cy + half * np.sin(a))
            d = np.minimum(d, _dist_to_segment(X, Y, p0, p1))
    elif spec.kind == "circle":
        radius = size / 2.0
        r = np.hypot(X - cx, Y - cy)
        d = np.maximum(r - radius, 0.0) if spec.filled else np.abs(r - radius)
    elif spec.kind == "line":
        d = np.full(shape, np.inf)
        n = int(spec.count)
        step = spec.spacing * scale
        nx, ny = -np.sin(ang), np.cos(ang)  # normal a la dirección de la línea
        for k in range(n):
            offset = (k - (n - 1) / 2.0) * step
            point = (cx + offset * nx, cy + offset * ny)
            if spec.infinite:
                dk = _dist_to_infinite_line(X, Y, point, ang)
            else:
                half = size / 2.0
                p0 = (point[0] - half * np.cos(ang), point[1] - half * np.sin(ang))
                p1 = (point[0] + half * np.cos(ang), point[1] + half * np.sin(ang))
                dk = _dist_to_segment(X, Y, p0, p1)
            d = np.minimum(d, dk)
    elif spec.kind == "triangle":
        verts = _regular_polygon_vertices(cx, cy, size / 2.0, 3, ang)
        d = _polygon_distance(X, Y, verts, spec.filled)
    elif spec.kind == "polygon":
        verts = _regular_polygon_vertices(cx, cy, size / 2.0, int(spec.sides), ang)
        d = _polygon_distance(X, Y, verts, spec.filled)
    else:  # rectangle
        verts = _rectangle_vertices(cx, cy, size, size * spec.aspect, ang)
        d = _polygon_distance(X, Y, verts, spec.filled)

    return spec.intensity * _profile(d, thick, feather)


def generate_pattern_map(specs: Iterable[PatternSpec], shape: Tuple[int, int], feather: float = 1.5) -> np.ndarray:
    """Mapa ``P(i, j)`` en [0, 1] resultante de superponer varias figuras (máximo).

    Sin figuras devuelve un mapa de ceros (ruido uniforme, caso base de la guía).
    """
    h, w = shape
    P = np.zeros((h, w), dtype=np.float64)
    for spec in specs:
        P = np.maximum(P, render_pattern(spec, shape, feather))
    return np.clip(P, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Presets usados en la demo y en los experimentos
# ---------------------------------------------------------------------------
def preset(name: str) -> List[PatternSpec]:
    """Conjuntos de figuras predefinidos (sirven de punto de partida en la UI)."""
    presets = {
        "ninguno": [],
        "X": [PatternSpec("x", 0.5, 0.5, size=1.5, thickness=0.07)],
        "circulos": [
            PatternSpec("circle", 0.5, 0.5, size=0.80, thickness=0.06),
            PatternSpec("circle", 0.5, 0.5, size=0.42, thickness=0.06),
        ],
        "lineas": [
            PatternSpec("line", 0.5, 0.5, thickness=0.04, angle=0, count=3, spacing=0.28),
            PatternSpec("line", 0.5, 0.5, thickness=0.04, angle=90, count=3, spacing=0.28),
            PatternSpec("line", 0.5, 0.5, thickness=0.04, angle=45, count=1),
        ],
        "figuras": [
            PatternSpec("triangle", 0.30, 0.50, size=0.55, thickness=0.05),
            PatternSpec("rectangle", 0.72, 0.38, size=0.40, thickness=0.05, aspect=0.7, angle=15),
            PatternSpec("polygon", 0.68, 0.76, size=0.32, thickness=0.05, sides=6),
        ],
    }
    if name not in presets:
        raise ValueError(f"Preset desconocido: {name!r}. Opciones: {tuple(presets)}")
    return presets[name]


PRESET_NAMES = ("ninguno", "X", "circulos", "lineas", "figuras")
