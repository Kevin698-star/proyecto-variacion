"""Carga y validación de fotografías.

* Formatos admitidos: PNG y JPG/JPEG.
* RGB se procesa como 3 matrices; escala de grises ("L") como **una** matriz 2D
  (tal como describe la guía); RGBA se compone sobre fondo blanco; paletas y
  CMYK se convierten a RGB.
* La imagen original se conserva como ``uint8`` y nunca se modifica.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = ("PNG", "JPEG")
MIN_SIDE = 3
RECOMMENDED_MIN = 200
RECOMMENDED_MAX = 600
HARD_MAX_SIDE = 4000


@dataclass
class LoadedImage:
    array: np.ndarray              # uint8, (H, W) o (H, W, 3)
    mode: str                      # "RGB" o "L"
    format: str
    warnings: List[str] = field(default_factory=list)

    @property
    def shape(self):
        return self.array.shape

    @property
    def height(self) -> int:
        return self.array.shape[0]

    @property
    def width(self) -> int:
        return self.array.shape[1]


def load_image(source: Union[str, Path, bytes, io.IOBase]) -> LoadedImage:
    """Carga una imagen desde ruta, bytes o archivo; valida formato y tamaño."""
    try:
        if isinstance(source, (bytes, bytearray)):
            source = io.BytesIO(source)
        elif hasattr(source, "read") and not isinstance(source, (str, Path)):
            data = source.read()
            source = io.BytesIO(data)
        img = Image.open(source)
        fmt = (img.format or "").upper()
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"No se pudo leer la imagen: {exc}") from exc

    if fmt not in ALLOWED_FORMATS:
        raise ValueError(f"Formato no admitido ({fmt or 'desconocido'}). Use PNG o JPG.")

    img = ImageOps.exif_transpose(img)
    warnings: List[str] = []
    w, h = img.size
    if min(w, h) < MIN_SIDE:
        raise ValueError(f"La imagen es demasiado pequeña ({w}x{h}); mínimo {MIN_SIDE}x{MIN_SIDE}.")
    if max(w, h) > HARD_MAX_SIDE:
        raise ValueError(f"La imagen es demasiado grande ({w}x{h}); máximo {HARD_MAX_SIDE} px por lado.")
    if min(w, h) < RECOMMENDED_MIN or max(w, h) > RECOMMENDED_MAX:
        msg = (f"Tamaño {w}x{h}: se recomienda entre {RECOMMENDED_MIN}x{RECOMMENDED_MIN} y "
               f"{RECOMMENDED_MAX}x{RECOMMENDED_MAX} píxeles.")
        if max(w, h) > RECOMMENDED_MAX:
            msg += " Con bucles en Python el procesamiento puede ser lento."
        warnings.append(msg)

    if img.mode in ("L", "LA", "1", "I;16", "I"):
        if img.mode in ("LA",):
            bg = Image.new("L", img.size, 255)
            bg.paste(img.getchannel("L"), mask=img.getchannel("A"))
            img = bg
        else:
            if img.mode in ("I;16", "I"):
                arr16 = np.asarray(img, dtype=np.float64)
                top = max(arr16.max(), 1.0)
                img = Image.fromarray(np.clip(arr16 / top * 255.0, 0, 255).astype(np.uint8), "L")
                warnings.append("Imagen de 16 bits reescalada a 8 bits.")
            img = img.convert("L")
        mode = "L"
    else:
        if img.mode in ("RGBA", "PA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            img = bg
            warnings.append("Transparencia compuesta sobre fondo blanco.")
        else:
            img = img.convert("RGB")
        mode = "RGB"

    arr = np.array(img, dtype=np.uint8)  # copia independiente del archivo
    return LoadedImage(array=arr, mode=mode, format=fmt, warnings=warnings)


def save_image(array: np.ndarray, path: Union[str, Path]) -> None:
    """Guarda una imagen uint8 (H,W) o (H,W,3) como PNG/JPG según la extensión."""
    arr = np.asarray(array)
    if arr.dtype != np.uint8:
        raise ValueError("Se esperaba una imagen uint8")
    Image.fromarray(arr).save(path)


def to_png_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()
