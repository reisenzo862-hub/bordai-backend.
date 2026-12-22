from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_SIDE_PX = 800


def preprocess_image(raw: bytes, width_mm: float, height_mm: float, color_count: int) -> dict:
    """Decodifica, corrige orientação, ajusta escala e quantiza em LAB."""
    try:
        image = Image.open(BytesIO(raw))
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            image = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            image = image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("O arquivo não é uma imagem PNG/JPEG válida.") from exc

    image.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX), Image.Resampling.LANCZOS)
    rgb = np.asarray(image, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Não foi possível converter a imagem para RGB.")

    # Suavização moderada para reduzir ruído sem apagar totalmente as bordas.
    smooth = cv2.bilateralFilter(rgb, d=5, sigmaColor=35, sigmaSpace=35)
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB)
    pixels = lab.reshape((-1, 3)).astype(np.float32)
    k = max(1, min(int(color_count), len(pixels)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _compactness, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.reshape(rgb.shape[:2])
    centers = np.clip(centers, 0, 255).astype(np.uint8)
    palette_rgb = cv2.cvtColor(centers.reshape((1, k, 3)), cv2.COLOR_LAB2RGB)[0]

    return {
        "labels": labels,
        "palette_rgb": palette_rgb,
        "pixel_width": int(rgb.shape[1]),
        "pixel_height": int(rgb.shape[0]),
        "width_mm": float(width_mm),
        "height_mm": float(height_mm),
    }
