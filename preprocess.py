
from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_SIDE_PX = 800
BACKGROUND_THRESHOLD = 18


def _detect_background(lab, alpha_mask):
    h, w = lab.shape[:2]

    border = np.concatenate([
        lab[0, :, :],
        lab[-1, :, :],
        lab[:, 0, :],
        lab[:, -1, :]
    ])

    valid = alpha_mask > 0

    if not np.any(valid):
        return np.zeros((h, w), dtype=bool)

    border_color = np.median(border, axis=0)

    distance = np.linalg.norm(
        lab.astype(np.float32) -
        border_color.astype(np.float32),
        axis=2
    )

    candidate = (
        (distance <= BACKGROUND_THRESHOLD) &
        valid
    ).astype(np.uint8)

    count, components = cv2.connectedComponents(
        candidate,
        connectivity=8
    )

    background = np.zeros((h, w), dtype=bool)

    border_labels = set(
        np.unique(np.concatenate([
            components[0, :],
            components[-1, :],
            components[:, 0],
            components[:, -1]
        ]))
    )

    for label in border_labels:
        if label != 0:
            background |= components == label

    return background


def preprocess_image(
    raw: bytes,
    width_mm: float,
    height_mm: float,
    color_count: int
) -> dict:
    """Prepara a imagem, detecta fundos simples e quantiza em LAB."""

    if width_mm <= 0 or height_mm <= 0:
        raise ValueError("Dimensões inválidas.")

    if color_count < 1:
        raise ValueError("A quantidade de cores deve ser positiva.")

    try:
        image = Image.open(BytesIO(raw))
        image = ImageOps.exif_transpose(image)
        rgba = image.convert("RGBA")

        rgba.thumbnail(
            (MAX_SIDE_PX, MAX_SIDE_PX),
            Image.Resampling.LANCZOS
        )

        alpha = np.asarray(rgba.getchannel("A"))
        alpha_mask = (alpha > 10).astype(np.uint8)

        background = Image.new(
            "RGBA",
            rgba.size,
            (255, 255, 255, 255)
        )

        image = Image.alpha_composite(
            background,
            rgba
        ).convert("RGB")

    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "O arquivo não é uma imagem PNG/JPEG válida."
        ) from exc

    rgb = np.asarray(image, dtype=np.uint8)

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Imagem RGB inválida.")

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)

    background_mask = _detect_background(
        lab,
        alpha_mask
    )

    foreground_mask = (
        (alpha_mask > 0) &
        (~background_mask)
    ).astype(np.uint8)

    smooth = cv2.bilateralFilter(
        rgb,
        d=5,
        sigmaColor=35,
        sigmaSpace=35
    )

    lab_smooth = cv2.cvtColor(
        smooth,
        cv2.COLOR_RGB2LAB
    )

    pixels = lab_smooth.reshape(
        (-1, 3)
    ).astype(np.float32)

    k = min(
        int(color_count),
        len(pixels)
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS +
        cv2.TERM_CRITERIA_MAX_ITER,
        25,
        1.0
    )

    _compactness, labels, centers = cv2.kmeans(
        pixels,
        k,
        None,
        criteria,
        2,
        cv2.KMEANS_PP_CENTERS
    )

    labels = labels.reshape(rgb.shape[:2])

    centers = np.clip(
        centers,
        0,
        255
    ).astype(np.uint8)

    palette_rgb = cv2.cvtColor(
        centers.reshape((1, k, 3)),
        cv2.COLOR_LAB2RGB
    )[0]

    return {
        "labels": labels,
        "palette_rgb": palette_rgb,
        "foreground_mask": foreground_mask,
        "background_mask": background_mask,
        "pixel_width": int(rgb.shape[1]),
        "pixel_height": int(rgb.shape[0]),
        "width_mm": float(width_mm),
        "height_mm": float(height_mm),
    }

