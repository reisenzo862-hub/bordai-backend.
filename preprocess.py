
from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_SIDE_PX = 1000
BACKGROUND_THRESHOLD = 18
MIN_FOREGROUND_PIXELS = 10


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

    border_color = np.median(
        border.astype(np.float32),
        axis=0
    )

    distance = np.linalg.norm(
        lab.astype(np.float32) - border_color,
        axis=2
    )

    candidate = (
        (distance <= BACKGROUND_THRESHOLD) &
        valid
    ).astype(np.uint8)

    _, components = cv2.connectedComponents(
        candidate,
        connectivity=8
    )

    border_labels = np.unique(np.concatenate([
        components[0, :],
        components[-1, :],
        components[:, 0],
        components[:, -1]
    ]))

    background = np.zeros(
        (h, w),
        dtype=bool
    )

    for label in border_labels:
        if label != 0:
            background |= components == label

    return background


def _smooth_image(rgb):
    return cv2.bilateralFilter(
        rgb,
        d=5,
        sigmaColor=30,
        sigmaSpace=30
    )


def _quantize_foreground(lab, foreground_mask, color_count):
    height, width = lab.shape[:2]

    labels = np.full(
        (height, width),
        -1,
        dtype=np.int32
    )

    foreground_pixels = lab[
        foreground_mask > 0
    ].astype(np.float32)

    if len(foreground_pixels) < MIN_FOREGROUND_PIXELS:
        raise ValueError(
            "A imagem não possui área suficiente para bordar."
        )

    k = min(
        int(color_count),
        len(foreground_pixels)
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS +
        cv2.TERM_CRITERIA_MAX_ITER,
        40,
        0.5
    )

    _compactness, pixel_labels, centers = cv2.kmeans(
        foreground_pixels,
        k,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS
    )

    labels[foreground_mask > 0] = (
        pixel_labels.flatten()
    )

    centers = np.clip(
        centers,
        0,
        255
    ).astype(np.uint8)

    palette_rgb = cv2.cvtColor(
        centers.reshape((1, k, 3)),
        cv2.COLOR_LAB2RGB
    )[0]

    return labels, palette_rgb



def preprocess_image(
    raw: bytes,
    width_mm: float,
    height_mm: float,
    color_count: int
) -> dict:
    """Prepara a imagem preservando sua proporção original."""

    if not raw:
        raise ValueError("Imagem vazia.")

    if not np.isfinite(width_mm) or not np.isfinite(height_mm):
        raise ValueError("Dimensões inválidas.")

    if width_mm <= 0 or height_mm <= 0:
        raise ValueError("Dimensões inválidas.")

    if (
        isinstance(color_count, bool)
        or not isinstance(color_count, int)
        or not 1 <= color_count <= 15
    ):
        raise ValueError("Quantidade de cores inválida.")

    try:
        with Image.open(BytesIO(raw)) as source:
            image = ImageOps.exif_transpose(source)
            rgba = image.convert("RGBA")

            rgba.thumbnail(
                (MAX_SIDE_PX, MAX_SIDE_PX),
                Image.Resampling.LANCZOS
            )

            alpha = np.asarray(
                rgba.getchannel("A"),
                dtype=np.uint8
            )

            alpha_mask = (
                alpha > 10
            ).astype(np.uint8)

            white_background = Image.new(
                "RGBA",
                rgba.size,
                (255, 255, 255, 255)
            )

            rgb_image = Image.alpha_composite(
                white_background,
                rgba
            ).convert("RGB")

    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "Arquivo PNG ou JPEG inválido."
        ) from exc

    rgb = np.asarray(rgb_image, dtype=np.uint8)

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Imagem RGB inválida.")

    if not np.any(alpha_mask):
        raise ValueError("A imagem está totalmente transparente.")

    # Calcula o tamanho físico sem deformar a imagem.
    pixel_height, pixel_width = rgb.shape[:2]

    scale = min(
        width_mm / pixel_width,
        height_mm / pixel_height
    )

    actual_width = pixel_width * scale
    actual_height = pixel_height * scale

    # Mantém o desenho centralizado na área selecionada.
    offset_x_mm = (width_mm - actual_width) / 2
    offset_y_mm = (height_mm - actual_height) / 2

    lab = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2LAB
    )

    background_mask = _detect_background(
        lab,
        alpha_mask
    )

    foreground_mask = (
        (alpha_mask > 0) &
        (~background_mask)
    ).astype(np.uint8)

    if np.count_nonzero(foreground_mask) < MIN_FOREGROUND_PIXELS:
        raise ValueError(
            "Não foi possível identificar o desenho principal."
        )

    smooth = _smooth_image(rgb)

    lab_smooth = cv2.cvtColor(
        smooth,
        cv2.COLOR_RGB2LAB
    )

    labels, palette_rgb = _quantize_foreground(
        lab_smooth,
        foreground_mask,
        color_count
    )

    return {
        "labels": labels,
        "palette_rgb": palette_rgb,
        "foreground_mask": foreground_mask,
        "background_mask": background_mask,
        "pixel_width": int(pixel_width),
        "pixel_height": int(pixel_height),
        "width_mm": float(actual_width),
        "height_mm": float(actual_height),
        "offset_x_mm": float(offset_x_mm),
        "offset_y_mm": float(offset_y_mm),
    }
