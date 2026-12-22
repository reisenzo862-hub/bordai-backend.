
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon

MIN_REGION_AREA_MM2 = 0.15
MAX_REGIONS_PER_COLOR = 250

# Suavização experimental
BLUR_KERNEL = (3, 3)
BLUR_SIGMA = 0.7


def _contour_to_ring(contour, sx, sy, epsilon_px):
    approx = cv2.approxPolyDP(
        contour,
        epsilon_px,
        True
    )

    points = [
        (
            float(p[0][0]) * sx,
            float(p[0][1]) * sy
        )
        for p in approx
    ]

    return points if len(points) >= 3 else None


def _smooth_mask(mask):
    blurred = cv2.GaussianBlur(
        mask,
        BLUR_KERNEL,
        BLUR_SIGMA
    )

    _, smoothed = cv2.threshold(
        blurred,
        127,
        255,
        cv2.THRESH_BINARY
    )

    return smoothed


def _extract_polygons(mask, sx, sy, epsilon):
    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return []

    hierarchy = hierarchy[0]
    polygons = []

    for idx, contour in enumerate(contours):

        if hierarchy[idx][3] != -1:
            continue

        outer = _contour_to_ring(
            contour,
            sx,
            sy,
            epsilon
        )

        if not outer:
            continue

        holes = []
        child = hierarchy[idx][2]

        while child != -1:
            ring = _contour_to_ring(
                contours[child],
                sx,
                sy,
                epsilon
            )

            if ring:
                holes.append(ring)

            child = hierarchy[child][0]

        try:
            polygon = Polygon(outer, holes)

            if not polygon.is_valid:
                polygon = polygon.buffer(0)

            if polygon.is_empty:
                continue

            if polygon.geom_type == "Polygon":
                geometries = [polygon]
            elif polygon.geom_type == "MultiPolygon":
                geometries = list(polygon.geoms)
            else:
                continue

            for geometry in geometries:
                if (
                    geometry.is_valid
                    and not geometry.is_empty
                    and geometry.area >= MIN_REGION_AREA_MM2
                ):
                    polygons.append(geometry)

        except Exception:
            continue

    return polygons


def extract_regions(normalized: dict) -> list[dict]:
    """Extrai regiões coloridas com suavização leve."""

    labels = normalized["labels"]
    palette = normalized["palette_rgb"]

    h, w = labels.shape

    sx = normalized["width_mm"] / max(w, 1)
    sy = normalized["height_mm"] / max(h, 1)

    epsilon = max(
        0.25,
        min(w, h) * 0.0005
    )

    foreground = normalized.get("foreground_mask")

    if foreground is None:
        foreground = np.ones(
            (h, w),
            dtype=np.uint8
        )

    foreground = (
        foreground > 0
    ).astype(np.uint8) * 255

    regions = []

    for color_index, rgb in enumerate(palette):

        mask = (
            (labels == color_index).astype(np.uint8) * 255
        )

        mask = cv2.bitwise_and(
            mask,
            foreground
        )

        if not np.any(mask):
            continue

        # Suaviza discretamente os degraus dos pixels.
        mask = _smooth_mask(mask)

        polygons = _extract_polygons(
            mask,
            sx,
            sy,
            epsilon
        )

        added = 0

        for polygon in polygons:

            regions.append({
                "geometry": polygon,
                "color": tuple(int(v) for v in rgb),
                "color_index": color_index
            })

            added += 1

            if added >= MAX_REGIONS_PER_COLOR:
                break

    return regions
