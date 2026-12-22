
from __future__ import annotations

import cv2
import numpy as np

from shapely.geometry import Polygon, MultiPolygon, GeometryCollection

MIN_REGION_AREA_MM2 = 0.10
MAX_REGIONS_PER_COLOR = 400

MIN_CONTOUR_POINTS = 3
CONTOUR_EPSILON = 0.35


def _contour_to_ring(
    contour,
    sx,
    sy,
    offset_x=0.0,
    offset_y=0.0
):
    approx = cv2.approxPolyDP(
        contour,
        CONTOUR_EPSILON,
        True
    )

    points = [
        (
            float(point[0][0]) * sx + offset_x,
            float(point[0][1]) * sy + offset_y
        )
        for point in approx
    ]

    if len(points) < MIN_CONTOUR_POINTS:
        return None

    return points


def _get_depth(index, hierarchy):
    depth = 0
    parent = hierarchy[index][3]

    while parent != -1:
        depth += 1
        parent = hierarchy[parent][3]

    return depth


def _repair_geometry(geometry):
    if geometry.is_empty:
        return None

    if not geometry.is_valid:
        geometry = geometry.buffer(0)

    if geometry.is_empty:
        return None

    return geometry


def _get_polygons(geometry):
    if geometry.geom_type == "Polygon":
        return [geometry]

    if geometry.geom_type in (
        "MultiPolygon",
        "GeometryCollection"
    ):
        result = []

        for item in geometry.geoms:
            result.extend(_get_polygons(item))

        return result

    return []


def _extract_polygons(
    mask,
    sx,
    sy,
    offset_x=0.0,
    offset_y=0.0
):
    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return []

    hierarchy = hierarchy[0]
    polygons = []

    for index, contour in enumerate(contours):

        depth = _get_depth(index, hierarchy)

        if depth % 2 != 0:
            continue

        outer = _contour_to_ring(
            contour,
            sx,
            sy,
            offset_x,
            offset_y
        )

        if outer is None:
            continue

        holes = []
        child = hierarchy[index][2]

        while child != -1:
            child_depth = _get_depth(
                child,
                hierarchy
            )

            if child_depth == depth + 1:
                hole = _contour_to_ring(
                    contours[child],
                    sx,
                    sy,
                    offset_x,
                    offset_y
                )

                if hole is not None:
                    holes.append(hole)

            child = hierarchy[child][0]

        try:
            polygon = Polygon(outer, holes)
            polygon = _repair_geometry(polygon)

            if polygon is None:
                continue

            for geometry in _get_polygons(polygon):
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
    """Extrai regiões coloridas e aplica centralização física."""

    labels = normalized["labels"]
    palette = normalized["palette_rgb"]

    if labels.ndim != 2:
        raise ValueError("Mapa de cores inválido.")

    h, w = labels.shape

    if h < 2 or w < 2:
        raise ValueError("Imagem muito pequena.")

    width_mm = float(normalized["width_mm"])
    height_mm = float(normalized["height_mm"])

    content_width = float(
        normalized.get("content_width_mm", width_mm)
    )

    content_height = float(
        normalized.get("content_height_mm", height_mm)
    )

    offset_x = float(normalized.get("offset_x_mm", 0.0))
    offset_y = float(normalized.get("offset_y_mm", 0.0))

    if (
        not np.isfinite(width_mm)
        or not np.isfinite(height_mm)
        or not np.isfinite(content_width)
        or not np.isfinite(content_height)
        or not np.isfinite(offset_x)
        or not np.isfinite(offset_y)
        or width_mm <= 0
        or height_mm <= 0
        or content_width <= 0
        or content_height <= 0
    ):
        raise ValueError("Dimensões inválidas.")

    sx = content_width / w
    sy = content_height / h

    foreground = normalized.get("foreground_mask")

    if foreground is None:
        foreground = np.ones(
            (h, w),
            dtype=np.uint8
        )

    if foreground.shape != labels.shape:
        raise ValueError(
            "Máscara de primeiro plano incompatível."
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

        polygons = _extract_polygons(
            mask,
            sx,
            sy,
            offset_x,
            offset_y
        )

        polygons.sort(
            key=lambda polygon: polygon.area,
            reverse=True
        )

        added = 0

        for polygon in polygons:

            regions.append({
                "geometry": polygon,
                "color": tuple(
                    int(value) for value in rgb
                ),
                "color_index": color_index
            })

            added += 1

            if added >= MAX_REGIONS_PER_COLOR:
                break

    if not regions:
        raise ValueError(
            "Nenhuma região válida foi encontrada."
        )

    return regions
