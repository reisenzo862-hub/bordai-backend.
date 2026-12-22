from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon

MIN_REGION_AREA_MM2 = 0.8
MAX_REGIONS_PER_COLOR = 120


def _contour_to_ring(contour, sx: float, sy: float, epsilon_px: float):
    approx = cv2.approxPolyDP(contour, epsilon_px, True)
    points = [(float(p[0][0]) * sx, float(p[0][1]) * sy) for p in approx]
    return points if len(points) >= 3 else None


def extract_regions(normalized: dict) -> list[dict]:
    """Extrai polígonos por cor, preservando furos quando a hierarquia permite."""
    labels = normalized["labels"]
    h, w = labels.shape
    sx = normalized["width_mm"] / max(w, 1)
    sy = normalized["height_mm"] / max(h, 1)
    # Simplificação de contorno em pixels; mantém o desenho dentro da escala da foto.
    epsilon = max(0.8, min(w, h) * 0.002)
    regions: list[dict] = []

    for color_index, rgb in enumerate(normalized["palette_rgb"]):
        mask = (labels == color_index).astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        hierarchy = hierarchy[0]
        added = 0
        for idx, contour in enumerate(contours):
            if hierarchy[idx][3] != -1:
                continue  # furos são incorporados ao polígono externo
            outer = _contour_to_ring(contour, sx, sy, epsilon)
            if not outer:
                continue
            holes = []
            child = hierarchy[idx][2]
            while child != -1:
                ring = _contour_to_ring(contours[child], sx, sy, epsilon)
                if ring:
                    holes.append(ring)
                child = hierarchy[child][0]
            try:
                polygon = Polygon(outer, holes)
                if not polygon.is_valid:
                    polygon = polygon.buffer(0)
                if polygon.is_empty:
                    continue
                geoms = list(polygon.geoms) if polygon.geom_type == "MultiPolygon" else [polygon]
                for geom in geoms:
                    if geom.area < MIN_REGION_AREA_MM2:
                        continue
                    regions.append({"geometry": geom, "color": tuple(int(v) for v in rgb), "color_index": color_index})
                    added += 1
                    if added >= MAX_REGIONS_PER_COLOR:
                        break
            except Exception:
                continue
            if added >= MAX_REGIONS_PER_COLOR:
                break
    return regions
