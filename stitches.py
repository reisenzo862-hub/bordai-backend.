from __future__ import annotations

import math
from shapely.geometry import LineString, Polygon

MAX_STITCH_MM = 4.0
MAX_TOTAL_STITCHES = 90000


def _split_segment(a, b, max_len: float):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    pieces = max(1, int(math.ceil(length / max_len)))
    return [(a[0] + dx * i / pieces, a[1] + dy * i / pieces) for i in range(1, pieces + 1)]


def _ring_points(ring, spacing: float):
    coords = list(ring.coords)
    result = []
    for a, b in zip(coords, coords[1:]):
        length = math.dist(a, b)
        count = max(1, int(math.ceil(length / spacing)))
        for i in range(1, count + 1):
            result.append((a[0] + (b[0] - a[0]) * i / count, a[1] + (b[1] - a[1]) * i / count))
    return result


def _scanline_points(poly: Polygon, row_spacing: float, stitch_spacing: float):
    minx, miny, maxx, maxy = poly.bounds
    y = miny + row_spacing / 2
    row = 0
    while y <= maxy:
        line = LineString([(minx - 0.1, y), (maxx + 0.1, y)])
        clipped = poly.intersection(line)
        segments = []
        if clipped.geom_type == "LineString":
            segments = [clipped]
        elif clipped.geom_type == "MultiLineString":
            segments = list(clipped.geoms)
        elif clipped.geom_type == "GeometryCollection":
            segments = [g for g in clipped.geoms if g.geom_type == "LineString"]
        segments.sort(key=lambda g: g.bounds[0])
        if row % 2:
            segments.reverse()
        for seg in segments:
            coords = list(seg.coords)
            if len(coords) < 2:
                continue
            if row % 2:
                coords.reverse()
            a, b = coords[0], coords[-1]
            length = math.dist(a, b)
            count = max(1, int(math.ceil(length / stitch_spacing)))
            for i in range(count + 1):
                t = i / count
                yield (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        row += 1
        y += row_spacing


def build_stitch_plan(regions: list[dict], width_mm: float, height_mm: float,
                      stitch_type: str, spacing_mm: float) -> dict:
    """Converte regiões vetoriais em coordenadas absolutas em décimos de milímetro."""
    by_color: dict[tuple[int, int, int], list[Polygon]] = {}
    for region in regions:
        by_color.setdefault(region["color"], []).append(region["geometry"])

    commands = []
    stitch_count = 0
    for color, polygons in by_color.items():
        color_commands = []
        for poly in polygons:
            if stitch_type == "STRAIGHT":
                rings = [poly.exterior, *poly.interiors]
                for ring in rings:
                    pts = _ring_points(ring, spacing_mm)
                    if pts:
                        color_commands.append(("JUMP", pts[0]))
                        last = pts[0]
                        for pt in pts[1:]:
                            for sub in _split_segment(last, pt, MAX_STITCH_MM):
                                color_commands.append(("STITCH", sub))
                            last = pt
            else:
                # ZIGZAG usa linhas de ida/volta; FILL usa linhas paralelas com menor passo.
                row_spacing = max(0.7, spacing_mm * (0.65 if stitch_type == "ZIGZAG" else 1.0))
                pts = list(_scanline_points(poly, row_spacing, spacing_mm))
                if pts:
                    color_commands.append(("JUMP", pts[0]))
                    last = pts[0]
                    for pt in pts[1:]:
                        for sub in _split_segment(last, pt, MAX_STITCH_MM):
                            color_commands.append(("STITCH", sub))
                        last = pt
            if len(commands) + len(color_commands) > MAX_TOTAL_STITCHES:
                raise ValueError("O desenho gerou pontos demais; reduza dimensões ou cores.")
        if color_commands:
            commands.append({"color": color, "commands": color_commands})
            stitch_count += sum(1 for op, _ in color_commands if op == "STITCH")

    if stitch_count > MAX_TOTAL_STITCHES:
        raise ValueError("Limite de pontos excedido.")
    return {
        "color_blocks": commands,
        "stitch_count": stitch_count,
        "color_count": len(commands),
        "width_mm": width_mm,
        "height_mm": height_mm,
    }
