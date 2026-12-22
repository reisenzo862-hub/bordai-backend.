
from __future__ import annotations

import math
from shapely.geometry import LineString

MAX_STITCH_MM = 4.0
MAX_TOTAL_STITCHES = 90000

MIN_ROW_SPACING_MM = 0.4
DEFAULT_ROW_SPACING_MM = 0.4
DEFAULT_STITCH_SPACING_MM = 2.0


def _distance(a, b):
    return math.dist(a, b)


def _split_segment(a, b, max_len=MAX_STITCH_MM):
    length = _distance(a, b)

    if length <= 0:
        return []

    pieces = max(1, math.ceil(length / max_len))

    return [
        (
            a[0] + (b[0] - a[0]) * i / pieces,
            a[1] + (b[1] - a[1]) * i / pieces,
        )
        for i in range(1, pieces + 1)
    ]


def _ring_points(ring, spacing):
    coords = list(ring.coords)
    result = []

    for a, b in zip(coords, coords[1:]):
        length = _distance(a, b)

        if length <= 0:
            continue

        count = max(1, math.ceil(length / spacing))

        for i in range(1, count + 1):
            t = i / count

            result.append((
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
            ))

    return result


def _get_scanline_segments(poly, y):
    minx, _, maxx, _ = poly.bounds

    line = LineString([
        (minx - 0.01, y),
        (maxx + 0.01, y),
    ])

    clipped = poly.intersection(line)

    if clipped.is_empty:
        return []

    if clipped.geom_type == "LineString":
        segments = [clipped]

    elif clipped.geom_type in (
        "MultiLineString",
        "GeometryCollection",
    ):
        segments = [
            g for g in clipped.geoms
            if g.geom_type == "LineString" and g.length > 0
        ]

    else:
        segments = []

    return sorted(segments, key=lambda g: g.bounds[0])


def _scanline_points(poly, row_spacing, stitch_spacing):
    _, miny, _, maxy = poly.bounds

    y = miny + row_spacing / 2
    row = 0

    while y <= maxy:
        segments = _get_scanline_segments(poly, y)

        if row % 2:
            segments.reverse()

        for segment in segments:
            coords = list(segment.coords)

            if row % 2:
                coords.reverse()

            if len(coords) < 2:
                continue

            a = coords[0]
            b = coords[-1]

            length = _distance(a, b)
            count = max(1, math.ceil(length / stitch_spacing))

            points = []

            for i in range(count + 1):
                t = i / count

                points.append((
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                ))

            yield points

        row += 1
        y += row_spacing


def _add_stitch(commands, a, b):
    for point in _split_segment(a, b):
        commands.append(("STITCH", point))


def _add_fill(commands, poly, row_spacing, stitch_spacing):
    for points in _scanline_points(
        poly,
        row_spacing,
        stitch_spacing,
    ):
        if len(points) < 2:
            continue

        commands.append(("JUMP", points[0]))

        last = points[0]

        for point in points[1:]:
            _add_stitch(commands, last, point)
            last = point


def _add_outline(commands, poly, spacing):
    rings = [poly.exterior, *poly.interiors]

    for ring in rings:
        points = _ring_points(ring, spacing)

        if not points:
            continue

        commands.append(("JUMP", points[0]))

        last = points[0]

        for point in points[1:]:
            _add_stitch(commands, last, point)
            last = point


def build_stitch_plan(
    regions: list[dict],
    width_mm: float,
    height_mm: float,
    stitch_type: str,
    spacing_mm: float,
) -> dict:

    if (
        not math.isfinite(width_mm)
        or not math.isfinite(height_mm)
        or width_mm <= 0
        or height_mm <= 0
    ):
        raise ValueError("Dimensões inválidas.")

    if not math.isfinite(spacing_mm):
        raise ValueError("Espaçamento inválido.")

    if spacing_mm < MIN_ROW_SPACING_MM:
        raise ValueError(
            f"O espaçamento mínimo é {MIN_ROW_SPACING_MM} mm."
        )

    stitch_type = stitch_type.upper()

    if stitch_type not in ("FILL", "ZIGZAG", "STRAIGHT"):
        raise ValueError("Tipo de costura não suportado.")

    by_color = {}

    for region in regions:
        color = region["color"]
        geometry = region["geometry"]

        if geometry.is_empty:
            continue

        if geometry.geom_type == "Polygon":
            polygons = [geometry]

        elif geometry.geom_type == "MultiPolygon":
            polygons = list(geometry.geoms)

        else:
            continue

        by_color.setdefault(color, []).extend(
            polygon for polygon in polygons
            if polygon.area > 0
        )

    color_blocks = []
    total_stitches = 0
    total_commands = 0

    # Espaçamento entre linhas independente
    # do espaçamento dos pontos.
    row_spacing = max(
        MIN_ROW_SPACING_MM,
        min(spacing_mm, DEFAULT_ROW_SPACING_MM),
    )

    stitch_spacing = DEFAULT_STITCH_SPACING_MM

    for color, polygons in by_color.items():
        color_commands = []

        for poly in polygons:
            if not poly.is_valid:
                poly = poly.buffer(0)

            if poly.is_empty or poly.geom_type != "Polygon":
                continue

            previous_count = len(color_commands)

            if stitch_type == "STRAIGHT":
                _add_outline(
                    color_commands,
                    poly,
                    stitch_spacing,
                )
            else:
                _add_fill(
                    color_commands,
                    poly,
                    row_spacing,
                    stitch_spacing,
                )

            # Conta somente os comandos novos.
            new_commands = (
                len(color_commands) - previous_count
            )

            total_commands += new_commands

            if total_commands > MAX_TOTAL_STITCHES:
                raise ValueError(
                    "O desenho gerou comandos demais. "
                    "Simplifique o desenho."
                )

        if color_commands:
            stitch_count = sum(
                1 for op, _ in color_commands
                if op == "STITCH"
            )

            total_stitches += stitch_count

            color_blocks.append({
                "color": color,
                "commands": color_commands,
            })

    return {
        "color_blocks": color_blocks,
        "stitch_count": total_stitches,
        "color_count": len(color_blocks),
        "width_mm": width_mm,
        "height_mm": height_mm,
    }
