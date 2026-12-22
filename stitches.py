
from __future__ import annotations

import math

from shapely import affinity
from shapely.geometry import LineString, Polygon, MultiPolygon
from shapely.ops import unary_union

MAX_STITCH_MM = 4.0
MAX_TOTAL_STITCHES = 90000
MAX_TOTAL_COMMANDS = 120000

MIN_ROW_SPACING_MM = 0.4
MAX_ROW_SPACING_MM = 5.0

DEFAULT_STITCH_SPACING_MM = 2.0
OUTLINE_SPACING_MM = 1.0

COORDINATE_TOLERANCE = 0.05


def _distance(a, b):
    return math.dist(a, b)


def _validate_point(point, width_mm, height_mm):
    x, y = float(point[0]), float(point[1])

    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Coordenada inválida.")

    if (
        x < -COORDINATE_TOLERANCE
        or y < -COORDINATE_TOLERANCE
        or x > width_mm + COORDINATE_TOLERANCE
        or y > height_mm + COORDINATE_TOLERANCE
    ):
        raise ValueError("Ponto fora da área do bordado.")

    return (
        min(max(x, 0.0), width_mm),
        min(max(y, 0.0), height_mm),
    )


def _split_segment(a, b):
    length = _distance(a, b)

    if length <= 0:
        return []

    pieces = max(1, math.ceil(length / MAX_STITCH_MM))

    return [
        (
            a[0] + (b[0] - a[0]) * i / pieces,
            a[1] + (b[1] - a[1]) * i / pieces,
        )
        for i in range(1, pieces + 1)
    ]


def _ring_points(ring, spacing):
    coords = list(ring.coords)

    if len(coords) < 4:
        return []

    result = [coords[0]]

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


def _add_stitch(commands, a, b):
    for point in _split_segment(a, b):
        commands.append(("STITCH", point))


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
            item for item in clipped.geoms
            if item.geom_type == "LineString"
            and item.length > 0
        ]

    else:
        segments = []

    return sorted(
        segments,
        key=lambda item: item.bounds[0],
    )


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

            a, b = coords[0], coords[-1]
            length = _distance(a, b)

            if length <= 0:
                continue

            count = max(
                1,
                math.ceil(length / stitch_spacing),
            )

            points = [
                (
                    a[0] + (b[0] - a[0]) * i / count,
                    a[1] + (b[1] - a[1]) * i / count,
                )
                for i in range(count + 1)
            ]

            yield points

        row += 1
        y += row_spacing


def _add_fill(commands, poly, row_spacing, stitch_spacing):
    # Calcula a orientação principal da região.
    rectangle = poly.minimum_rotated_rectangle
    coords = list(rectangle.exterior.coords)

    edges = []

    for a, b in zip(coords, coords[1:]):
        length = _distance(a, b)

        if length > 0:
            edges.append((length, a, b))

    if not edges:
        return

    _, a, b = max(edges, key=lambda edge: edge[0])

    angle = math.degrees(
        math.atan2(b[1] - a[1], b[0] - a[0])
    )

    center = poly.centroid

    # Rotaciona a região para preencher conforme sua orientação.
    rotated = affinity.rotate(
        poly,
        -angle,
        origin=(center.x, center.y),
    )

    for points in _scanline_points(
        rotated,
        row_spacing,
        stitch_spacing,
    ):
        if len(points) < 2:
            continue

        original_points = [
            affinity.rotate(
                # Ponto representado por uma geometria mínima.
                LineString([point, point]),
                angle,
                origin=(center.x, center.y),
            ).coords[0]
            for point in points
        ]

        commands.append(("JUMP", original_points[0]))

        last = original_points[0]

        for point in original_points[1:]:
            _add_stitch(commands, last, point)
            last = point


def _add_outline(commands, poly, spacing):
    for ring in [poly.exterior, *poly.interiors]:
        points = _ring_points(ring, spacing)

        if len(points) < 2:
            continue

        commands.append(("JUMP", points[0]))

        last = points[0]

        for point in points[1:]:
            _add_stitch(commands, last, point)
            last = point


def _validate_polygon(poly, width_mm, height_mm):
    if poly.is_empty:
        return []

    if not poly.is_valid:
        poly = poly.buffer(0)

    if poly.is_empty:
        return []

    if poly.geom_type == "Polygon":
        polygons = [poly]

    elif poly.geom_type == "MultiPolygon":
        polygons = list(poly.geoms)

    else:
        return []

    result = []

    for polygon in polygons:
        if polygon.area <= 0:
            continue

        minx, miny, maxx, maxy = polygon.bounds

        if (
            minx < -COORDINATE_TOLERANCE
            or miny < -COORDINATE_TOLERANCE
            or maxx > width_mm + COORDINATE_TOLERANCE
            or maxy > height_mm + COORDINATE_TOLERANCE
        ):
            raise ValueError("Região fora da área configurada.")

        result.append(polygon)

    return result


def build_stitch_plan(
    regions: list[dict],
    width_mm: float,
    height_mm: float,
    stitch_type: str,
    spacing_mm: float,
) -> dict:

    width_mm = float(width_mm)
    height_mm = float(height_mm)
    spacing_mm = float(spacing_mm)

    if (
        not math.isfinite(width_mm)
        or not math.isfinite(height_mm)
        or width_mm <= 0
        or height_mm <= 0
    ):
        raise ValueError("Dimensões inválidas.")

    if not math.isfinite(spacing_mm):
        raise ValueError("Espaçamento inválido.")

    if not MIN_ROW_SPACING_MM <= spacing_mm <= MAX_ROW_SPACING_MM:
        raise ValueError("Espaçamento deve ficar entre 0,4 e 5,0 mm.")

    stitch_type = stitch_type.upper().strip()

    if stitch_type not in ("FILL", "STRAIGHT"):
        raise ValueError("Use FILL ou STRAIGHT.")

    if not regions:
        raise ValueError("Nenhuma região foi fornecida.")

    by_color = {}

    for region in regions:
        color = tuple(region["color"])

        if len(color) != 3:
            raise ValueError("Cor inválida.")

        polygons = _validate_polygon(
            region["geometry"],
            width_mm,
            height_mm,
        )

        if polygons:
            by_color.setdefault(color, []).extend(polygons)

    color_blocks = []
    total_stitches = 0
    total_commands = 0

    for color, polygons in by_color.items():
        commands = []

        for polygon in polygons:
            if stitch_type == "STRAIGHT":
                _add_outline(
                    commands,
                    polygon,
                    OUTLINE_SPACING_MM,
                )
            else:
                _add_fill(
                    commands,
                    polygon,
                    spacing_mm,
                    DEFAULT_STITCH_SPACING_MM,
                )

            if len(commands) > MAX_TOTAL_COMMANDS:
                raise ValueError("Limite de comandos ultrapassado.")

        validated_commands = []

        for operation, point in commands:
            point = _validate_point(
                point,
                width_mm,
                height_mm,
            )

            validated_commands.append((operation, point))

        stitch_count = sum(
            operation == "STITCH"
            for operation, _ in validated_commands
        )

        total_stitches += stitch_count
        total_commands += len(validated_commands)

        if total_stitches > MAX_TOTAL_STITCHES:
            raise ValueError("Limite de costuras ultrapassado.")

        if total_commands > MAX_TOTAL_COMMANDS:
            raise ValueError("Limite de comandos ultrapassado.")

        if validated_commands:
            color_blocks.append({
                "color": color,
                "commands": validated_commands,
            })

    if not color_blocks:
        raise ValueError("Nenhum ponto de bordado foi gerado.")

    return {
        "color_blocks": color_blocks,
        "stitch_count": total_stitches,
        "color_count": len(color_blocks),
        "width_mm": width_mm,
        "height_mm": height_mm,
    }
