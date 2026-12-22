
from __future__ import annotations

import math
import os
import tempfile

import pyembroidery


UNITS_PER_MM = 10.0
MIN_PES_SIZE = 32


def _validate_color(color):
    if not isinstance(color, (tuple, list)) or len(color) != 3:
        raise ValueError("Cor inválida no plano de bordado.")

    values = []

    for channel in color:
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise ValueError("Os canais RGB devem ser números inteiros.")

        if not 0 <= channel <= 255:
            raise ValueError("Canal RGB fora do intervalo permitido.")

        values.append(channel)

    return tuple(values)


def _validate_point(point):
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise ValueError("Ponto de costura inválido.")

    x, y = point

    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Coordenada inválida.")

    return (
        int(round(x * UNITS_PER_MM)),
        int(round(y * UNITS_PER_MM)),
    )


def export_and_validate_pes(plan: dict) -> bytes:
    """Exporta o plano para PES e realiza validações após reabertura."""

    if not isinstance(plan, dict):
        raise ValueError("Plano de bordado inválido.")

    blocks = plan.get("color_blocks")

    if not isinstance(blocks, list) or not blocks:
        raise ValueError("O desenho não possui blocos de cores.")

    width = plan.get("width_mm")
    height = plan.get("height_mm")

    if (
        not isinstance(width, (int, float))
        or not isinstance(height, (int, float))
        or not math.isfinite(width)
        or not math.isfinite(height)
        or width <= 0
        or height <= 0
    ):
        raise ValueError("Dimensões do bordado inválidas.")

    pattern = pyembroidery.EmbPattern()

    for block in blocks:
        color = _validate_color(block.get("color"))
        color_hex = "#%02X%02X%02X" % color

        commands = block.get("commands")

        if not isinstance(commands, list) or not commands:
            raise ValueError("Bloco de cor sem comandos.")

        # Registra a cor e a respectiva troca de linha.
        pattern += color_hex

        for operation, point in commands:
            x, y = _validate_point(point)

            if operation == "STITCH":
                pattern.add_stitch_absolute(
                    pyembroidery.STITCH, x, y
                )

            elif operation == "JUMP":
                pattern.add_stitch_absolute(
                    pyembroidery.JUMP, x, y
                )

            else:
                raise ValueError(
                    f"Operação de bordado desconhecida: {operation}"
                )

    pattern.add_command(pyembroidery.END)

    path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".pes", delete=False
        ) as temp:
            path = temp.name

        pyembroidery.write_pes(pattern, path)

        with open(path, "rb") as handle:
            data = handle.read()

        if len(data) < MIN_PES_SIZE:
            raise ValueError("Arquivo PES muito pequeno.")

        if not data.startswith(b"#PES"):
            raise ValueError("Cabeçalho PES inválido.")

        reopened = pyembroidery.read_pes(path)

        if reopened is None or not reopened.stitches:
            raise ValueError("Não foi possível reabrir o bordado.")

        actual_stitches = 0
        actual_jumps = 0
        actual_colors = 0

        for stitch in reopened.stitches:
            command = stitch[2] & pyembroidery.COMMAND_MASK

            if command == pyembroidery.STITCH:
                actual_stitches += 1

            elif command == pyembroidery.JUMP:
                actual_jumps += 1

            elif command == pyembroidery.COLOR_CHANGE:
                actual_colors += 1

        if actual_stitches < 2:
            raise ValueError(
                "O arquivo não possui costuras suficientes."
            )

        if actual_colors + 1 > len(blocks):
            raise ValueError(
                "O arquivo possui mais trocas de cores que o esperado."
            )

        if len(reopened.threadlist) < 1:
            raise ValueError(
                "O arquivo não contém informações de linhas."
            )

        return data

    finally:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
