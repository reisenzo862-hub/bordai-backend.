
from __future__ import annotations

import math
import os
import tempfile

import pyembroidery


UNITS_PER_MM = 10.0
MIN_PES_SIZE = 32
MAX_TOTAL_STITCHES = 90000
MAX_TOTAL_COMMANDS = 120000
COORDINATE_TOLERANCE_MM = 0.05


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


def _validate_point(point, width, height):
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise ValueError("Ponto de costura inválido.")

    try:
        x = float(point[0])
        y = float(point[1])
    except (TypeError, ValueError):
        raise ValueError("Coordenadas devem ser numéricas.")

    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Coordenada inválida.")

    tolerance = COORDINATE_TOLERANCE_MM

    if (
        x < -tolerance
        or y < -tolerance
        or x > width + tolerance
        or y > height + tolerance
    ):
        raise ValueError("Ponto fora dos limites do bordado.")

    # Corrige somente pequenas diferenças de arredondamento.
    x = min(max(x, 0.0), width)
    y = min(max(y, 0.0), height)

    return (
        int(round(x * UNITS_PER_MM)),
        int(round(y * UNITS_PER_MM)),
    )


def _validate_dimensions(plan):
    width = plan.get("width_mm")
    height = plan.get("height_mm")

    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, (int, float))
        or not isinstance(height, (int, float))
    ):
        raise ValueError("Dimensões do bordado inválidas.")

    width = float(width)
    height = float(height)

    if (
        not math.isfinite(width)
        or not math.isfinite(height)
        or width <= 0
        or height <= 0
        or width > 400
        or height > 400
    ):
        raise ValueError("Dimensões fora dos limites permitidos.")

    return width, height


def export_and_validate_pes(plan: dict) -> bytes:
    """Exporta o plano para PES e verifica o arquivo após reabertura."""

    if not isinstance(plan, dict):
        raise ValueError("Plano de bordado inválido.")

    blocks = plan.get("color_blocks")

    if not isinstance(blocks, list) or not blocks:
        raise ValueError("O desenho não possui blocos de cores.")

    if len(blocks) > 15:
        raise ValueError("Quantidade de cores acima do limite.")

    width, height = _validate_dimensions(plan)

    pattern = pyembroidery.EmbPattern()

    total_stitches = 0
    total_commands = 0

    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("Bloco de cor inválido.")

        color = _validate_color(block.get("color"))
        commands = block.get("commands")

        if not isinstance(commands, list) or not commands:
            raise ValueError("Bloco de cor sem comandos.")

        pattern += "#%02X%02X%02X" % color

        for item in commands:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("Comando de bordado inválido.")

            operation, point = item

            x, y = _validate_point(point, width, height)

            if operation == "STITCH":
                pattern.add_stitch_absolute(
                    pyembroidery.STITCH, x, y
                )
                total_stitches += 1

            elif operation == "JUMP":
                pattern.add_stitch_absolute(
                    pyembroidery.JUMP, x, y
                )

            else:
                raise ValueError(
                    f"Operação desconhecida: {operation}"
                )

            total_commands += 1

            if total_stitches > MAX_TOTAL_STITCHES:
                raise ValueError(
                    "O bordado ultrapassou o limite de costuras."
                )

            if total_commands > MAX_TOTAL_COMMANDS:
                raise ValueError(
                    "O bordado ultrapassou o limite de comandos."
                )

    if total_stitches < 2:
        raise ValueError("Costuras insuficientes para exportação.")

    pattern.add_command(pyembroidery.END)

    path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".pes",
            delete=False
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
        actual_commands = 0

        for stitch in reopened.stitches:
            if len(stitch) < 3:
                raise ValueError("Comando inválido no arquivo PES.")

            command = stitch[2] & pyembroidery.COMMAND_MASK

            if command == pyembroidery.STITCH:
                actual_stitches += 1
                actual_commands += 1

            elif command == pyembroidery.JUMP:
                actual_jumps += 1
                actual_commands += 1

        if actual_stitches < 2:
            raise ValueError(
                "O arquivo não possui costuras suficientes."
            )

        if actual_stitches > MAX_TOTAL_STITCHES:
            raise ValueError("Quantidade excessiva de costuras.")

        if actual_commands > MAX_TOTAL_COMMANDS:
            raise ValueError("Quantidade excessiva de comandos.")

        if not reopened.threadlist:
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
