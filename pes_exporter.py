from __future__ import annotations

import os
import tempfile

import pyembroidery


def export_and_validate_pes(plan: dict) -> bytes:
    """Exporta PES com pyembroidery e reabre o arquivo para uma validação básica."""
    pattern = pyembroidery.EmbPattern()
    for block_index, block in enumerate(plan["color_blocks"]):
        color = block["color"]
        color_hex = "#%02X%02X%02X" % color
        # A API pública do pyembroidery aceita uma cor como bloco de thread;
        # o operador += cria/seleciona a sequência de cor correspondente.
        pattern += color_hex
        for operation, point in block["commands"]:
            x = int(round(point[0] * 10.0))
            y = int(round(point[1] * 10.0))
            command = pyembroidery.JUMP if operation == "JUMP" else pyembroidery.STITCH
            pattern.add_stitch_absolute(command, x, y)
    pattern.add_command(pyembroidery.END)

    with tempfile.NamedTemporaryFile(suffix=".pes", delete=False) as temp:
        path = temp.name
    try:
        pyembroidery.write_pes(pattern, path)
        with open(path, "rb") as handle:
            data = handle.read()
        if len(data) < 32 or not data.startswith(b"#PES"):
            raise ValueError("O exportador não produziu um cabeçalho PES válido.")
        reopened = pyembroidery.read_pes(path)
        actual_stitches = sum(
            1 for stitch in reopened.stitches
            if (stitch[2] & pyembroidery.COMMAND_MASK) == pyembroidery.STITCH
        )
        if actual_stitches < 2:
            raise ValueError("O PES exportado não contém pontos de costura suficientes.")
        return data
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
