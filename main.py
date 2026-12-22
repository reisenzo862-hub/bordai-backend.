
from __future__ import annotations

import logging
import math
import os
import re
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from preprocess import preprocess_image
from contours import extract_regions
from stitches import build_stitch_plan
from pes_exporter import export_and_validate_pes


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bordai")

app = FastAPI(
    title="BordAI API",
    description="Backend experimental de conversão de imagens em bordados PES.",
    version="1.1.0",
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

ALLOWED_TYPES = {
    "image/png",
    "image/jpeg",
}

ALLOWED_STITCH_TYPES = {
    "STRAIGHT",
    "FILL",
}


def validate_number(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise HTTPException(
            status_code=422,
            detail=f"{name} precisa ser um número válido."
        )


def safe_filename(filename: Optional[str]) -> str:
    name = os.path.splitext(filename or "bordai")[0]
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
    return name[:40] or "bordai"


def validate_image_signature(raw: bytes, content_type: str) -> None:
    if content_type == "image/png":
        valid = raw.startswith(b"\x89PNG\r\n\x1a\n")
    elif content_type == "image/jpeg":
        valid = raw.startswith(b"\xff\xd8\xff")
    else:
        valid = False

    if not valid:
        raise HTTPException(
            status_code=415,
            detail="O conteúdo do arquivo não corresponde ao formato informado."
        )


@app.get("/")
def home():
    return {
        "app": "BordAI",
        "status": "online",
        "version": app.version,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/convert")
async def convert_image(
    image: UploadFile = File(...),
    svg: Optional[str] = Form(default=None),
    width_mm: float = Form(default=100.0),
    height_mm: float = Form(default=100.0),
    color_count: int = Form(default=6),
    stitch_type: str = Form(default="FILL"),
    stitch_spacing_mm: float = Form(default=1.0),
    metadata: Optional[str] = Form(default=None),
):
    if image.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Envie uma imagem PNG ou JPEG."
        )

    validate_number(width_mm, "Largura")
    validate_number(height_mm, "Altura")
    validate_number(stitch_spacing_mm, "Espaçamento")

    if not (10 <= width_mm <= 400):
        raise HTTPException(
            status_code=422,
            detail="A largura deve ficar entre 10 e 400 mm."
        )

    if not (10 <= height_mm <= 400):
        raise HTTPException(
            status_code=422,
            detail="A altura deve ficar entre 10 e 400 mm."
        )

    if not (1 <= color_count <= 15):
        raise HTTPException(
            status_code=422,
            detail="A quantidade de cores deve ficar entre 1 e 15."
        )

    if not (0.4 <= stitch_spacing_mm <= 5.0):
        raise HTTPException(
            status_code=422,
            detail="O espaçamento deve ficar entre 0,4 e 5,0 mm."
        )

    stitch_type = stitch_type.upper().strip()

    if stitch_type not in ALLOWED_STITCH_TYPES:
        raise HTTPException(
            status_code=422,
            detail="Tipo de costura inválido. Use FILL ou STRAIGHT."
        )

    try:
        raw = await image.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await image.close()

    if not raw:
        raise HTTPException(
            status_code=400,
            detail="Imagem vazia."
        )

    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Imagem maior que o limite de 10 MB."
        )

    validate_image_signature(raw, image.content_type)

    try:
        normalized = preprocess_image(
            raw,
            width_mm,
            height_mm,
            color_count,
        )

        actual_width = normalized["width_mm"]
        actual_height = normalized["height_mm"]

        regions = extract_regions(normalized)

        if not regions:
            raise ValueError(
                "Não foram encontradas regiões bordáveis."
            )

        plan = build_stitch_plan(
            regions=regions,
            width_mm=actual_width,
            height_mm=actual_height,
            stitch_type=stitch_type,
            spacing_mm=stitch_spacing_mm,
        )

        if plan["stitch_count"] < 2:
            raise ValueError(
                "A imagem gerou poucos pontos de costura."
            )

        pes_bytes = export_and_validate_pes(plan)

        if not pes_bytes.startswith(b"#PES"):
            raise ValueError("Arquivo PES inválido.")

    except HTTPException:
        raise

    except ValueError as exc:
        logger.warning("Conversão não concluída: %s", exc)
        raise HTTPException(
            status_code=422,
            detail=f"Não foi possível converter a imagem: {str(exc)[:240]}"
        ) from exc

    except Exception as exc:
        logger.exception("Falha inesperada na conversão")
        raise HTTPException(
            status_code=500,
            detail="Erro interno durante a conversão da imagem."
        ) from exc

    filename = f"{safe_filename(image.filename)}.pes"

    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "X-PES-Stitch-Count": str(plan["stitch_count"]),
        "X-PES-Color-Count": str(plan["color_count"]),
        "X-PES-Width-Mm": str(actual_width),
        "X-PES-Height-Mm": str(actual_height),
        "X-Backend-Engine": "bordai-1.1-experimental",
    }

    return Response(
        content=pes_bytes,
        media_type="application/octet-stream",
        headers=headers,
    )
