
from __future__ import annotations

import json
import logging
import os
import tempfile
from typing import Optional

import pyembroidery
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from pipeline.preprocess import preprocess_image
from pipeline.contours import extract_regions
from pipeline.stitches import build_stitch_plan
from pipeline.pes_exporter import export_and_validate_pes

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bordai")

app = FastAPI(
    title="BordAI API",
    description="Backend experimental de conversão de imagens em bordados PES.",
    version="0.2.0",
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/png", "image/jpeg"}
ALLOWED_STITCH_TYPES = {"STRAIGHT", "ZIGZAG", "FILL"}


@app.get("/")
def home():
    return {
        "app": "BordAI",
        "status": "online",
        "message": "Servidor funcionando!"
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
            status_code=400,
            detail="Envie uma imagem PNG ou JPEG."
        )

    if not (10 <= width_mm <= 400 and 10 <= height_mm <= 400):
        raise HTTPException(
            status_code=422,
            detail="Largura e altura devem ficar entre 10 e 400 mm."
        )

    if not (1 <= color_count <= 15):
        raise HTTPException(
            status_code=422,
            detail="color_count deve ficar entre 1 e 15."
        )

    if not (0.4 <= stitch_spacing_mm <= 5.0):
        raise HTTPException(
            status_code=422,
            detail="stitch_spacing_mm deve ficar entre 0,4 e 5,0 mm."
        )

    stitch_type = stitch_type.upper().strip()

    if stitch_type not in ALLOWED_STITCH_TYPES:
        raise HTTPException(
            status_code=422,
            detail="stitch_type deve ser STRAIGHT, ZIGZAG ou FILL."
        )

    raw = await image.read(MAX_UPLOAD_BYTES + 1)

    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Imagem maior que o limite de 10 MB."
        )

    if not raw:
        raise HTTPException(
            status_code=400,
            detail="Imagem vazia."
        )

    try:
        normalized = preprocess_image(
            raw, width_mm, height_mm, color_count
        )

        regions = extract_regions(normalized)

        if not regions:
            raise ValueError(
                "Não foram encontradas regiões bordáveis na imagem."
            )

        plan = build_stitch_plan(
            regions=regions,
            width_mm=normalized["width_mm"],
            height_mm=normalized["height_mm"],
            stitch_type=stitch_type,
            spacing_mm=stitch_spacing_mm,
        )

        if plan["stitch_count"] < 2:
            raise ValueError(
                "A imagem gerou poucos pontos para formar um bordado."
            )

        pes_bytes = export_and_validate_pes(plan)

    except Exception as exc:
        logger.exception("Falha na conversão")
        raise HTTPException(
            status_code=422,
            detail=f"Não foi possível converter a imagem: {str(exc)[:240]}"
        ) from exc

    safe_name = os.path.splitext(image.filename or "bordai")[0]
    safe_name = "".join(
        c for c in safe_name if c.isalnum() or c in "-_ "
    ).strip()[:40] or "bordai"

    filename = f"{safe_name}.pes"

    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "X-PES-Stitch-Count": str(plan["stitch_count"]),
        "X-PES-Color-Count": str(plan["color_count"]),
        "X-PES-Width-Mm": str(width_mm),
        "X-PES-Height-Mm": str(height_mm),
        "X-Backend-Engine": "bordai-opencv-shapely-pyembroidery-experimental",
    }

    return Response(
        content=pes_bytes,
        media_type="application/octet-stream",
        headers=headers,
    )
