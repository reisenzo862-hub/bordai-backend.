import asyncio
import base64
import pathlib
import re
import unicodedata

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response

from motor.pipeline import converter

app = FastAPI(title="BordAI API", version="2.0.0")
LIMITE = 10 * 1024 * 1024
FILA = asyncio.Semaphore(1)   # uma conversão por vez: o plano grátis tem só 512 MB


@app.get("/", response_class=HTMLResponse)
def pagina():
    return (pathlib.Path(__file__).parent / "pagina.html").read_text(encoding="utf-8")


@app.get("/manifest.json")
def manifest():
    return FileResponse(pathlib.Path(__file__).parent / "manifest.json")


@app.get("/icone-{tamanho}.png")
def icone(tamanho: int):
    if tamanho not in (192, 512):
        raise HTTPException(404)
    return FileResponse(pathlib.Path(__file__).parent / f"icone-{tamanho}.png")


@app.get("/health")
def health():
    return {"status": "ok"}


def limpar_nome(nome):
    """Nome seguro para arquivo e máquina: sem acento nem símbolo."""
    s = unicodedata.normalize("NFKD", nome).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9 _-]+", "", s).strip()
    return s[:40] or "bordado"


async def _converter(image, width_mm, height_mm, color_count, spacing, nome="bordado", girar=0.0, vazado=False):
    if not (10 <= width_mm <= 400 and 10 <= height_mm <= 400 and 1 <= color_count <= 15):
        raise HTTPException(422, "Tamanho de 10 a 400 mm e cores de 1 a 15.")
    if not -15 <= girar <= 15:
        raise HTTPException(422, "Giro de -15 a 15 graus.")
    # o app antigo manda espaçamentos ralos (1 mm ou mais); limita para o preenchimento ficar fechado
    spacing = min(max(spacing, 0.35), 0.5)
    raw = await image.read(LIMITE + 1)
    if len(raw) > LIMITE:
        raise HTTPException(413, "Imagem maior que 10 MB.")
    if not raw.startswith((b"\x89PNG", b"\xff\xd8\xff")):
        raise HTTPException(415, "Envie PNG ou JPEG.")
    try:
        async with FILA:
            return await run_in_threadpool(converter, raw, width_mm, height_mm, color_count, spacing, True,
                                           limpar_nome(nome), girar, vazado)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/api/convert")
async def convert(image: UploadFile = File(...), width_mm: float = Form(100), height_mm: float = Form(100),
                  color_count: int = Form(6), stitch_spacing_mm: float = Form(0.4),
                  name: str = Form("bordado"), rotate_deg: float = Form(0.0),
                  hollow: bool = Form(False)):
    r = await _converter(image, width_mm, height_mm, color_count, stitch_spacing_mm, name, rotate_deg, hollow)
    m = r["relatorio"]
    return Response(r["pes"], media_type="application/octet-stream", headers={
        "Content-Disposition": f'attachment; filename="{limpar_nome(name)}.pes"',
        "X-PES-Stitch-Count": str(m["pontos"]), "X-PES-Color-Count": str(m["cores"]),
        "X-PES-Width-Mm": str(m["largura_mm"]), "X-PES-Height-Mm": str(m["altura_mm"])})


@app.post("/api/preview")
async def preview(image: UploadFile = File(...), width_mm: float = Form(100), height_mm: float = Form(100),
                  color_count: int = Form(6), stitch_spacing_mm: float = Form(0.4),
                  name: str = Form("bordado"), rotate_deg: float = Form(0.0),
                  hollow: bool = Form(False)):
    r = await _converter(image, width_mm, height_mm, color_count, stitch_spacing_mm, name, rotate_deg, hollow)
    return {"previa": base64.b64encode(r["previa"]).decode(),
            "pes": base64.b64encode(r["pes"]).decode(), "relatorio": r["relatorio"],
            "nome": limpar_nome(name)}
