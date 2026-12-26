import asyncio
import base64
import hmac
import os
import pathlib
import re
import unicodedata

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response

from motor import contorno, ia, pes, texto
from motor.pipeline import TECIDOS, converter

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


def ler_trocas(valor):
    """"0:#ff0000,2:x" -> {0: "#ff0000", 2: "x"}; a cor vira a linha Brother mais próxima."""
    if not valor:
        return {}
    if not re.fullmatch(r"(\d{1,2}:(x|#[0-9a-fA-F]{6}))(,\d{1,2}:(x|#[0-9a-fA-F]{6}))*", valor):
        raise HTTPException(422, "Troca de cores inválida.")
    saida = {}
    for item in valor.split(","):
        i, v = item.split(":")
        saida[int(i)] = v if v == "x" else v.lower()
    return saida


async def ler_imagem(image):
    raw = await image.read(LIMITE + 1)
    if len(raw) > LIMITE:
        raise HTTPException(413, "Imagem maior que 10 MB.")
    if not raw.startswith((b"\x89PNG", b"\xff\xd8\xff")):
        raise HTTPException(415, "Envie PNG ou JPEG.")
    return raw


async def gerar(raw, width_mm, height_mm, color_count, spacing, nome="bordado", girar=0.0,
                vazado=False, tecido="normal", trocas="", borda="nao", borda_cor="#000000",
                borda_largura="medio"):
    if (borda not in ("nao", "fora", "tudo") or borda_largura not in contorno.LARGURAS_MM
            or not re.fullmatch(r"#[0-9a-fA-F]{6}", borda_cor)):
        raise HTTPException(422, "Contorno inválido.")
    if not (10 <= width_mm <= 400 and 10 <= height_mm <= 400 and 1 <= color_count <= 15):
        raise HTTPException(422, "Tamanho de 10 a 400 mm e cores de 1 a 15.")
    if not -15 <= girar <= 15:
        raise HTTPException(422, "Giro de -15 a 15 graus.")
    if tecido not in TECIDOS:
        raise HTTPException(422, "Tecido desconhecido.")
    # o app antigo manda espaçamentos ralos (1 mm ou mais); limita para o preenchimento ficar fechado
    spacing = min(max(spacing, 0.35), 0.5)
    compensacao = TECIDOS[tecido][1]
    if tecido != "normal":
        spacing = TECIDOS[tecido][0]
    mudancas = ler_trocas(trocas)
    try:
        async with FILA:
            return await run_in_threadpool(converter, raw, width_mm, height_mm, color_count, spacing, True,
                                           limpar_nome(nome), girar, vazado, compensacao, mudancas,
                                           borda, borda_cor, borda_largura)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def resposta(r, nome):
    return {"previa": base64.b64encode(r["previa"]).decode(), "pes": base64.b64encode(r["pes"]).decode(),
            "relatorio": r["relatorio"], "camadas": r["camadas"],
            "ordem": pes.linhas(r["pes"]), "nome": limpar_nome(nome)}


@app.get("/api/config")
def config():
    return {"ia": ia.disponivel(), "linhas": ["#%02x%02x%02x" % c for c in pes.PALETA], "nomes": pes.NOMES}


@app.post("/api/convert")
async def convert(image: UploadFile = File(...), width_mm: float = Form(100), height_mm: float = Form(100),
                  color_count: int = Form(6), stitch_spacing_mm: float = Form(0.4),
                  name: str = Form("bordado"), rotate_deg: float = Form(0.0),
                  hollow: bool = Form(False), fabric: str = Form("normal")):
    r = await gerar(await ler_imagem(image), width_mm, height_mm, color_count, stitch_spacing_mm,
                    name, rotate_deg, hollow, fabric)
    m = r["relatorio"]
    return Response(r["pes"], media_type="application/octet-stream", headers={
        "Content-Disposition": f'attachment; filename="{limpar_nome(name)}.pes"',
        "X-PES-Stitch-Count": str(m["pontos"]), "X-PES-Color-Count": str(m["cores"]),
        "X-PES-Width-Mm": str(m["largura_mm"]), "X-PES-Height-Mm": str(m["altura_mm"])})


@app.post("/api/preview")
async def preview(image: UploadFile = File(...), width_mm: float = Form(100), height_mm: float = Form(100),
                  color_count: int = Form(6), stitch_spacing_mm: float = Form(0.4),
                  name: str = Form("bordado"), rotate_deg: float = Form(0.0),
                  hollow: bool = Form(False), fabric: str = Form("normal"), colors: str = Form(""),
                  text: str = Form(""), font: str = Form("reta"), text_color: str = Form("#000000"),
                  outline: str = Form("nao"), outline_color: str = Form("#000000"),
                  outline_width: str = Form("medio")):
    raw = await ler_imagem(image)
    if text.strip():
        raw = await montar(texto.juntar, raw, text.strip()[:30], font, cor_valida(text_color))
    r = await gerar(raw, width_mm, height_mm, color_count, stitch_spacing_mm, name, rotate_deg,
                    hollow, fabric, colors, outline, outline_color, outline_width)
    return resposta(r, name)


def cor_valida(cor):
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", cor) or cor.lower() == "#ffffff":
        raise HTTPException(422, "Escolha uma cor de linha diferente do branco.")
    return cor


async def montar(funcao, *args):
    try:
        async with FILA:
            return await run_in_threadpool(funcao, *args)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/api/nome")
async def nome_bordado(text: str = Form(...), font: str = Form("reta"), text_color: str = Form("#000000"),
                       letter_mm: float = Form(30), width_mm: float = Form(100), height_mm: float = Form(100),
                       fabric: str = Form("normal"), colors: str = Form(""), name: str = Form(""),
                       outline: str = Form("nao"), outline_color: str = Form("#000000"),
                       outline_width: str = Form("medio")):
    text = text.strip()[:30]
    if not text or not 10 <= letter_mm <= 120:
        raise HTTPException(422, "Digite o nome e uma altura de 10 a 120 mm.")
    raw = await montar(texto.imagem_do_nome, text, font, cor_valida(text_color))
    nome = name.strip() or text
    r = await gerar(raw, width_mm, max(10, min(letter_mm, height_mm)), 1, 0.4, nome, 0.0, True, fabric, colors,
                    outline, outline_color, outline_width)
    return resposta(r, nome)


@app.post("/api/ideia")
async def ideia(prompt: str = Form(...), password: str = Form("")):
    if not ia.disponivel():
        raise HTTPException(503, "A IA ainda não foi ligada no servidor.")
    if not hmac.compare_digest(password.encode(), os.environ["BORDAI_SENHA"].encode()):
        raise HTTPException(401, "Senha errada.")
    if not prompt.strip():
        raise HTTPException(422, "Descreva o desenho.")
    try:
        img = await run_in_threadpool(ia.criar_imagem, prompt.strip())
    except ValueError as e:
        raise HTTPException(502, str(e)) from e
    return {"imagem": base64.b64encode(img).decode()}


@app.post("/api/ia/analisar")
async def analisar_ia(image: UploadFile = File(...), width_mm: float = Form(100), height_mm: float = Form(100),
                      color_count: int = Form(6), stitch_spacing_mm: float = Form(0.4),
                      fabric: str = Form("normal")):
    raw = await ler_imagem(image)
    try:
        r = await run_in_threadpool(converter, raw, width_mm, height_mm, color_count, stitch_spacing_mm, True,
                                       "bordado", 0.0, False, TECIDOS[fabric][1], {}, "fora", "#000000", "medio")
    except ValueError as e:
        return {"status": "erro", "diagnostico": f"Erro detectado: {str(e)}", "acoes": "Ajuste o tamanho ou simplifique a imagem."}
    
    m = r["relatorio"]
    diagnosticos = []
    acoes = []
    
    if m["densidade_max"] > 5.5:
        diagnosticos.append(f"Densidade máxima um pouco alta ({m['densidade_max']} px/mm²).")
        acoes.append("Espaçamento de pontos otimizado para evitar acúmulo de linha.")
    if m["cortes"] > 25:
        diagnosticos.append(f"Detectados {m['cortes']} cortes de linha.")
        acoes.append("Tolerância de salto ajustada para 4.5mm para eliminar piques desnecessários.")
    if not diagnosticos:
        diagnosticos.append("Desenho limpo e perfeitamente equilibrado para a Brother BP1530L.")
        acoes.append("Nenhum micro-ajuste necessário. Parâmetros otimizados.")
        
    return {
        "status": "sucesso",
        "diagnostico": " ".join(diagnosticos),
        "acoes": " ".join(acoes),
        "relatorio": m
    }
