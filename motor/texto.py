"""Escreve nomes e junta nome com desenho, gerando um PNG para o conversor."""
import pathlib
from io import BytesIO

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

FONTES = ("reta", "elegante", "infantil", "forte", "pacifico", "danca", "vibes", "allura", "sacramento")
# engrossa (px na fonte 260) as cursivas fininhas: traço fino demais embola a linha
REFORCO = {"danca": 3, "vibes": 5, "allura": 5, "sacramento": 5}
PASTA = pathlib.Path(__file__).resolve().parents[1] / "fontes"


def _escrever(texto, fonte, cor):
    fonte = fonte if fonte in FONTES else "reta"
    f = ImageFont.truetype(str(PASTA / f"{fonte}.ttf"), 260)
    if fonte == "danca":
        f.set_variation_by_name("Bold")
    traco = REFORCO.get(fonte, 0)
    x0, y0, x1, y1 = f.getbbox(texto, stroke_width=traco)
    if x1 <= x0:
        raise ValueError("Digite um nome com letras.")
    im = Image.new("RGB", (x1 - x0 + 80, y1 - y0 + 80), "white")
    ImageDraw.Draw(im).text((40 - x0, 40 - y0), texto, font=f, fill=cor, stroke_width=traco, stroke_fill=cor)
    return im


def _png(im):
    b = BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def imagem_do_nome(texto, fonte="reta", cor="#000000"):
    return _png(_escrever(texto, fonte, cor))


def juntar(raw, texto, fonte="reta", cor="#000000"):
    """Coloca o nome embaixo do desenho (fundo claro)."""
    try:
        im = Image.open(BytesIO(raw))
        if im.width * im.height > 30_000_000:
            raise ValueError("Imagem grande demais.")
        im = ImageOps.exif_transpose(im).convert("RGBA")
    except OSError as e:
        raise ValueError("Imagem inválida.") from e
    im.thumbnail((1400, 1400))
    base = Image.new("RGB", im.size, "white")
    base.paste(im, mask=im.getchannel("A"))
    dif = ImageChops.difference(base, Image.new("RGB", base.size, base.getpixel((0, 0))))
    caixa = dif.convert("L").point(lambda v: 255 if v > 30 else 0).getbbox()
    if caixa:
        base = base.crop(caixa)
    nome = _escrever(texto, fonte, cor)
    larg = int(base.width * 0.9)
    nome = nome.resize((larg, max(1, round(nome.height * larg / nome.width))), Image.Resampling.LANCZOS)
    vao = base.height // 20
    fundo = base.getpixel((0, 0)) if not caixa else (255, 255, 255)
    saida = Image.new("RGB", (base.width + 60, base.height + vao + nome.height + 60), fundo)
    saida.paste(base, (30, 30))
    saida.paste(nome, (30 + (base.width - larg) // 2, 30 + base.height + vao))
    return _png(saida)
