"""Converte um selo inventado e confere as métricas do .pes gerado."""
import io, sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw
from motor.pipeline import converter
from motor import pes, validar

def imagem():
    im = Image.new("RGB", (1000, 1000), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((90, 90, 910, 910), fill=(20, 60, 160))
    d.ellipse((170, 170, 830, 830), fill=(255, 205, 40))
    d.polygon([(500, 220), (565, 420), (775, 420), (605, 545), (670, 750), (500, 625),
               (330, 750), (395, 545), (225, 420), (435, 420)], fill=(30, 130, 70))
    d.rectangle((30, 940, 75, 975), outline="black", width=8)   # "ícone de print"
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()

t = time.time()
r = converter(imagem())
cmd, cores = pes.ler(r["pes"])
m = validar.relatorio(cmd, cores)
saida = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
(saida / "selo_teste.pes").write_bytes(r["pes"])
(saida / "previa_teste.png").write_bytes(r["previa"])
print("segundos", round(time.time() - t, 1), "cores", cores)
print(m)
assert m["ponto_max_mm"] <= 7.1 and m["largura_mm"] <= 101 and m["altura_mm"] <= 101
assert len(cores) == 3
