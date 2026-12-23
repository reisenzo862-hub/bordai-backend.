"""Prévia do bordado: simula cada ponto como um fio de 0,4 mm sobre tecido neutro."""
import math

import cv2
import numpy as np

from .validar import segmentos

LINHA_MM = 0.40
TECIDO_RGB = (168, 162, 152)    # cinza-bege médio: a linha branca e a preta aparecem
MARGEM_MM = 4.0
LUZ = (-0.6, -0.8)              # luz vinda de cima, um pouco da esquerda


def _tecido(larg, alt, escala, rng):
    """Fundo com trama discreta."""
    x = np.sin(2 * np.pi * np.arange(larg, dtype=np.float32) / (0.7 * escala))
    y = np.sin(2 * np.pi * np.arange(alt, dtype=np.float32) / (0.7 * escala))
    relevo = 4 * np.outer(y, x) + rng.normal(0, 1.8, (alt, larg)).astype(np.float32)
    return np.clip(relevo[..., None] + np.float32(TECIDO_RGB), 0, 255).astype(np.uint8)


def renderizar(comandos, cores_rgb, escala_px_mm=None):
    """Devolve os bytes de um PNG recortado no desenho (com margem). Saltos não aparecem."""
    seg = list(segmentos(comandos))
    pts = np.array([p for _, a, b in seg for p in (a, b)] or [(0.0, 0.0)], float)
    origem = pts.min(axis=0) - MARGEM_MM
    tamanho = pts.max(axis=0) + MARGEM_MM - origem
    if escala_px_mm is None:            # o mais nítido que cabe em ~2 megapixels
        escala_px_mm = float(np.clip(math.sqrt(2_200_000 / (tamanho[0] * tamanho[1])), 7, 14))
    larg, alt = (int(v) for v in np.ceil(tamanho * escala_px_mm))
    rng = np.random.default_rng(0)      # mesma entrada, mesma imagem

    # superamostragem para suavizar as bordas (menor em imagens grandes, para poupar memória)
    amostra = 3 if larg * alt <= 2_500_000 else 2
    esc = escala_px_mm * amostra
    ox, oy = float(origem[0]), float(origem[1])
    linhas = [(c, ((a[0] - ox) * esc, (a[1] - oy) * esc), ((b[0] - ox) * esc, (b[1] - oy) * esc))
              for c, a, b in seg]

    def traco(img, a, b, cor, espessura):
        # shift=4: coordenadas com precisão de 1/16 de pixel
        cv2.line(img, (round(a[0] * 16), round(a[1] * 16)), (round(b[0] * 16), round(b[1] * 16)),
                 cor, max(1, round(espessura)), cv2.LINE_AA, 4)

    # sombra projetada no tecido, calculada já no tamanho final
    fundo = _tecido(larg, alt, escala_px_mm, rng)
    sombra = np.zeros((alt, larg), np.uint8)
    dx, dy = -LUZ[0] * 0.2 * esc, -LUZ[1] * 0.2 * esc
    for _, a, b in linhas:
        traco(sombra, ((a[0] + dx) / amostra, (a[1] + dy) / amostra),
              ((b[0] + dx) / amostra, (b[1] + dy) / amostra), 255, LINHA_MM * escala_px_mm)
    sombra = cv2.GaussianBlur(sombra, (0, 0), max(0.5, 0.15 * escala_px_mm))
    fator = cv2.cvtColor(255 - (sombra * 0.32).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    fundo = cv2.multiply(fundo, fator, scale=1 / 255)
    img = cv2.resize(fundo, (larg * amostra, alt * amostra), interpolation=cv2.INTER_NEAREST)

    w = LINHA_MM * esc
    variacao = rng.uniform(-0.05, 0.05, len(linhas))
    for (indice, a, b), v in zip(linhas, variacao):
        cor = cores_rgb[min(indice, len(cores_rgb) - 1)]
        comp = math.dist(a, b)
        ux, uy = ((b[0] - a[0]) / comp, (b[1] - a[1]) / comp) if comp else (1.0, 0.0)
        # o fio brilha mais quando está atravessado em relação à luz
        brilho = 0.90 + 0.16 * abs(ux * LUZ[1] - uy * LUZ[0]) + float(v)

        def tom(f, branco=0.0):
            return tuple(min(255.0, (c + (255 - c) * branco) * f * brilho) for c in cor)

        # normal do fio voltada para a luz
        nx, ny = (-uy, ux) if -uy * LUZ[0] + ux * LUZ[1] >= 0 else (uy, -ux)

        def trecho(recuo, desvio):
            return ((a[0] + ux * recuo + nx * desvio, a[1] + uy * recuo + ny * desvio),
                    (b[0] - ux * recuo + nx * desvio, b[1] - uy * recuo + ny * desvio))

        traco(img, a, b, tom(0.62), w)                                      # borda escura
        traco(img, *trecho(min(0.35 * w, comp / 4), 0.06 * w), tom(0.92), 0.65 * w)  # corpo
        traco(img, *trecho(0.27 * comp, 0.13 * w), tom(1.04, 0.22), 0.25 * w)        # reflexo

    img = cv2.resize(img, (larg, alt), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Falha ao gerar o PNG da prévia.")
    return png.tobytes()
