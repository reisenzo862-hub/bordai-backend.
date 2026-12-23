"""Relatório de qualidade do bordado a partir da lista de comandos."""
import math
from collections import Counter
from itertools import takewhile

import cv2
import numpy as np

from .contrato import PONTO_MIN_MM

PONTO_LIMITE_MM = 7.1       # ponto mais longo que isso é erro
FOLGA_BASTIDOR_MM = 0.1     # só arredondamento (o PES usa unidades de 0,1 mm)
PONTOS_POR_MIN = 600
SEG_POR_CORTE = 7.0
SEG_POR_TROCA_COR = 60.0    # máquina de uma agulha: a troca de linha é manual
PCT_CURTOS_MAX = 8.0
CORTES_MAX = 100
JANELA_DENSIDADE_MM = 2.0
DENSIDADE_ALTA = 9.0        # mm de linha por mm²; como referência, tatami = 2,5 e satin = 5
BASTIDORES_BROTHER = ((100, 100), (130, 180), (160, 260), (180, 300))


def segmentos(comandos):
    """Gera (indice_cor, a, b) para cada trecho de linha costurado; saltos não entram."""
    pos = movimento = None
    cor = 0
    for op, x, y in comandos:
        if op == "FIM":
            break
        if op == "COR":
            cor += 1
        elif op in ("PONTO", "SALTO"):
            if op == "PONTO" and pos is not None:
                # a penetração de ancoragem no destino do salto não é um ponto curto
                if not (movimento == "SALTO" and math.dist(pos, (x, y)) < 1e-6):
                    yield cor, pos, (x, y)
            pos, movimento = (x, y), op


def _densidade_max(seg):
    """Maior quantidade de linha (mm por mm²) em qualquer janela quadrada; seg é Nx4."""
    if not len(seg):
        return 0.0
    celula = 0.25
    inicio, delta = seg[:, :2], seg[:, 2:] - seg[:, :2]
    comp = np.hypot(delta[:, 0], delta[:, 1])
    # divide cada ponto em amostras de até 0,1 mm, cada uma levando sua fração do comprimento
    n = np.maximum(np.ceil(comp / 0.1).astype(int), 1)
    i = np.repeat(np.arange(len(seg)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[i]
    amostras = inicio[i] + delta[i] * t[:, None]
    k = round(JANELA_DENSIDADE_MM / celula)
    ij = np.floor((amostras - amostras.min(axis=0)) / celula).astype(int) + k
    grade = np.zeros((ij[:, 1].max() + k + 1, ij[:, 0].max() + k + 1))
    np.add.at(grade, (ij[:, 1], ij[:, 0]), (comp / n)[i])
    soma = cv2.boxFilter(grade, -1, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)
    return float(soma.max()) / JANELA_DENSIDADE_MM ** 2


def _bastidor_brother(largura, altura):
    f = FOLGA_BASTIDOR_MM
    for w, h in BASTIDORES_BROTHER:
        if largura <= w + f and altura <= h + f:
            return f"Cabe no bastidor Brother de {w} x {h} mm."
        if altura <= w + f and largura <= h + f:
            return f"Cabe no bastidor Brother de {w} x {h} mm, girando o desenho 90°."
    w, h = BASTIDORES_BROTHER[-1]
    return f"Não cabe em nenhum bastidor Brother comum (o maior considerado é {w} x {h} mm)."


def _mm(v):
    return f"{v:.1f}".replace(".", ",")


def relatorio(comandos, cores_rgb, bastidor=(100, 100)):
    conta = Counter(c[0] for c in takewhile(lambda c: c[0] != "FIM", comandos))
    seg = np.array([(*a, *b) for _, a, b in segmentos(comandos)], float).reshape(-1, 4)
    comp = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    largura = altura = 0.0
    if len(seg):
        largura, altura = (float(v) for v in np.ptp(seg.reshape(-1, 2), axis=0))

    pontos, cortes = conta["PONTO"], conta["CORTE"]
    trocas = conta["COR"]
    ponto_max = float(comp.max()) if len(comp) else 0.0
    pct_curtos = 100.0 * float(np.mean(comp < PONTO_MIN_MM - 1e-6)) if len(comp) else 0.0
    densidade = _densidade_max(seg)
    tempo = pontos / PONTOS_POR_MIN + (cortes * SEG_POR_CORTE + trocas * SEG_POR_TROCA_COR) / 60

    erros, avisos = [], []
    if not len(seg):
        erros.append("Erro: o desenho não tem nenhum ponto.")
    longos = int((comp > PONTO_LIMITE_MM + 1e-6).sum())
    if longos:
        erros.append(f"Erro: {longos} ponto(s) acima de {_mm(PONTO_LIMITE_MM)} mm "
                     f"(o maior tem {_mm(ponto_max)} mm).")
    if largura > bastidor[0] + FOLGA_BASTIDOR_MM or altura > bastidor[1] + FOLGA_BASTIDOR_MM:
        erros.append(f"Erro: o desenho ({_mm(largura)} x {_mm(altura)} mm) é maior que o "
                     f"bastidor ({_mm(bastidor[0])} x {_mm(bastidor[1])} mm).")
    if pct_curtos > PCT_CURTOS_MAX:
        avisos.append(f"Muitos pontos curtos: {_mm(pct_curtos)}% têm menos de "
                      f"{_mm(PONTO_MIN_MM)} mm (risco de quebrar linha ou embolar).")
    if cortes > CORTES_MAX:
        avisos.append(f"Muitos cortes de linha ({cortes}): o bordado vai demorar mais.")
    if densidade > DENSIDADE_ALTA:
        avisos.append(f"Há áreas muito densas ({_mm(densidade)} mm de linha por mm²): "
                      "o tecido pode franzir ou a agulha quebrar.")
    if len(seg):
        avisos.append(_bastidor_brother(largura, altura))

    return {
        "largura_mm": round(largura, 1),
        "altura_mm": round(altura, 1),
        "pontos": pontos,
        "saltos": conta["SALTO"],
        "cortes": cortes,
        "cores": trocas + 1 if pontos else 0,
        "ponto_max_mm": round(ponto_max, 2),
        "pct_curtos": round(pct_curtos, 1),
        "densidade_max": round(densidade, 2),
        "tempo_min": round(tempo, 1),
        "avisos": erros + avisos,
        "ok": not erros,
    }
