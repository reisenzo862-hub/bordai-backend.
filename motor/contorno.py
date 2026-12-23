"""Contorno em cetim, como o do bordador: coluna lisa por cima de tudo, costurada por último."""
import cv2
import numpy as np
from skimage.morphology import skeletonize

from .base import ramos
from .contrato import Grupo

LARGURAS_MM = {"fino": 1.2, "medio": 1.6, "grosso": 2.4}


def _bordas(camadas, ppm, largura_mm, entre_cores, cor, dispensadas=False):
    """Máscara fina das divisas: com o tecido e, se pedido, entre uma cor e outra."""
    mapa = np.zeros(camadas[0].mascara.shape, np.uint8)
    for i, c in enumerate(camadas):
        mapa[c.mascara] = i + 1 if entre_cores else 1
    # ao lado de uma área já na cor do contorno não precisa de divisa: ela mesma faz o desenho
    mesma = np.zeros(mapa.shape, bool)
    for c in camadas:
        if cor is not None and sum((a - b) ** 2 for a, b in zip(c.cor, cor)) < 70 ** 2:
            mesma |= c.mascara
    b = np.zeros(mapa.shape, np.uint8)
    for a, z in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                 ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        dispensa = (mapa[a] > 0) & (mapa[z] > 0) & (mesma[a] | mesma[z])
        b[a] |= (mapa[a] != mapa[z]) & (dispensa if dispensadas else ~dispensa)
    # divisas mais juntas que o contorno (ex.: os dois lados de um risco) viram uma só
    k = int(largura_mm * ppm) | 1
    return cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def _emendar(trechos, alcance):
    """Junta pedaços cujas pontas se encontram, preferindo o que segue na mesma direção."""
    trechos = [np.array(t, float) for t in trechos]

    def rumo(t):                      # direção de saída pela última ponta
        v = t[-1] - t[max(0, len(t) - 6)]
        return v / (np.linalg.norm(v) or 1)

    saida = []
    trechos.sort(key=len)
    while trechos:
        atual = trechos.pop()
        for _ in range(2):            # cresce por uma ponta, depois pela outra
            while True:
                melhor = None
                for i, t in enumerate(trechos):
                    for cand in (t, t[::-1]):
                        d = np.linalg.norm(atual[-1] - cand[0])
                        if d <= alcance:
                            nota = d / alcance + float(rumo(atual) @ rumo(cand[::-1]))
                            if melhor is None or nota < melhor[0]:
                                melhor = (nota, i, cand)
                if melhor is None:
                    break
                atual = np.vstack([atual, melhor[2]])
                trechos.pop(melhor[1])
            atual = atual[::-1]
        saida.append(atual)
    return saida


def _linhas(camadas, ppm, largura_mm, entre_cores, cor, dispensadas=False):
    """Traçado do contorno em mm, já alisado (retas retas, cantos marcados)."""
    saida = []
    pedacos = [r for r in ramos(_bordas(camadas, ppm, largura_mm, entre_cores, cor, dispensadas)) if len(r) > 2]
    for ramo in _emendar(pedacos, 1.6 * ppm):
        if len(ramo) < 1.5 * ppm:
            continue
        p = np.array(ramo, np.float32)
        fechado = np.linalg.norm(p[0] - p[-1]) <= 1.0 * ppm
        q = cv2.approxPolyDP(p.reshape(-1, 1, 2), 0.15 * ppm, bool(fechado))[:, 0].astype(float) / ppm
        if len(q) < 2:
            continue
        if fechado:
            q = np.vstack([q, q[:1]])
        q = _afiar(q, largura_mm)
        saida.append(_partir_nos_cantos(q, largura_mm, fechado))
    return saida


def _afiar(q, curto):
    """Canto chanfrado (um trechinho entre duas retas longas) volta a ser um canto vivo."""
    q = list(q)
    i = 1
    while i + 2 < len(q):
        a, b, c, d = q[i - 1], q[i], q[i + 1], q[i + 2]
        u, v = b - a, d - c
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        cruz = u[0] * v[1] - u[1] * v[0]
        if (np.linalg.norm(c - b) < curto and min(nu, nv) > curto and u @ v < 0.6 * nu * nv
                and abs(cruz) > 1e-6):
            w = c - a
            x = a + u * ((w[0] * v[1] - w[1] * v[0]) / cruz)
            if max(np.linalg.norm(x - b), np.linalg.norm(x - c)) <= 1.5 * curto:
                q[i:i + 2] = [x]
        i += 1
    return np.array(q)


def _esticar(q, ponta, quanto):
    v = q[ponta] - q[1 if ponta == 0 else -2]
    q[ponta] = q[ponta] + v / (np.linalg.norm(v) or 1) * quanto


def _partir_nos_cantos(q, largura_mm, fechado):
    """Canto vivo vira duas colunas, uma terminando por cima da outra (sem laçadas no canto)."""
    v = np.diff(q, axis=0)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    comp = np.linalg.norm(np.diff(q, axis=0), axis=1)
    cosseno = (v[:-1] * v[1:]).sum(axis=1)
    cantos = [i + 1 for i, c in enumerate(cosseno)
              if c < np.cos(np.radians(50)) and min(comp[i], comp[i + 1]) > largura_mm]
    cortes = [0, *cantos, len(q) - 1]
    partes = [q[i:j + 1].copy() for i, j in zip(cortes, cortes[1:])]
    for n, parte in enumerate(partes):
        # cada coluna passa do canto; a seguinte começa encostada nela, sem cobrir duas vezes
        depois_de_canto = n > 0 or (fechado and bool(cantos))
        _esticar(parte, 0, (-0.4 if depois_de_canto else 0.3) * largura_mm)
        _esticar(parte, -1, 0.4 * largura_mm)
    return partes

def _em(q, s, t):
    t = np.clip(t, 0, s[-1])
    return np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], axis=1)


def _coluna(q, w, espacamento_mm):
    """Zigue-zague de largura w seguindo o traçado q."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    if s[-1] < 1.2:
        return []
    t = np.linspace(0, s[-1], max(3, int(s[-1] / (espacamento_mm / 2)) + 1))
    meio = _em(q, s, t)
    rumo = _em(q, s, t + 0.6) - _em(q, s, t - 0.6)   # janela: o cetim gira suave na curva
    rumo /= np.maximum(np.linalg.norm(rumo, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-rumo[:, 1], rumo[:, 0]], axis=1)
    cetim = meio + normal * np.where(np.arange(len(t)) % 2, -0.5, 0.5)[:, None] * w
    ficam, ultimo = [], [None, None]     # curva fechada: não empilha pontos no lado de dentro
    for i, ponto in enumerate(cetim):
        if ultimo[i % 2] is None or np.linalg.norm(ponto - ultimo[i % 2]) >= 0.3:
            ficam.append(i)
            ultimo[i % 2] = ponto
    return [tuple(map(float, p)) for p in cetim[ficam]]


def grupos(camadas, ppm, espacamento_mm, largura="medio", entre_cores=True, cor=None):
    if not camadas:
        return []
    w = LARGURAS_MM[largura]
    saida = []
    for partes in _linhas(camadas, ppm, w, entre_cores, cor):
        colunas = [c for c in (_coluna(q, w, espacamento_mm) for q in partes) if c]
        if colunas:
            saida.append(Grupo(colunas))
    # onde a área já é da cor do contorno, um ponto corrido duplo só para acertar a beirada
    if entre_cores:
        for partes in _linhas(camadas, ppm, w, entre_cores, cor, True):
            corridos = []
            for q in partes:
                s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
                if s[-1] >= 1.5:
                    ida = [tuple(map(float, p)) for p in _em(q, s, np.linspace(0.4 * w, max(0.4 * w, s[-1] - 0.4 * w), int(s[-1] / 2.0) + 2))]
                    corridos.append(ida + ida[::-1][1:])
            if corridos:
                saida.append(Grupo(corridos))
    return saida
