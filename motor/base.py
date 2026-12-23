"""Base de sustentação e linhas finas."""
import cv2
import numpy as np
from skimage.morphology import skeletonize
from .preenchimento import preencher

def ramos(mascara):
    """Divide o esqueleto em ramos; cada ramo é uma lista de pixels (x, y) em ordem."""
    resto = {(int(x), int(y)) for y, x in zip(*np.nonzero(skeletonize(mascara)))}
    def viz(p):
        x, y = p
        retos = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        diag = [(x + 1, y + 1), (x - 1, y - 1), (x + 1, y - 1), (x - 1, y + 1)]
        return [q for q in retos + diag if q in resto]
    saida = []
    pontas = [p for p in sorted(resto) if len(viz(p)) == 1]
    while resto:
        p = next((q for q in pontas if q in resto), None) or min(resto)
        ramo = [p]
        resto.discard(p)
        while viz(ramo[-1]):
            q = viz(ramo[-1])[0]
            resto.discard(q)
            ramo.append(q)
        saida.append(ramo)
    return saida

def _reamostrar(px, ppm, passo_mm):
    p = np.array(px, float) / ppm
    if len(p) < 2:
        return []
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if s[-1] < 0.8:
        return []
    t = np.linspace(0, s[-1], max(2, int(round(s[-1] / passo_mm)) + 1))
    return [(float(a), float(b)) for a, b in zip(np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1]))]

def _borda(mascara, ppm, recuo_mm=0.5):
    k = int(2 * recuo_mm * ppm) | 1
    dentro = cv2.erode(mascara.astype(np.uint8), np.ones((k, k), np.uint8))
    cs, _ = cv2.findContours(dentro, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        pts = [tuple(q) for q in c[:, 0]]
        r = _reamostrar(pts + pts[:1], ppm, 2.5)
        if r:
            out.append(r)
    return out

def beirada(mascara, ppm):
    """Ponto corrido fino na borda, por cima do preenchimento: tira o serrilhado sem engrossar."""
    out = []
    for c in cv2.findContours(mascara.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        q = cv2.approxPolyDP(c, 0.15 * ppm, True)[:, 0].astype(float) / ppm
        if len(q) < 3:
            continue
        caminho = [tuple(map(float, q[0]))]
        for a, b in zip(q, np.roll(q, -1, axis=0)):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / 2.2)))
            caminho += [tuple(map(float, a + (b - a) * i / n)) for i in range(1, n + 1)]
        if len(caminho) > 4:
            out.append(caminho)
    return out

def ligar(caminhos, mascara, ppm, corta_mm=3.0, maximo_mm=80.0):
    """Em vez de cortar a linha, anda pela beirada até o próximo trecho (a beirada cobre depois)."""
    bordas = beirada(mascara, ppm)
    if not bordas or not caminhos:
        return caminhos
    bordas = [np.array(b) for b in bordas]
    saida = [list(caminhos[0])]
    voltas = 0
    for c in caminhos[1:]:
        a, z = np.array(saida[-1][-1]), np.array(c[0])
        if np.linalg.norm(a - z) <= corta_mm:
            saida.append(list(c))
            continue
        melhor = None
        for b in bordas:
            da, dz = np.linalg.norm(b - a, axis=1), np.linalg.norm(b - z, axis=1)
            i, j = int(da.argmin()), int(dz.argmin())
            if da[i] > 2.0 or dz[j] > 2.0:
                continue
            volta = b[:-1]
            n = len(volta)
            for passo in (1, -1):
                k = (j - i) * passo % n
                trecho = volta[(i + passo * np.arange(k + 1)) % n]
                comp = np.linalg.norm(np.diff(trecho, axis=0), axis=1).sum()
                if melhor is None or comp < melhor[0]:
                    melhor = (comp, trecho)
        if melhor and melhor[0] <= maximo_mm:
            t = melhor[1]
            f = (0.5, 0.27, 0.73)[voltas % 3]   # cada caminhada fura em pontos diferentes
            voltas += 1
            meio = t[:-1] + (t[1:] - t[:-1]) * f
            saida[-1] += [tuple(map(float, p)) for p in [t[0], *meio, t[-1]]] + list(c)
        else:
            saida.append(list(c))
    return saida

def base_preenchimento(mascara, px_por_mm, angulo, com_borda=True):
    k = int(px_por_mm) | 1
    dentro = cv2.erode(mascara.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    rede = preencher(dentro, px_por_mm, angulo + 90, espacamento_mm=2.0, ponto_mm=3.5,
                     compensacao_mm=0) if dentro.any() else []
    return (_borda(mascara, px_por_mm) if com_borda else []) + rede

def base_satin(mascara, px_por_mm):
    return [c for c in (_reamostrar(r, px_por_mm, 2.5) for r in ramos(mascara)) if c]

def linha(mascara, px_por_mm):
    out = []
    for r in ramos(mascara):
        c = _reamostrar(r, px_por_mm, 2.0)
        if c:
            out.append(c + c[::-1][1:] + c[1:])
    return out
