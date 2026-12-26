"""Contorno em cetim: uma coluna contínua por forma, com cantos em esquadria, costurada por último."""
import cv2
import numpy as np

from .contrato import Grupo

LARGURAS_MM = {"fino": 1.2, "medio": 1.6, "grosso": 2.4}


def _tracos(camadas, ppm, w, entre_cores, cor):
    """Cada divisa uma única vez: primeiro a silhueta, depois as formas de dentro."""
    uniao = np.zeros(camadas[0].mascara.shape, np.uint8)
    for c in camadas:
        uniao |= c.mascara.astype(np.uint8)
    # frestas finas entre cores não são furo de verdade: sem isto saía um contorno dobrado
    k = int(w * ppm) | 1
    uniao = cv2.morphologyEx(uniao, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    formas = [uniao]
    if entre_cores:
        internas = []
        for c in camadas:
            n, rot, dados, _ = cv2.connectedComponentsWithStats(c.mascara.astype(np.uint8))
            internas += [(dados[i, cv2.CC_STAT_AREA], (rot == i).astype(np.uint8))
                         for i in range(1, n) if dados[i, cv2.CC_STAT_AREA] >= 4 * ppm * ppm]
        formas += [m for _, m in sorted(internas, key=lambda x: -x[0])]
    feito = np.zeros(uniao.shape, np.uint8)
    grossura = int(1.4 * w * ppm) | 1
    # área que já é da cor do contorno não ganha contorno por dentro: só engrossaria e comeria o desenho
    mesma = np.zeros(uniao.shape, np.uint8)
    for c in camadas:
        if cor is not None and sum((a - b) ** 2 for a, b in zip(c.cor, cor)) < 70 ** 2:
            mesma |= c.mascara.astype(np.uint8)
    mesma = cv2.dilate(mesma, np.ones((int(0.5 * ppm) | 1,) * 2, np.uint8))
    for n, forma in enumerate(formas):
        if n == 1:
            feito |= mesma
        modo = cv2.RETR_CCOMP if n == 0 else cv2.RETR_EXTERNAL   # furos do desenho só na silhueta
        for c in cv2.findContours(forma, modo, cv2.CHAIN_APPROX_NONE)[0]:
            if cv2.arcLength(c, True) < 4 * ppm:
                continue
            p = c[:, 0]
            novo = feito[p[:, 1], p[:, 0]] == 0
            if novo.mean() > 0.9:
                q = cv2.approxPolyDP(c, 0.22 * ppm, True)[:, 0].astype(float)
                if len(q) >= 3:
                    yield q / ppm, True
            else:                        # só os trechos que ainda não têm contorno
                inicio = int(np.argmin(novo))
                p, novo = np.roll(p, -inicio, axis=0), np.roll(novo, -inicio)
                cortes = np.nonzero(np.diff(np.r_[0, novo.astype(np.int8), 0]))[0]
                for a, b in zip(cortes[::2], cortes[1::2]):
                    if b - a >= 3 * ppm:
                        q = cv2.approxPolyDP(p[a:b].reshape(-1, 1, 2), 0.22 * ppm, False)[:, 0]
                        yield q.astype(float) / ppm, False
            cv2.polylines(feito, [c], True, 1, grossura)


def _coluna(q, fechado, w, espacamento_mm):
    """Zigue-zague entre as duas bordas paralelas do traçado; nos cantos elas se encontram em esquadria."""
    q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 0.05]]
    if fechado:
        q = np.vstack([q, q[:1]])
    d = np.diff(q, axis=0)
    comp = np.linalg.norm(d, axis=1)
    if comp.sum() < 3:
        return []
    u = d / comp[:, None]
    n = np.stack([-u[:, 1], u[:, 0]], axis=1)
    antes = np.vstack([n[-1:] if fechado else n[:1], n])
    depois = np.vstack([n, n[:1] if fechado else n[-1:]])
    soma = antes + depois
    esquadria = soma / np.maximum(1 + (antes * depois).sum(axis=1), 0.35)[:, None]
    tam = np.linalg.norm(esquadria, axis=1)
    esquadria *= np.minimum(1, 1.3 / np.maximum(tam, 1e-9))[:, None]   # ponta muito fina não espeta
    a, b = q + esquadria * w / 2, q - esquadria * w / 2
    passo = espacamento_mm / 2
    saida, lado, sobra = [], 0, 0.0
    for i in range(len(d)):
        for s in np.arange(sobra, comp[i], passo):
            t = s / comp[i]
            borda = a if lado == 0 else b
            saida.append(tuple(map(float, borda[i] + (borda[i + 1] - borda[i]) * t)))
            lado ^= 1
        sobra = (sobra - comp[i]) % passo
    saida.append(tuple(map(float, (a if lado == 0 else b)[-1])))
    # no lado de dentro do canto os pontos se juntam: tira os que cairiam um em cima do outro
    limpo, recentes = [], []
    for p in saida:
        if all((p[0] - r[0]) ** 2 + (p[1] - r[1]) ** 2 >= 0.3 ** 2 for r in recentes):
            limpo.append(p)
            recentes = (recentes + [p])[-6:]
    return limpo


def gerar(camadas, ppm, espacamento_mm, largura="medio", entre_cores=True, cor=None):
    """(grupos do contorno, faixa que ele cobre). O preenchimento não precisa entrar na faixa."""
    if not camadas:
        return [], None
    w = LARGURAS_MM[largura]
    faixa = np.zeros(camadas[0].mascara.shape, np.uint8)
    grupos = []
    for q, fechado in _tracos(camadas, ppm, w, entre_cores, cor):
        coluna = _coluna(q, fechado, w, espacamento_mm)
        if coluna:
            grupos.append(Grupo([coluna]))
            # deixa 0,15 mm de cada lado por baixo do cetim, vedando qualquer fresta
            cv2.polylines(faixa, [np.round(q * ppm).astype(np.int32)], fechado, 1, max(1, round((w - 0.3) * ppm)))
    return grupos, faixa > 0
