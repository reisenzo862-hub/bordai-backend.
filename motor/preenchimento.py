"""Preenchimento tatami."""
import cv2
import numpy as np
from .contrato import ESPACAMENTO_MM, PONTO_MM, COMPENSACAO_MM

def preencher(mascara, px_por_mm, angulo, espacamento_mm=ESPACAMENTO_MM, ponto_mm=PONTO_MM,
              compensacao_mm=COMPENSACAO_MM):
    ppm = px_por_mm
    h, w = mascara.shape
    lado = int(np.hypot(h, w)) + 8
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, 1.0)
    M[:, 2] += ((lado - w) / 2, (lado - h) / 2)
    r = cv2.warpAffine(mascara.astype(np.uint8) * 255, M, (lado, lado), flags=cv2.INTER_LINEAR) > 127
    inv = cv2.invertAffineTransform(M)
    linhas = np.nonzero(r.any(axis=1))[0]
    if not len(linhas):
        return []
    abertas, secoes = [], []          # seção: [(y, x0, x1), ...]
    passo = espacamento_mm * ppm
    for i, y in enumerate(np.arange(linhas[0] + passo / 2, linhas[-1] + 1, passo)):
        d = np.diff(np.r_[0, r[int(y)].astype(np.int8), 0])
        trechos = list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))
        liga = {j: [s for s in abertas if s[-1][1] < b and a < s[-1][2]] for j, (a, b) in enumerate(trechos)}
        usos = {}
        for ss in liga.values():
            for s in ss:
                usos[id(s)] = usos.get(id(s), 0) + 1
        novas = []
        for j, (a, b) in enumerate(trechos):
            ss = liga[j]
            if len(ss) == 1 and usos[id(ss[0])] == 1:
                ss[0].append((y, a, b))
                novas.append(ss[0])
            else:
                s = [(y, a, b)]
                secoes.append(s)
                novas.append(s)
        abertas = novas
    comp, p = compensacao_mm * ppm, ponto_mm * ppm
    caminhos = []
    # Underlay (Edge Walk): sustentação interna para ancorar o tecido como um mestre de bordado
    underlay_caminhos = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m_erodida = cv2.erode(mascara.astype(np.uint8), kernel, iterations=1) > 0
    if m_erodida.any():
        cnts, _ = cv2.findContours(m_erodida.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            if len(cnt) > 2:
                pts = [(float(pt[0][0]) / ppm, float(pt[0][1]) / ppm) for pt in cnt]
                pts.append(pts[0])
                underlay_caminhos.append(pts)

    for s in secoes:
        pts = []
        for n, (y, a, b) in enumerate(s):
            a, b = a - comp, b + comp
            linha = int(round(y / passo))
            off = (linha % 4) * p / 4
            meio = [x for x in np.arange(np.floor((a - off) / p) * p + off, b, p)
                    if a + 0.6 * ppm < x < b - 0.6 * ppm]
            xs = [a, *meio, b]
            if n % 2:
                xs.reverse()
            pts += [(x, y) for x in xs]
        q = np.array(pts) @ inv[:, :2].T + inv[:, 2]
        caminhos.append([(float(x) / ppm, float(y) / ppm) for x, y in q])
    return underlay_caminhos + caminhos
