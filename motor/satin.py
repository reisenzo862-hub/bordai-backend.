"""Colunas satin: zigue-zague atravessado ao longo do esqueleto do traço."""
import cv2
import numpy as np
from skimage.morphology import skeletonize
from .base import ramos
from .contrato import ESPACAMENTO_MM, COMPENSACAO_MM, SATIN_MAX_MM

def satinar(mascara, px_por_mm, espacamento_mm=ESPACAMENTO_MM, compensacao_mm=COMPENSACAO_MM):
    ppm = px_por_mm
    h, w = mascara.shape
    dist = cv2.distanceTransform(mascara.astype(np.uint8), cv2.DIST_L2, 5)
    feito = np.zeros((h, w), np.uint8)

    def dentro(p):
        x, y = int(round(p[0])), int(round(p[1]))
        return 0 <= x < w and 0 <= y < h and mascara[y, x]

    # satin só em traço simples: cruzamentos fazem os fios se atravessarem e embolar
    esqueleto = skeletonize(mascara).astype(np.uint8)
    vizinhos = cv2.filter2D(esqueleto, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - esqueleto
    nos = cv2.dilate(((vizinhos >= 3) & (esqueleto > 0)).astype(np.uint8), np.ones((9, 9), np.uint8))
    if cv2.connectedComponents(nos)[0] - 1 > 2:
        return []

    caminhos = []
    cel = 1.0 * ppm                     # células de 1 mm
    carga = np.zeros((int(h / cel) + 2, int(w / cel) + 2))   # mm de linha por mm²
    limite = 2.8 / espacamento_mm       # satin normal fica em 2 / espaçamento

    def celulas(a, b):
        m = a + (b - a) * ((np.arange(12) + .5) / 12)[:, None]
        ij = np.clip((m / cel).astype(int), 0, [carga.shape[1] - 1, carga.shape[0] - 1])
        return ij[:, 1], ij[:, 0]

    for ramo in ramos(mascara):
        p = np.array(ramo, float)
        if len(p) < 4:
            continue
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        t = np.arange(0, s[-1], espacamento_mm * ppm / 2)
        cx, cy = np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])
        d = 0.8 * ppm
        pts = []
        ultimo = {}
        for i, ti in enumerate(t):
            tg = np.array([np.interp(ti + d, s, p[:, 0]) - np.interp(ti - d, s, p[:, 0]),
                           np.interp(ti + d, s, p[:, 1]) - np.interp(ti - d, s, p[:, 1])])
            norma = np.hypot(*tg)
            if norma < 1e-6:
                continue
            lado = 1 if i % 2 else -1
            n = np.array([-tg[1], tg[0]]) / norma * lado
            c = np.array([cx[i], cy[i]])
            raio = dist[int(round(c[1])), int(round(c[0]))]
            k = 0.0
            while k < min(raio * 1.5 + 2, SATIN_MAX_MM * ppm / 2) and dentro(c + n * (k + 1)):
                k += 1
            q = c + n * (k + compensacao_mm * ppm)
            # nos cruzamentos, não borda de novo o que outro ramo já cobriu
            meio = np.round(c).astype(int)
            if feito[meio[1], meio[0]] and dentro(q - n * 2) and feito[int(round((q - n * 2)[1])), int(round((q - n * 2)[0]))]:
                continue
            # no lado de dentro das curvas as penetrações se amontoam: pula o par
            if lado in ultimo and np.linalg.norm(q - ultimo[lado]) < 0.25 * ppm:
                continue
            if pts:
                onde = celulas(pts[-1], q)
                comp = np.linalg.norm(q - pts[-1]) / ppm
                if np.sort(carga[onde])[-3] > limite:     # já está cheio (canto ou cruzamento)
                    continue
                np.add.at(carga, onde, comp / 12)
            ultimo[lado] = q
            pts.append(q)
        if len(pts) > 1:
            cv2.polylines(feito, [np.round(pts).astype(np.int32)], False, 1, max(1, int(0.4 * ppm)))
            caminhos.append([(float(x) / ppm, float(y) / ppm) for x, y in pts])
    cobertura = feito[mascara].mean() if mascara.any() else 0
    return caminhos if cobertura >= 0.88 else []
