"""Separa uma camada em regiões e decide o tipo de ponto."""
import cv2
import numpy as np
from skimage.morphology import skeletonize
from .contrato import Regiao, SATIN_MAX_MM

def _medir(m, ppm, tipo=None):
    d = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    esq = skeletonize(m)
    larg = 2 * float(np.median(d[esq])) / ppm if esq.any() else 0.0
    maxima = 2 * float(d.max()) / ppm
    if tipo is None:
        tipo = "linha" if larg < 1.0 else "satin" if maxima <= SATIN_MAX_MM else "preenchimento"
    ys, xs = np.nonzero(m)
    pts = np.c_[xs, ys].astype(float)
    val, vec = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
    ang = 45.0
    if val[1] > 2.5 * max(val[0], 1e-6):
        ang = float(np.degrees(np.arctan2(vec[1, 1], vec[0, 1])))
    return Regiao(m, len(xs) / ppm ** 2, larg, maxima, ang, tipo)

def _partes(m, ppm, minimo=0.6):
    n, rot, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return [rot == i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= minimo * ppm ** 2]

def _buracos(m):
    _, h = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return 0 if h is None else int((h[0][:, 3] >= 0).sum())

def separar_regioes(mascara, px_por_mm):
    saida = []
    k = int(SATIN_MAX_MM * px_por_mm) | 1
    disco = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    for m in _partes(mascara, px_por_mm):
        if _buracos(m) >= 3:          # fundo em volta de letras: preenche inteiro
            saida.append(_medir(m, px_por_mm, "preenchimento"))
            continue
        r = _medir(m, px_por_mm)
        if r.largura_max_mm > SATIN_MAX_MM:
            # separa o miolo largo dos traços finos que saem dele
            largo = (cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disco) > 0) & m
            fino = m & ~largo
            # sobras de canto (curtas) ficam no miolo; só traço comprido vira satin
            tracos = [p for p in _partes(fino, px_por_mm, 4.0) if skeletonize(p).sum() >= 10 * px_por_mm]
            curtos = fino.copy()
            for p in tracos:
                curtos &= ~p
            largo = largo | curtos
            if largo.any() and fino.sum() > 0.25 * m.sum():
                resto = largo.copy()
                for p in tracos:
                    t = _medir(p, px_por_mm)
                    if t.largura_mm >= 1.0:
                        saida.append(t)
                    else:
                        resto |= p
                saida += [_medir(p, px_por_mm, "preenchimento") for p in _partes(resto, px_por_mm)]
                continue
        saida.append(r)
    return sorted(saida, key=lambda r: -r.area_mm2)
