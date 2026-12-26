"""Imagem -> camadas de cor."""
from io import BytesIO
import cv2
import numpy as np
from PIL import Image, ImageOps
from .contrato import Camada

PPM = 10.0

def _inclinacao(rgb, frente):
    """Graus que o desenho está torto, medidos nas retas quase horizontais/verticais (0 se incerto)."""
    cinza = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bordas = cv2.Canny(cinza, 50, 150) | cv2.Canny(frente.astype(np.uint8) * 255, 50, 150)
    minimo = int(0.12 * max(frente.shape))
    retas = cv2.HoughLinesP(bordas, 1, np.pi / 1440, 60, minLineLength=minimo, maxLineGap=3)
    if retas is None:
        return 0.0
    r = retas.reshape(-1, 4).astype(float)
    ang = (np.degrees(np.arctan2(r[:, 3] - r[:, 1], r[:, 2] - r[:, 0])) + 45) % 90 - 45
    peso = np.hypot(r[:, 2] - r[:, 0], r[:, 3] - r[:, 1])
    perto = np.abs(ang) <= 5
    ang, peso = ang[perto], peso[perto]
    if peso.sum() < 3 * minimo:
        return 0.0
    ordem = np.argsort(ang)
    meio = ang[ordem][np.searchsorted(np.cumsum(peso[ordem]), peso.sum() / 2)]
    concordam = np.abs(ang - meio) <= 0.6
    if peso[concordam].sum() < 0.6 * peso.sum():
        return 0.0
    return float(np.average(ang[concordam], weights=peso[concordam]))


def preparar_imagem(raw, largura_mm, altura_mm, max_cores=6, remover_fundo=True, girar=0.0, vazado=False):
    try:
        im = Image.open(BytesIO(raw))
        if im.width * im.height > 30_000_000:
            raise ValueError("Imagem grande demais.")
        im = ImageOps.exif_transpose(im).convert("RGBA")
    except OSError as e:
        raise ValueError("Imagem inválida.") from e
    im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    a = np.array(im)
    alfa = a[..., 3] > 127
    rgb = np.where(alfa[..., None], a[..., :3], 255).astype(np.uint8)
    rgb = cv2.medianBlur(rgb, 3)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    frente = alfa.copy()
    fundo = None
    if remover_fundo:
        borda = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        perto = (np.linalg.norm(lab - np.median(borda, axis=0), axis=2) < 18) | ~alfa
        _, rot = cv2.connectedComponents(perto.astype(np.uint8), connectivity=4)
        fora = np.unique(np.concatenate([rot[0], rot[-1], rot[:, 0], rot[:, -1]]))
        frente &= ~np.isin(rot, fora[fora > 0])
        fundo = np.median(borda, axis=0)
        if vazado:                      # miolo das letras na cor do fundo fica sem linha
            frente &= ~perto
    # lixo de print: blocos pequenos e afastados do desenho principal
    k = max(3, int(0.04 * max(frente.shape)) | 1)
    junto = cv2.dilate(frente.astype(np.uint8), np.ones((k, k), np.uint8))
    n, rot = cv2.connectedComponents(junto)
    if n > 2:
        areas = np.bincount(rot[frente], minlength=n)
        areas[0] = 0
        frente &= np.isin(rot, np.nonzero(areas >= 0.05 * areas.max())[0])
    if frente.sum() < 50:
        raise ValueError("Não achei um desenho para bordar.")
    # endireita o desenho e aplica o ajuste manual (girar > 0 = sentido horário)
    torto = _inclinacao(rgb, frente)
    giro = (torto if abs(torto) >= 0.15 else 0.0) - girar
    if giro:
        m = max(frente.shape) // 8
        rgb = np.pad(rgb, ((m, m), (m, m), (0, 0)), constant_values=255)
        frente = np.pad(frente, m)
        h, w = frente.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), giro, 1.0)
        rgb = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        frente = cv2.warpAffine(frente.astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_LINEAR) > 127
    # bastidor grande: mais pixels por mm para máxima definição e detalhe
    ppm = PPM if largura_mm * altura_mm <= 130 * 180 else 9.0
    ys, xs = np.nonzero(frente)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    esc = min((largura_mm - 1) * ppm / (x1 - x0), (altura_mm - 1) * ppm / (y1 - y0))
    tam = (max(1, round((x1 - x0) * esc)), max(1, round((y1 - y0) * esc)))
    rgb = cv2.resize(rgb[y0:y1, x0:x1], tam, interpolation=cv2.INTER_LANCZOS4)
    # borda lisa: amplia em tons de cinza e corta no meio, sem os degraus do "vizinho mais próximo"
    suave = cv2.resize(frente[y0:y1, x0:x1].astype(np.uint8) * 255, tam, interpolation=cv2.INTER_LANCZOS4)
    frente = cv2.GaussianBlur(suave, (3, 3), 0) > 127
    rgb = np.pad(rgb, ((5, 5), (5, 5), (0, 0)), constant_values=255)
    frente = np.pad(frente, 5)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # paleta: agrupa só os pixels "lisos" (longe de bordas), para não criar cor de mistura
    cinza = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    liso = frente & (cv2.morphologyEx(cinza, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) < 30)
    amostra = lab[liso if liso.sum() > 100 else frente]
    if len(amostra) > 40_000:          # amostra basta para achar as cores e poupa tempo/memória
        amostra = amostra[np.random.default_rng(0).choice(len(amostra), 40_000, replace=False)]
    cv2.setRNGSeed(0)
    K = min(12, len(amostra))
    _, r, c = cv2.kmeans(amostra, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .5), 3, cv2.KMEANS_PP_CENTERS)
    peso = np.bincount(r.ravel(), minlength=K)
    centros = []
    for i in np.argsort(-peso):
        if peso[i] < 0.005 * len(amostra):
            continue
        if all(np.linalg.norm(c[i] - d) > 25 for d in centros) and len(centros) < max_cores:
            centros.append(c[i])
    mapa = np.zeros(frente.shape, np.uint8)
    menor = np.full(frente.shape, np.inf, np.float32)
    for i, d in enumerate(centros):
        dist = np.linalg.norm(lab - d, axis=2)
        mapa[dist < menor] = i
        np.minimum(menor, dist, out=menor)
    del lab, menor
    mapa = cv2.medianBlur(mapa, 5)
    camadas = []
    k = int(0.7 * ppm) | 1
    beirada = cv2.dilate((~frente).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    for i, d in enumerate(centros):
        m = (mapa == i) & frente
        # sobra fininha na cor do fundo, por fora do contorno (borda suavizada da imagem): não borda
        if fundo is not None and np.linalg.norm(d - fundo) < 20:
            grosso = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
            m &= grosso | ~beirada
        if m.sum() >= 0.6 * ppm * ppm:
            cor = cv2.cvtColor(np.uint8([[np.clip(d, 0, 255)]]), cv2.COLOR_LAB2RGB)[0, 0]
            camadas.append(Camada(tuple(int(v) for v in cor), m))
    camadas.sort(key=lambda x: -x.mascara.sum())
    return camadas, ppm
