import math

import cv2
import numpy as np

from . import base, contorno, cores, pes, preenchimento, previa, regioes, satin, seguranca, sequencia, validar
from .contrato import Regiao, Bloco, Grupo, Camada, ESPACAMENTO_MM, COMPENSACAO_MM


def ordenar(caminhos):
    """Vizinho mais próximo, podendo inverter o sentido: menos saltos e cortes."""
    resto, saida = list(caminhos), []
    while resto:
        if not saida:
            saida.append(resto.pop(0))
            continue
        fim = saida[-1][-1]
        i, inv = min(((i, v) for i in range(len(resto)) for v in (False, True)),
                     key=lambda t: math.dist(fim, resto[t[0]][-1 if t[1] else 0]))
        c = resto.pop(i)
        saida.append(c[::-1] if inv else c)
    return saida


def emendar(caminhos, mascara, ppm):
    """Une caminhos da BASE quando a ligação reta fica dentro da forma (o ponto de cima cobre)."""
    saida = []
    for c in caminhos:
        if saida:
            a, b = saida[-1][-1], c[0]
            d = math.dist(a, b)
            pts = [(a[0] + (b[0] - a[0]) * t / 40, a[1] + (b[1] - a[1]) * t / 40) for t in range(41)]
            h, w = mascara.shape
            if all(mascara[min(h - 1, max(0, int(y * ppm))), min(w - 1, max(0, int(x * ppm)))] for x, y in pts):
                n = max(1, math.ceil(d / 3.0))
                saida[-1] = saida[-1] + [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
                                         for i in range(1, n)] + c
                continue
        saida.append(c)
    return saida


# (espaçamento, compensação de repuxo) — pontos de partida, ajustar com testes no tecido
TECIDOS = {"normal": (0.40, 0.20), "toalha": (0.38, 0.30), "camiseta": (0.45, 0.30), "bone": (0.42, 0.25)}


def trocar_cores(camadas, trocas):
    """trocas: {índice da camada: "#rrggbb" ou "x" para não bordar}."""
    saida = []
    for i, c in enumerate(camadas):
        v = trocas.get(i)
        if v == "x":
            continue
        if v:
            c = Camada(tuple(int(v[k:k + 2], 16) for k in (1, 3, 5)), c.mascara)
        saida.append(c)
    return saida


def _parecida(cor, blocos):
    """Cor de algum bloco que na prática é a mesma linha do contorno (ou None)."""
    for b in blocos:
        if sum((a - c) ** 2 for a, c in zip(b.cor, cor)) < 70 ** 2:
            return b.cor
    return None


def _formas_inteiras(mascara, ppm):
    """Com contorno, cada forma é preenchida de uma vez, sem picotar as partes finas."""
    n, rot, dados, _ = cv2.connectedComponentsWithStats(mascara.astype(np.uint8))
    for i in range(1, n):
        area = dados[i, cv2.CC_STAT_AREA] / (ppm * ppm)
        if area >= 1.0:
            yield Regiao(rot == i, area, 0.0, 0.0, 25.0, "preenchimento")


def _converter(raw: bytes, largura_mm=100.0, altura_mm=100.0, max_cores=6,
              espacamento_mm=ESPACAMENTO_MM, remover_fundo=True, nome="bordado", girar=0.0, vazado=False,
              compensacao_mm=COMPENSACAO_MM, trocas=None, borda="nao", borda_cor="#000000",
              borda_largura="medio"):
    folga = 0.0 if borda == "nao" else contorno.LARGURAS_MM[borda_largura]   # o contorno sobra para fora
    camadas, ppm = cores.preparar_imagem(raw, largura_mm - folga, altura_mm - folga, max_cores,
                                         remover_fundo, girar, vazado)
    originais = ["#%02x%02x%02x" % c.cor for c in camadas]
    camadas = trocar_cores(camadas, trocas or {})
    grupos_borda, faixa = [], None
    cor_borda = tuple(int(borda_cor[k:k + 2], 16) for k in (1, 3, 5))
    if borda != "nao":
        grupos_borda, faixa = contorno.gerar(camadas, ppm, 0.5, borda_largura, borda == "tudo", cor_borda)
    blocos, contornos = [], []   # linhas finas vão por último, por cima dos preenchimentos
    for camada in camadas:
        bloco = Bloco(camada.cor)
        finos = Bloco(camada.cor)
        for r in (regioes.separar_regioes(camada.mascara, ppm) if faixa is None
                  else _formas_inteiras(camada.mascara & ~faixa, ppm)):
            caminhos = []
            if r.tipo == "linha":
                caminhos = ordenar(base.linha(r.mascara, ppm))
            elif r.tipo == "satin" and faixa is None:    # com contorno, preenchimento liso em tudo
                topo = satin.satinar(r.mascara, ppm, espacamento_mm=espacamento_mm,
                                     compensacao_mm=compensacao_mm)
                if topo:
                    caminhos = emendar(ordenar(base.base_satin(r.mascara, ppm)), r.mascara, ppm) + ordenar(topo)
            if not caminhos and r.tipo != "linha":
                caminhos = emendar(ordenar(base.base_preenchimento(r.mascara, ppm, r.angulo, faixa is None)), r.mascara, ppm) + ordenar(preenchimento.preencher(
                    r.mascara, ppm, r.angulo, espacamento_mm=espacamento_mm,
                    compensacao_mm=compensacao_mm))
                if faixa is not None:
                    caminhos = base.ligar(caminhos + base.beirada(r.mascara, ppm), r.mascara, ppm)
            if caminhos:
                (finos if r.tipo == "linha" else bloco).grupos.append(Grupo(caminhos))
        if bloco.grupos:
            blocos.append(bloco)
        if finos.grupos:
            contornos.append(finos)
    # a cor do 1º contorno é preenchida por último, para emendar com ele sem trocar a linha
    if contornos:
        cor = contornos[0].cor
        blocos.sort(key=lambda b: b.cor == cor)      # ordenação estável
        contornos.sort(key=lambda b: b.cor != cor)
    blocos += contornos
    if grupos_borda:
        igual = _parecida(cor_borda, blocos)
        blocos.sort(key=lambda b: b.cor == igual)
        cor_borda = igual or cor_borda
        blocos.append(Bloco(cor_borda, grupos_borda))
    if not blocos:
        raise ValueError("Não encontrei nada bordável na imagem.")
    comandos, paleta = sequencia.montar_comandos(blocos)
    return {
        "camadas": originais,
        "pes": pes.exportar(comandos, paleta, nome),
        "previa": previa.renderizar(comandos, paleta),
        "relatorio": validar.relatorio(comandos, paleta, bastidor=(largura_mm, altura_mm)),
    }


DENSIDADE_IDEAL = 10.0
DENSIDADE_PERIGOSA = 12.0    # mm de linha por mm²


def converter(raw: bytes, largura_mm=100.0, altura_mm=100.0, max_cores=6, espacamento_mm=ESPACAMENTO_MM,
              remover_fundo=True, nome="bordado", girar=0.0, vazado=False, compensacao_mm=COMPENSACAO_MM,
              trocas=None, borda="nao", borda_cor="#000000", borda_largura="medio"):
    """Converte e só entrega arquivo aprovado; se ficar denso, tenta de novo com as linhas mais abertas."""
    melhor = None
    for esp in (espacamento_mm, espacamento_mm * 1.2, espacamento_mm * 1.4):
        r = _converter(raw, largura_mm, altura_mm, max_cores, esp, remover_fundo, nome, girar, vazado,
                       compensacao_mm, trocas, borda, borda_cor, borda_largura)
        achados = seguranca.problemas(r["pes"])
        densidade = r["relatorio"]["densidade_max"]
        if not achados and (melhor is None or densidade < melhor["relatorio"]["densidade_max"]):
            melhor = r
        if not achados and densidade <= DENSIDADE_IDEAL:
            break
        if achados:
            motivo = achados
    if melhor is None:
        raise ValueError("Não liberei este arquivo para proteger a máquina: " + ", ".join(motivo) + ".")
    if melhor["relatorio"]["densidade_max"] > DENSIDADE_PERIGOSA:
        raise ValueError("Não liberei este arquivo: ficou pesado demais para a máquina. "
                         "Diminua o tamanho, use menos cores ou um desenho mais simples.")
    return melhor
