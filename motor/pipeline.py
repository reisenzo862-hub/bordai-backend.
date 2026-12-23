import math

from . import base, cores, pes, preenchimento, previa, regioes, satin, sequencia, validar
from .contrato import Bloco, Grupo, ESPACAMENTO_MM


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


def converter(raw: bytes, largura_mm=100.0, altura_mm=100.0, max_cores=6,
              espacamento_mm=ESPACAMENTO_MM, remover_fundo=True):
    camadas, ppm = cores.preparar_imagem(raw, largura_mm, altura_mm, max_cores, remover_fundo)
    blocos = []
    for camada in camadas:
        bloco = Bloco(camada.cor)
        for r in regioes.separar_regioes(camada.mascara, ppm):
            caminhos = []
            if r.tipo == "linha":
                caminhos = ordenar(base.linha(r.mascara, ppm))
            elif r.tipo == "satin":
                topo = satin.satinar(r.mascara, ppm, espacamento_mm=espacamento_mm)
                if topo:
                    caminhos = ordenar(base.base_satin(r.mascara, ppm)) + ordenar(topo)
            if not caminhos and r.tipo != "linha":
                caminhos = ordenar(base.base_preenchimento(r.mascara, ppm, r.angulo)) + ordenar(preenchimento.preencher(
                    r.mascara, ppm, r.angulo, espacamento_mm=espacamento_mm))
            if caminhos:
                bloco.grupos.append(Grupo(caminhos))
        if bloco.grupos:
            blocos.append(bloco)
    if not blocos:
        raise ValueError("Não encontrei nada bordável na imagem.")
    comandos, paleta = sequencia.montar_comandos(blocos)
    return {
        "pes": pes.exportar(comandos, paleta),
        "previa": previa.renderizar(comandos, paleta),
        "relatorio": validar.relatorio(comandos, paleta, bastidor=(largura_mm, altura_mm)),
    }
