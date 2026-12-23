from . import base, cores, pes, preenchimento, previa, regioes, satin, sequencia, validar
from .contrato import Bloco, Grupo, ESPACAMENTO_MM


def converter(raw: bytes, largura_mm=100.0, altura_mm=100.0, max_cores=6,
              espacamento_mm=ESPACAMENTO_MM, remover_fundo=True):
    camadas, ppm = cores.preparar_imagem(raw, largura_mm, altura_mm, max_cores, remover_fundo)
    blocos = []
    for camada in camadas:
        bloco = Bloco(camada.cor)
        for r in regioes.separar_regioes(camada.mascara, ppm):
            caminhos = []
            if r.tipo == "linha":
                caminhos = base.linha(r.mascara, ppm)
            elif r.tipo == "satin":
                topo = satin.satinar(r.mascara, ppm, espacamento_mm=espacamento_mm)
                if topo:
                    caminhos = base.base_satin(r.mascara, ppm) + topo
            if not caminhos and r.tipo != "linha":
                caminhos = base.base_preenchimento(r.mascara, ppm, r.angulo) + preenchimento.preencher(
                    r.mascara, ppm, r.angulo, espacamento_mm=espacamento_mm)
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
