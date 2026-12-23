"""Sequenciador: transforma blocos (cor -> grupos -> caminhos) em comandos da máquina."""
from math import ceil, dist

from .contrato import Bloco, Comando, Cor, CORTE_ACIMA_MM, SATIN_MAX_MM

CONTINUA_MM = 0.8         # vão até aqui: segue costurando, sem salto
PENETRACAO_MIN_MM = 0.5   # penetrações mais próximas que isso são descartadas
ARREMATE_MM = 0.7         # comprimento dos pontinhos de arremate
MAX_NO_MESMO_LUGAR = 4     # furar demais o mesmo ponto embola a linha e força a agulha
CELULA_MM = 0.5
EPS = 1e-6                # folga para erros de ponto flutuante


def _perto(a, b):
    return dist(a, b) < PENETRACAO_MIN_MM - EPS


def _enxugar(caminho):
    """Descarta penetrações muito próximas, preservando as duas pontas do caminho.

    Um caminho menor que PENETRACAO_MIN_MM volta com um único ponto."""
    pontos = [(float(x), float(y)) for x, y in caminho]
    if not pontos:
        return []
    saida = [pontos[0]]
    for p in pontos[1:]:
        if not _perto(saida[-1], p):
            saida.append(p)
    fim = pontos[-1]
    if saida[-1] != fim:
        # a ponta final vale mais que os pontos internos vizinhos a ela
        while len(saida) > 1 and _perto(saida[-1], fim):
            saida.pop()
        if not _perto(saida[-1], fim):
            saida.append(fim)
    return saida


def _arremate(base, rumo):
    """Ponto a ARREMATE_MM de `base`, na direção de `rumo`."""
    k = ARREMATE_MM / dist(base, rumo)
    return (base[0] + (rumo[0] - base[0]) * k, base[1] + (rumo[1] - base[1]) * k)


def _juntar_por_cor(blocos):
    """Limpa os caminhos, ignora o que ficou vazio e une blocos seguidos de mesma cor."""
    juntos = []  # [(cor, [grupo, ...])], onde grupo é uma lista de caminhos
    for bloco in blocos:
        grupos = []
        for grupo in bloco.grupos:
            caminhos = [c for c in map(_enxugar, grupo.caminhos) if len(c) > 1]
            if caminhos:
                grupos.append(caminhos)
        if not grupos:
            continue
        cor = tuple(int(v) for v in bloco.cor)
        if juntos and juntos[-1][0] == cor:
            juntos[-1][1].extend(grupos)
        else:
            juntos.append((cor, grupos))
    return juntos


def montar_comandos(blocos: list[Bloco]) -> tuple[list[Comando], list[Cor]]:
    juntos = _juntar_por_cor(blocos)
    comandos = []
    agulha = (0.0, 0.0)
    anterior = None      # penetração antes da atual: dá a direção do arremate final
    costurando = False   # há linha presa no tecido (ainda não cortada)

    def costurar(p):
        """PONTO até `p`; só subdivide o que passar de SATIN_MAX_MM."""
        nonlocal agulha, anterior
        x0, y0 = agulha
        n = max(1, ceil((dist(agulha, p) - EPS) / SATIN_MAX_MM))
        for i in range(1, n + 1):
            q = p if i == n else (x0 + (p[0] - x0) * i / n, y0 + (p[1] - y0) * i / n)
            if dist(agulha, q) > EPS:
                anterior = agulha
            agulha = q
            comandos.append(("PONTO", *q))

    def celula(p):
        return (int(p[0] // CELULA_MM), int(p[1] // CELULA_MM))

    def arrematar_e_cortar():
        nonlocal costurando
        fim = agulha
        costurar(_arremate(fim, anterior))
        costurar(fim)
        comandos.append(("CORTE", *agulha))
        costurando = False

    for indice, (_, grupos) in enumerate(juntos):
        if indice:
            arrematar_e_cortar()
            comandos.append(("COR", *agulha))
        pendentes = list(grupos)
        while pendentes:
            # vizinho mais próximo: grupo que começa mais perto da agulha
            k = min(range(len(pendentes)), key=lambda i: dist(agulha, pendentes[i][0][0]))
            furos = {}           # o limite vale por forma: o contorno por cima não pode ficar falhado
            for caminho in pendentes.pop(k):
                inicio = caminho[0]
                vao = dist(agulha, inicio)
                if costurando and vao <= CONTINUA_MM + EPS:
                    # emenda direta; o início some se cair em cima da última penetração
                    resto = _enxugar([agulha] + caminho)[1:]
                else:
                    if costurando and vao > CORTE_ACIMA_MM + EPS:
                        arrematar_e_cortar()
                    agulha = inicio
                    comandos.append(("SALTO", *inicio))
                    costurar(inicio)
                    if not costurando:  # arremate inicial: vai e volta
                        costurar(_arremate(inicio, caminho[1]))
                        costurar(inicio)
                        costurando = True
                    resto = caminho[1:]
                for n, p in enumerate(resto):
                    # pula a penetração num lugar já muito furado, se o ponto seguinte continuar curto
                    if (n + 1 < len(resto) and furos.get(celula(p), 0) >= MAX_NO_MESMO_LUGAR
                            and dist(agulha, resto[n + 1]) <= SATIN_MAX_MM):
                        continue
                    furos[celula(p)] = furos.get(celula(p), 0) + 1
                    costurar(p)

    if costurando:
        arrematar_e_cortar()
    comandos.append(("FIM", *agulha))
    return comandos, [cor for cor, _ in juntos]
