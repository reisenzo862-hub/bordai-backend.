"""Última conferência, feita no próprio arquivo .pes que vai para a máquina."""
import math
from collections import Counter

from . import pes

MAQUINA_MM = (160.0, 260.0)   # maior bastidor da Brother BP1530L
PONTO_MAX_MM = 7.1
SALTO_SEM_CORTE_MM = 5.0
FUROS_MESMO_PONTO = 8


def problemas(dados):
    """Lista o que há de perigoso no arquivo; lista vazia = liberado."""
    try:
        comandos, _ = pes.ler(dados)
    except (IndexError, KeyError, ValueError):
        return ["o arquivo saiu ilegível"]
    achados = []
    furos = Counter()
    pos, cortou, inicio = (0.0, 0.0), True, True
    xs, ys = [], []
    for op, x, y in comandos:
        if op in ("CORTE", "COR"):
            cortou = True
            continue
        if op == "FIM":
            break
        d = math.dist(pos, (x, y))
        if op == "PONTO":
            if d > PONTO_MAX_MM and not inicio:
                achados.append("ponto longo demais")
            furos[(round(x, 1), round(y, 1))] += 1
            cortou = inicio = False
        elif d > SALTO_SEM_CORTE_MM and not cortou:
            achados.append("linha arrastada sem corte")
        pos = (x, y)
        xs.append(x)
        ys.append(y)
    if not furos:
        return ["o arquivo não tem pontos"]
    if max(xs) - min(xs) > MAQUINA_MM[0] + 0.2 or max(ys) - min(ys) > MAQUINA_MM[1] + 0.2:
        achados.append("desenho maior que o bastidor da máquina (16 x 26 cm)")
    if max(furos.values()) > FUROS_MESMO_PONTO:
        achados.append("agulha furando vezes demais o mesmo lugar")
    return sorted(set(achados))


def maximo_furos(dados):
    comandos, _ = pes.ler(dados)
    return max(Counter((round(x, 1), round(y, 1)) for op, x, y in comandos if op == "PONTO").values())
