"""Contrato compartilhado. Unidades: mm; origem no canto superior esquerdo; y para baixo.
Máscaras são arrays bool HxW do canvas inteiro; mm = px / px_por_mm."""
from dataclasses import dataclass, field
import numpy as np

ESPACAMENTO_MM = 0.35   # entre linhas do tatami / penetrações do mesmo lado do satin
PONTO_MM = 3.0          # comprimento de ponto do preenchimento para curvas perfeitas
PONTO_MAX_MM = 4.0      # máximo de ponto corrido/preenchimento
SATIN_MAX_MM = 7.0      # largura máxima de coluna satin (um ponto de satin pode ir até isso)
PONTO_MIN_MM = 0.5
COMPENSACAO_MM = 0.35   # compensação de repuxo ampliada para eliminar falinhas
CORTE_ACIMA_MM = 4.5    # cortar linha se o deslocamento for maior que isso

Cor = tuple      # (r, g, b) ints 0-255
Ponto = tuple    # (x_mm, y_mm)
Caminho = list   # list[Ponto] contínuo; cada vértice é uma penetração da agulha
Comando = tuple  # (op, x_mm, y_mm), op em {"PONTO","SALTO","CORTE","COR","FIM"}
# SALTO move sem costurar; CORTE corta a linha na posição atual;
# COR passa para a próxima cor da lista (não existe antes da primeira); FIM é o último.

@dataclass
class Camada:            # uma cor de linha; máscaras de camadas não se sobrepõem
    cor: Cor
    mascara: np.ndarray

@dataclass
class Regiao:            # um pedaço conexo de uma camada
    mascara: np.ndarray
    area_mm2: float
    largura_mm: float    # largura local típica
    largura_max_mm: float
    angulo: float        # ângulo do preenchimento, graus
    tipo: str            # "preenchimento" | "satin" | "linha"

@dataclass
class Grupo:             # caminhos de UMA região, na ordem de costura (base primeiro)
    caminhos: list = field(default_factory=list)

@dataclass
class Bloco:             # o sequenciador pode reordenar grupos, nunca os caminhos dentro do grupo
    cor: Cor
    grupos: list = field(default_factory=list)
