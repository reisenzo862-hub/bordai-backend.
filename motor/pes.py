"""Exporta PES (pyembroidery se houver; senão, gravador próprio PES v1 + PEC) e lê de volta."""
import os
import struct
import tempfile

PALETA = [(14,31,124),(10,85,163),(0,135,119),(75,107,175),(237,23,31),(209,92,0),(145,54,151),(228,154,203),
(145,95,172),(158,214,125),(232,169,0),(254,186,53),(255,255,0),(112,188,31),(192,148,0),(168,168,168),
(125,111,0),(255,255,179),(79,85,86),(0,0,0),(11,61,145),(119,1,118),(41,49,51),(42,19,1),(246,74,138),
(178,118,36),(252,187,197),(254,55,15),(240,240,240),(106,28,138),(168,221,196),(37,132,187),(254,179,67),
(255,243,107),(208,166,96),(209,84,0),(102,186,73),(19,74,70),(135,135,135),(216,204,198),(67,86,7),
(253,217,222),(249,147,188),(0,56,34),(178,175,212),(104,106,176),(239,227,185),(247,56,102),(181,75,100),
(19,43,26),(199,1,86),(254,158,50),(168,222,235),(0,103,62),(78,41,144),(47,126,32),(255,204,204),
(255,217,17),(9,91,166),(240,249,112),(227,243,91),(255,153,0),(255,240,141),(255,200,200)]

NOMES = ("Azul da Prússia,Azul,Verde petróleo,Azul centáurea,Vermelho,Marrom avermelhado,Magenta,Lilás claro,"
         "Lilás,Verde menta,Ouro escuro,Laranja claro,Amarelo,Verde limão,Latão,Prata,Marrom ferrugem,Creme amarronzado,"
         "Cinza estanho,Preto,Azul ultramar,Roxo real,Cinza escuro,Marrom escuro,Rosa escuro,Marrom claro,Salmão,"
         "Vermelhão,Branco,Violeta,Verde água,Azul céu,Abóbora,Amarelo creme,Cáqui,Marrom argila,Verde folha,"
         "Azul pavão,Cinza,Cinza quente,Oliva escuro,Pele rosada,Rosa,Verde profundo,Lavanda,Violeta glicínia,Bege,"
         "Carmim,Vermelho âmbar,Verde oliva,Fúcsia escuro,Tangerina,Azul claro,Verde esmeralda,Roxo,Verde musgo,"
         "Pele clara,Ouro,Azul elétrico,Amarelo limão,Verde vivo,Laranja,Creme,Aplique").split(",")

def linhas(dados):
    """Linhas na ordem em que a máquina vai pedir, lidas do próprio arquivo."""
    pec = struct.unpack("<I", dados[8:12])[0]
    n = (dados[pec + 48] + 1) & 0xFF
    return [{"nome": NOMES[i - 1], "cor": "#%02x%02x%02x" % PALETA[i - 1]} for i in dados[pec + 49:pec + 49 + n]]

def _indice(cor):
    return 1 + min(range(64), key=lambda i: sum((a - b) ** 2 for a, b in zip(PALETA[i], cor)))

def _centrar(comandos):
    pts = [(x, y) for op, x, y in comandos if op == "PONTO"]
    cx = (min(p[0] for p in pts) + max(p[0] for p in pts)) / 2
    cy = (min(p[1] for p in pts) + max(p[1] for p in pts)) / 2
    return [(op, round((x - cx) * 10), round((y - cy) * 10)) for op, x, y in comandos]

def _proprio(comandos, cores, nome="bordado"):
    c = _centrar(comandos)
    corpo = bytearray()
    ax = ay = 0
    troca, corte = 2, False
    def longo(v, flag):
        return struct.pack(">H", 0x8000 | (flag << 8) | (v & 0x0FFF))
    for op, x, y in c:
        if op == "CORTE":
            corte = True
        elif op == "COR":
            corpo += bytes((0xFE, 0xB0, troca))
            troca = 3 - troca
        elif op in ("PONTO", "SALTO"):
            dx, dy = x - ax, y - ay
            ax, ay = x, y
            if op == "SALTO":
                flag = 0x20 if corte else 0x10
                corte = False
                corpo += longo(dx, flag) + longo(dy, flag)
            else:
                for v in (dx, dy):
                    corpo += bytes((v & 0x7F,)) if -64 <= v <= 63 else longo(v, 0)
    corpo += b"\xff"
    xs = [x for op, x, _ in c if op == "PONTO"]
    ys = [y for op, _, y in c if op == "PONTO"]
    idx = [_indice(k) for k in cores]
    cab = bytearray(b"LA:%-16s\r" % nome[:8].encode("ascii", "replace") + b" " * 12 + b"\xff\x00\x06\x26" + b" " * 12)
    cab += bytes((len(idx) - 1, *idx)) + b" " * (463 - len(idx))
    bloco = bytearray(b"\x00\x00\x00\x00\x00\x31\xff\xf0")
    bloco += struct.pack("<hhhh", max(xs) - min(xs), max(ys) - min(ys), 0x1E0, 0x1B0) + corpo
    bloco[2:5] = len(bloco).to_bytes(3, "little")
    return b"#PES0001" + struct.pack("<I", 22) + bytes(10) + bytes(cab) + bytes(bloco) + bytes(228 * (len(idx) + 1))

def _corrigir_cortes(dados, certo):
    """A biblioteca pede corte de linha em todo salto; troca os pontos pelos do nosso
    gravador, que só corta depois do arremate. Cabeçalho e miniaturas ficam os dela."""
    def bloco(b):
        ini = struct.unpack("<I", b[8:12])[0] + 512
        return ini, ini + int.from_bytes(b[ini + 2:ini + 5], "little")
    a, b = bloco(dados)
    c, d = bloco(certo)
    return dados[:a] + certo[c:d] + dados[b:]

def exportar(comandos, cores_rgb, nome="bordado"):
    try:
        import pyembroidery as pe
    except ImportError:
        return _proprio(comandos, cores_rgb, nome)
    p = pe.EmbPattern()
    p.extras["name"] = nome[:8]
    for k in cores_rgb:
        p.add_thread({"color": (k[0] << 16) | (k[1] << 8) | k[2]})
    ops = {"PONTO": pe.STITCH, "SALTO": pe.JUMP, "CORTE": pe.TRIM, "COR": pe.COLOR_CHANGE}
    for op, x, y in _centrar(comandos):
        if op in ops:
            p.add_stitch_absolute(ops[op], x, y)
    p.add_stitch_absolute(pe.END, 0, 0)
    with tempfile.TemporaryDirectory() as d:
        caminho = os.path.join(d, "a.pes")
        pe.write_pes(p, caminho)
        with open(caminho, "rb") as f:
            return _corrigir_cortes(f.read(), _proprio(comandos, cores_rgb, nome))

def ler(dados):
    pec = struct.unpack("<I", dados[8:12])[0]
    n = (dados[pec + 48] + 1) & 0xFF
    cores = [PALETA[i - 1] for i in dados[pec + 49:pec + 49 + n]]
    i, x, y, out = pec + 528, 0, 0, []
    while dados[i] != 0xFF:
        if dados[i] == 0xFE and dados[i + 1] == 0xB0:
            out.append(("COR", x / 10, y / 10))
            i += 3
            continue
        v, flag = [], 0
        for _ in range(2):
            a = dados[i]
            if a & 0x80:
                flag |= a & 0x30
                k = ((a << 8) | dados[i + 1]) & 0xFFF
                v.append(k - 0x1000 if k > 0x7FF else k)
                i += 2
            else:
                v.append(a - 128 if a > 63 else a)
                i += 1
        if flag & 0x20:
            out.append(("CORTE", x / 10, y / 10))
        x, y = x + v[0], y + v[1]
        out.append(("SALTO" if flag else "PONTO", x / 10, y / 10))
    out.append(("FIM", x / 10, y / 10))
    return out, cores
