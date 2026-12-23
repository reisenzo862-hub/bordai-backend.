"""Cria um desenho simples com o Gemini. Só funciona com GEMINI_API_KEY e BORDAI_SENHA no servidor."""
import base64
import json
import os
import urllib.error
import urllib.request

PEDIDO = ("Crie um desenho original para bordado: {}. Estilo de adesivo chapado, no máximo 4 cores sólidas, "
          "formas grandes e simples, contornos grossos, sem degradê, sem sombra, sem texto, "
          "fundo totalmente branco, desenho centralizado.")


def disponivel():
    return bool(os.environ.get("GEMINI_API_KEY") and os.environ.get("BORDAI_SENHA"))


def criar_imagem(pedido):
    modelo = os.environ.get("GEMINI_MODELO", "gemini-3.1-flash-image")
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1/models/{modelo}:generateContent",
        data=json.dumps({"contents": [{"parts": [{"text": PEDIDO.format(pedido[:300])}]}]}).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            dados = json.load(r)
    except urllib.error.HTTPError as e:
        raise ValueError(f"A IA recusou o pedido (erro {e.code}). Confira a chave e o faturamento.") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise ValueError("A IA não respondeu. Tente de novo.") from e
    for c in dados.get("candidates", []):
        for parte in c.get("content", {}).get("parts", []):
            img = parte.get("inlineData") or parte.get("inline_data")
            if img and not parte.get("thought"):
                return base64.b64decode(img["data"])
    raise ValueError("A IA não devolveu um desenho. Mude o pedido e tente de novo.")
