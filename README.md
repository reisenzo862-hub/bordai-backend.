# BordAI 2.0

Converte PNG/JPEG em bordado .PES (Brother).

## Publicar no Render
1. No GitHub, envie `main.py`, `pagina.html`, `requirements.txt` e a pastas `motor/` e `fontes/` para a raiz do repositório.
2. Apague os arquivos antigos: `preprocess.py`, `contours.py`, `stitches.py`, `pes_exporter.py`, `test_conversion.py`, `requirements.txt.` e os `.pyc`.
3. Build: `pip install -r requirements.txt`. Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`.

## Antes de usar de verdade
Borde primeiro num retalho com entretela e confira na máquina o tamanho do bastidor.

## IA (opcional)
No Render, em Environment, crie `GEMINI_API_KEY` e `BORDAI_SENHA`. A geração de imagem pode ser cobrada pelo Google.
