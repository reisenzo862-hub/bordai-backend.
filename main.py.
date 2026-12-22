
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI(
    title="BordAI API",
    description="Backend de conversão de imagens para bordado"
)

@app.get("/")
def home():
    return {
        "app": "BordAI",
        "status": "online",
        "message": "Servidor funcionando!"
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/api/convert")
async def convert_image(image: UploadFile = File(...)):
    allowed = ["image/png", "image/jpeg"]

    if image.content_type not in allowed:
        raise HTTPException(
            status_code=400,
            detail="Formato de imagem não suportado"
        )

    content = await image.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Imagem vazia"
        )

    return {
        "status": "received",
        "filename": image.filename,
        "message": "Imagem recebida. Motor PES ainda não integrado."
    }
