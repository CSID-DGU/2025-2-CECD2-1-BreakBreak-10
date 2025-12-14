# app/main.py
# 실행: pip install fastapi "uvicorn[standard]" replicate openai
# uvicorn main:app --host 127.0.0.1 --port 8000

from fastapi import FastAPI, HTTPException
from fastapi import Depends
from fastapi.middleware.cors import CORSMiddleware
from typing import List

from settings import settings
from models import ImageRequest, ImageResponse
from models import TextGenerateRequestDto, TextGenerateResponseDto
from models import VocabRequestDto, WordMeaningDto
from models import RetellEvalRequest, RetellEvalResponse
from service.retell_service import evaluate_retell
from service.vocab_service import generate_vocab_meanings
from service.generate_images import ImageService
from service.generate_text import generate_story

app = FastAPI(title=settings.app_name, version="1.0.0")

if settings.cors_allow_all: 
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

def get_image_service() -> ImageService:
    return ImageService()

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/ai/image-generate", response_model=ImageResponse)
async def generate_images(req: ImageRequest, svc: ImageService = Depends(get_image_service)):
    urls = await svc.generate_images(req.prompts, req.refImgUrl, req.artStyle)
    return ImageResponse(urls=urls)

@app.post("/ai/text-generate", response_model=TextGenerateResponseDto)
def text_generate(req: TextGenerateRequestDto):
    try:
        return generate_story(req)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"text-generate failed: {e}")
    
@app.post("/ai/vocab", response_model=List[WordMeaningDto])
async def get_vocab_meanings(req: VocabRequestDto):
    return generate_vocab_meanings(req)

@app.post("/ai/retell", response_model=RetellEvalResponse)
async def retell_eval(req: RetellEvalRequest):
    return evaluate_retell(req)