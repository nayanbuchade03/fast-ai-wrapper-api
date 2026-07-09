from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import asyncio
import random

app = FastAPI(
    title="Mock AI Text Analyzer API",
    description="A proof-of-work wrapper demonstrating FastAPI, Pydantic, and async endpoints.",
    version="1.0.0"
)

class TextRequest(BaseModel):
    text: str
    include_keywords: bool = False

class AnalysisResponse(BaseModel):
    sentiment: str
    confidence_score: float
    keywords: list[str] | None = None

@app.post("/api/v1/analyze", response_model=AnalysisResponse)
async def analyze_text(request: TextRequest):
    if len(request.text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    await asyncio.sleep(1.5)

    sentiments = ["Positive", "Neutral", "Negative"]
    mock_sentiment = random.choice(sentiments)
    mock_score = round(random.uniform(0.70, 0.99), 2)
    
    response_data = {
        "sentiment": mock_sentiment,
        "confidence_score": mock_score
    }

    if request.include_keywords:
        words = request.text.split()
        response_data["keywords"] = random.sample(words, min(3, len(words)))

    return response_data

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": True}