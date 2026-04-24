"""
🎭 Sentiment Analysis REST API
For Events & Tickets Graduation Project
Built with FastAPI + DistilBERT

Run: python sentiment_api.py
Swagger UI: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import pipeline
import torch
import os
import uvicorn
from typing import List
from datetime import datetime

# ╔══════════════════════════════════════════════════════════════╗
# ║                     APP SETUP                                ║
# ╚══════════════════════════════════════════════════════════════╝

app = FastAPI(
    title="🎭 Sentiment Analysis API",
    description=(
        "English Sentiment Analysis API for the Events & Tickets Platform.\n\n"
        "**Model:** DistilBERT (distilbert-base-uncased) fine-tuned for 3-class sentiment.\n\n"
        "**Classes:** Positive, Neutral, Negative\n\n"
        "**Use Cases:**\n"
        "- Analyze user reactions/reviews on events\n"
        "- Monitor chat messages for negative sentiment\n"
        "- Generate event sentiment dashboards\n"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    contact={
        "name": "Events & Tickets AI Team",
    },
)

# CORS - Allow ASP.NET backend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # In production, restrict to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ╔══════════════════════════════════════════════════════════════╗
# ║                  REQUEST / RESPONSE MODELS                   ║
# ╚══════════════════════════════════════════════════════════════╝

class SentimentRequest(BaseModel):
    text: str = Field(
        ...,
        description="The text to analyze for sentiment",
        min_length=1,
        max_length=5000,
    )

    class Config:
        json_schema_extra = {
            "example": {
                "text": "This event was amazing! The venue was perfect and the speakers were outstanding."
            }
        }


class SentimentProbabilities(BaseModel):
    positive: float = Field(..., description="Probability of positive sentiment (0.0 - 1.0)")
    neutral: float = Field(..., description="Probability of neutral sentiment (0.0 - 1.0)")
    negative: float = Field(..., description="Probability of negative sentiment (0.0 - 1.0)")


class SentimentResponse(BaseModel):
    text: str = Field(..., description="Original input text")
    sentiment: str = Field(..., description="Predicted sentiment: positive, neutral, or negative")
    confidence: float = Field(..., description="Confidence score (0.0 - 1.0)")
    probabilities: SentimentProbabilities
    analyzed_at: str = Field(..., description="ISO timestamp of when analysis was performed")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "This event was amazing!",
                "sentiment": "positive",
                "confidence": 0.963215,
                "probabilities": {
                    "positive": 0.963215,
                    "neutral": 0.025431,
                    "negative": 0.011354,
                },
                "analyzed_at": "2026-03-12T03:54:00.000000",
            }
        }


class BatchRequest(BaseModel):
    texts: List[str] = Field(
        ...,
        description="List of texts to analyze (max 50)",
        min_length=1,
        max_length=50,
    )

    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "The concert was absolutely fantastic!",
                    "Terrible experience, never coming back.",
                    "The event was okay, nothing special.",
                ]
            }
        }


class BatchResponse(BaseModel):
    results: List[SentimentResponse]
    total: int
    positive_count: int
    neutral_count: int
    negative_count: int
    positive_percentage: float
    neutral_percentage: float
    negative_percentage: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    device: str
    labels: List[str]
    timestamp: str


# ╔══════════════════════════════════════════════════════════════╗
# ║                    LOAD MODEL                                ║
# ╚══════════════════════════════════════════════════════════════╝

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_model")

print("=" * 60)
print("🎭 Sentiment Analysis API - Loading Model...")
print(f"📂 Model path: {MODEL_PATH}")

device_id = 0 if torch.cuda.is_available() else -1
device_name = "GPU (CUDA)" if device_id == 0 else "CPU"
print(f"🖥️  Device: {device_name}")

try:
    nlp = pipeline(
        "text-classification",
        model=MODEL_PATH,
        tokenizer=MODEL_PATH,
        device=device_id,
        top_k=None,  # Return ALL class probabilities
    )
    MODEL_LOADED = True
    print("✅ Model loaded successfully!")
except Exception as e:
    nlp = None
    MODEL_LOADED = False
    print(f"❌ Failed to load model: {e}")

print("=" * 60)


# ╔══════════════════════════════════════════════════════════════╗
# ║                    HELPER FUNCTIONS                          ║
# ╚══════════════════════════════════════════════════════════════╝

def analyze_single_text(text: str) -> SentimentResponse:
    """Analyze a single text and return structured response."""
    if not MODEL_LOADED or nlp is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check server logs.")

    result = nlp(text)[0]  # Returns list of {label, score} for each class

    # Build probabilities dict
    probs = {item["label"]: round(item["score"], 6) for item in result}

    # Get top prediction
    top = max(result, key=lambda x: x["score"])

    return SentimentResponse(
        text=text,
        sentiment=top["label"],
        confidence=round(top["score"], 6),
        probabilities=SentimentProbabilities(
            positive=probs.get("positive", 0.0),
            neutral=probs.get("neutral", 0.0),
            negative=probs.get("negative", 0.0),
        ),
        analyzed_at=datetime.utcnow().isoformat(),
    )


# ╔══════════════════════════════════════════════════════════════╗
# ║                       API ENDPOINTS                          ║
# ╚══════════════════════════════════════════════════════════════╝

# ---------- Root ----------
@app.get("/", tags=["🏠 Root"])
async def root():
    """Welcome endpoint. Visit /docs for interactive Swagger UI."""
    return {
        "message": "🎭 Sentiment Analysis API is running!",
        "docs": "Visit /docs for interactive Swagger UI",
        "redoc": "Visit /redoc for ReDoc documentation",
        "version": "1.0.0",
    }


# ---------- Health Check ----------
@app.get(
    "/api/sentiment/health",
    response_model=HealthResponse,
    tags=["❤️ Health"],
    summary="Check API health status",
)
async def health_check():
    """
    Returns the health status of the API and model.
    Use this to verify the service is running before sending requests.
    """
    return HealthResponse(
        status="healthy" if MODEL_LOADED else "unhealthy",
        model_loaded=MODEL_LOADED,
        model_name="DistilBERT (distilbert-base-uncased)",
        device=device_name,
        labels=["positive", "neutral", "negative"],
        timestamp=datetime.utcnow().isoformat(),
    )


# ---------- Single Text Analysis ----------
@app.post(
    "/api/sentiment/analyze",
    response_model=SentimentResponse,
    tags=["🔍 Sentiment Analysis"],
    summary="Analyze sentiment of a single text",
)
async def analyze_sentiment(request: SentimentRequest):
    """
    Analyze the sentiment of a **single text**.

    **Returns:** The predicted sentiment (positive / neutral / negative)
    along with confidence score and probability breakdown.

    **Use cases:**
    - When a user posts a reaction on an event
    - When a user sends a chat message
    - When checking an event description
    """
    try:
        return analyze_single_text(request.text)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


# ---------- Batch Analysis ----------
@app.post(
    "/api/sentiment/analyze-batch",
    response_model=BatchResponse,
    tags=["🔍 Sentiment Analysis"],
    summary="Analyze sentiment of multiple texts (batch)",
)
async def analyze_batch(request: BatchRequest):
    """
    Analyze sentiment for **multiple texts** at once (maximum 50).

    Returns individual results plus aggregate statistics
    (counts and percentages for each sentiment class).

    **Use cases:**
    - Analyze all reactions for a specific event
    - Process historical messages that haven't been analyzed
    - Generate sentiment dashboard data
    """
    try:
        results = [analyze_single_text(text) for text in request.texts]

        pos_count = sum(1 for r in results if r.sentiment == "positive")
        neu_count = sum(1 for r in results if r.sentiment == "neutral")
        neg_count = sum(1 for r in results if r.sentiment == "negative")
        total = len(results)

        return BatchResponse(
            results=results,
            total=total,
            positive_count=pos_count,
            neutral_count=neu_count,
            negative_count=neg_count,
            positive_percentage=round(pos_count / total * 100, 2) if total > 0 else 0,
            neutral_percentage=round(neu_count / total * 100, 2) if total > 0 else 0,
            negative_percentage=round(neg_count / total * 100, 2) if total > 0 else 0,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch analysis failed: {str(e)}")


# ---------- Event Sentiment Summary ----------
@app.post(
    "/api/sentiment/event-summary",
    tags=["📊 Event Analytics"],
    summary="Get sentiment summary for an event (from list of texts)",
)
async def event_sentiment_summary(request: BatchRequest):
    """
    Analyze multiple texts and return an **event-level sentiment summary**.

    This is designed for the event dashboard — pass all reactions/reviews
    for a specific event and get back a summary with:
    - Overall sentiment label
    - Average confidence
    - Breakdown percentages

    **Perfect for:** The event organizer dashboard.
    """
    try:
        results = [analyze_single_text(text) for text in request.texts]

        pos_count = sum(1 for r in results if r.sentiment == "positive")
        neu_count = sum(1 for r in results if r.sentiment == "neutral")
        neg_count = sum(1 for r in results if r.sentiment == "negative")
        total = len(results)

        avg_confidence = sum(r.confidence for r in results) / total if total > 0 else 0

        # Determine overall sentiment
        if pos_count >= neu_count and pos_count >= neg_count:
            overall = "mostly_positive"
        elif neg_count >= pos_count and neg_count >= neu_count:
            overall = "mostly_negative"
        else:
            overall = "mixed"

        return {
            "overall_sentiment": overall,
            "total_reviews": total,
            "average_confidence": round(avg_confidence, 4),
            "breakdown": {
                "positive": {"count": pos_count, "percentage": round(pos_count / total * 100, 2) if total else 0},
                "neutral": {"count": neu_count, "percentage": round(neu_count / total * 100, 2) if total else 0},
                "negative": {"count": neg_count, "percentage": round(neg_count / total * 100, 2) if total else 0},
            },
            "individual_results": [
                {"text": r.text[:100], "sentiment": r.sentiment, "confidence": r.confidence}
                for r in results
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Summary failed: {str(e)}")


# ╔══════════════════════════════════════════════════════════════╗
# ║                        RUN SERVER                            ║
# ╚══════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    print("\n🚀 Starting Sentiment Analysis API...")
    print("📖 Swagger UI: http://localhost:8000/docs")
    print("📖 ReDoc:      http://localhost:8000/redoc")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
