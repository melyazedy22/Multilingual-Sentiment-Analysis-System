"""
Unified Sentiment Analysis — FastAPI + Swagger UI
Supports both Arabic (MARBERT, 2-class) and English (DistilBERT, 3-class) models.

Run:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Swagger UI (Local):  http://localhost:8000/docs
Swagger UI (Live):   https://sentiment-api-tegy.azurewebsites.net/docs
"""

import os
import re
from typing import Optional, List
from enum import Enum

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARABIC_MODEL_PATH  = os.path.join(BASE_DIR, "Final Arabic Model", "final_model")
ENGLISH_MODEL_PATH = os.path.join(BASE_DIR, "Final English Model", "saved_model")

# ──────────────────────────────────────────────
# Arabic detection helper
# ──────────────────────────────────────────────
ARABIC_PATTERN = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+')

def is_arabic_text(text: str) -> bool:
    arabic_chars = len(ARABIC_PATTERN.findall(text))
    return arabic_chars > 0 and (arabic_chars / max(len(text.split()), 1)) > 0.3

# ──────────────────────────────────────────────
# Model holders
# ──────────────────────────────────────────────
class SentimentModel:
    """Wrapper for a sentiment model + tokenizer."""
    def __init__(self, model_path: str, model_name: str):
        self.model_name = model_name
        self.available = os.path.exists(model_path)
        self.model = None
        self.tokenizer = None
        self.id2label = {}
        self.num_labels = 0
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.available:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
                self.model.eval()
                self.model.to(self.device)
                self.id2label = self.model.config.id2label
                self.num_labels = self.model.config.num_labels
            except Exception as e:
                self.available = False
                print(f"[WARN] Could not load {model_name}: {e}")

    def predict(self, text: str) -> list[dict]:
        if not self.available:
            raise RuntimeError(f"{self.model_name} model is not loaded.")
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True,
            padding=True, max_length=256,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = F.softmax(logits, dim=-1).squeeze().cpu().tolist()
        if not isinstance(probs, list):
            probs = [probs]
        results = []
        for idx, prob in enumerate(probs):
            label = self.id2label.get(str(idx), self.id2label.get(idx, f"class_{idx}"))
            results.append({"label": label, "score": round(prob, 4)})
        results.sort(key=lambda x: x["score"], reverse=True)
        return results


# ──────────────────────────────────────────────
# Load models at startup
# ──────────────────────────────────────────────
arabic_model  = SentimentModel(ARABIC_MODEL_PATH,  "Arabic-MARBERT")
english_model = SentimentModel(ENGLISH_MODEL_PATH, "English-DistilBERT")

# ──────────────────────────────────────────────
# Pydantic schemas
# ──────────────────────────────────────────────
class LanguageEnum(str, Enum):
    arabic  = "arabic"
    english = "english"
    auto    = "auto"

class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000,
                      description="Text to analyze (Arabic or English)")
    language: LanguageEnum = Field(
        default=LanguageEnum.auto,
        description="Language of the text. Use 'auto' to auto-detect."
    )

    class Config:
        json_schema_extra = {
            "examples": [
                {
                    "text": "This event was amazing! Great speakers and perfect venue.",
                    "language": "auto"
                },
                {
                    "text": "هذا الحدث كان رائعاً جداً! أنصح الجميع بالحضور",
                    "language": "auto"
                },
                {
                    "text": "Terrible event, waste of money. Never again.",
                    "language": "english"
                }
            ]
        }

class ClassScore(BaseModel):
    label: str = Field(..., description="Class label (e.g. positive, negative, neutral)")
    score: float = Field(..., ge=0.0, le=1.0, description="Probability score for this class")

class SentimentResponse(BaseModel):
    text: str
    language: str = Field(..., description="Detected / chosen language")
    model: str   = Field(..., description="Model used for inference")
    num_classes: int = Field(..., description="Number of output classes for this model")
    prediction: ClassScore = Field(..., description="Top prediction")
    all_scores: List[ClassScore] = Field(..., description="Scores for every class, sorted by score descending")


class BatchRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=50,
                             description="List of texts to analyze (max 50 at once)")

    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "The concert was absolutely fantastic!",
                    "Terrible experience, never coming back.",
                    "The event was okay, nothing special.",
                    "هذا الحدث كان رائعاً جداً!",
                    "تجربة سيئة جداً لن أعود مرة أخرى"
                ]
            }
        }


class BatchSentimentResponse(BaseModel):
    results: List[SentimentResponse] = Field(..., description="Individual analysis for each text")
    total: int = Field(..., description="Total number of texts analyzed")
    positive_count: int = Field(..., description="Number of positive results")
    neutral_count: int = Field(..., description="Number of neutral results")
    negative_count: int = Field(..., description="Number of negative results")
    positive_percentage: float = Field(..., description="Percentage of positive results")
    neutral_percentage: float = Field(..., description="Percentage of neutral results")
    negative_percentage: float = Field(..., description="Percentage of negative results")


class ModelStatusResponse(BaseModel):
    model: str
    language: str
    available: bool
    num_classes: int
    classes: list[str]

class HealthResponse(BaseModel):
    status: str
    arabic_model: bool
    english_model: bool

# ──────────────────────────────────────────────
# FastAPI app
# ──────────────────────────────────────────────
app = FastAPI(
    title="Sentiment Analysis API — Arabic & English",
    description=(
        "Unified sentiment analysis API supporting:\n\n"
        "- **Arabic** — MARBERT model → 2 classes (Positive / Negative)\n"
        "- **English** — DistilBERT model → 3 classes (Positive / Neutral / Negative)\n\n"
        "Each model has its own class set. The API auto-detects the language "
        "or you can specify it explicitly.\n\n"
        "**Features:**\n"
        "- Single text analysis (auto-detect or force language)\n"
        "- Batch analysis (up to 50 texts)\n"
        "- Event sentiment summary with breakdown\n\n"
        "**Events & Tickets Graduation Project**"
    ),
    version="1.1.0",
)

# CORS — allow all origins (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────
@app.get("/", tags=["General"])
def root():
    return {
        "message": "Sentiment Analysis API — Arabic & English",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"],
         summary="Health check — see which models are loaded")
def health():
    return HealthResponse(
        status="ok",
        arabic_model=arabic_model.available,
        english_model=english_model.available,
    )


@app.get("/models", response_model=list[ModelStatusResponse], tags=["General"],
         summary="List available models and their class info")
def list_models():
    models_info = []
    for m, lang in [(arabic_model, "Arabic"), (english_model, "English")]:
        classes = list(m.id2label.values()) if m.available else []
        models_info.append(ModelStatusResponse(
            model=m.model_name,
            language=lang,
            available=m.available,
            num_classes=m.num_labels,
            classes=classes,
        ))
    return models_info


@app.post("/analyze", response_model=SentimentResponse,
          tags=["Sentiment Analysis"],
          summary="Analyze sentiment of a text",
          description=(
              "Send any text (Arabic or English) and get sentiment predictions.\n\n"
              "- Set `language` to `auto` for automatic language detection\n"
              "- Set `language` to `arabic` to force Arabic model (2 classes)\n"
              "- Set `language` to `english` to force English model (3 classes)\n\n"
              "The response always includes the full probability distribution over all classes."
          ))
def analyze(request: SentimentRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    # Determine language
    if request.language == LanguageEnum.auto:
        lang = "arabic" if is_arabic_text(text) else "english"
    else:
        lang = request.language.value

    # Pick model
    if lang == "arabic":
        mdl = arabic_model
    else:
        mdl = english_model

    if not mdl.available:
        raise HTTPException(
            status_code=503,
            detail=f"{mdl.model_name} model is not available. "
                   f"Make sure the model files exist at the expected path."
        )

    try:
        scores = mdl.predict(text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    top = scores[0]
    return SentimentResponse(
        text=text,
        language=lang.capitalize(),
        model=mdl.model_name,
        num_classes=mdl.num_labels,
        prediction=ClassScore(label=top["label"], score=top["score"]),
        all_scores=[ClassScore(label=s["label"], score=s["score"]) for s in scores],
    )


@app.post("/analyze/arabic", response_model=SentimentResponse,
          tags=["Sentiment Analysis"],
          summary="Analyze Arabic text sentiment (2 classes: Positive / Negative)")
def analyze_arabic(request: SentimentRequest):
    request.language = LanguageEnum.arabic
    return analyze(request)


@app.post("/analyze/english", response_model=SentimentResponse,
          tags=["Sentiment Analysis"],
          summary="Analyze English text sentiment (3 classes: Positive / Neutral / Negative)")
def analyze_english(request: SentimentRequest):
    request.language = LanguageEnum.english
    return analyze(request)


@app.post("/analyze/batch", response_model=BatchSentimentResponse,
          tags=["Sentiment Analysis"],
          summary="Analyze multiple texts at once (max 50)")
def analyze_batch(request: BatchRequest):
    """
    Analyze up to **50 texts** in one request. Supports mixed languages
    (Arabic + English in the same batch).

    Returns individual results for each text plus **aggregate statistics**
    (counts and percentages for each sentiment class).

    **Use cases:**
    - Analyze all reactions/reviews for a specific event
    - Process historical messages that haven't been analyzed
    - Generate sentiment dashboard data
    """
    results = []
    for text in request.texts:
        req = SentimentRequest(text=text, language=LanguageEnum.auto)
        results.append(analyze(req))

    pos = sum(1 for r in results if r.prediction.label == "positive")
    neu = sum(1 for r in results if r.prediction.label == "neutral")
    neg = sum(1 for r in results if r.prediction.label == "negative")
    total = len(results)

    return BatchSentimentResponse(
        results=results,
        total=total,
        positive_count=pos,
        neutral_count=neu,
        negative_count=neg,
        positive_percentage=round(pos / total * 100, 2) if total else 0,
        neutral_percentage=round(neu / total * 100, 2) if total else 0,
        negative_percentage=round(neg / total * 100, 2) if total else 0,
    )


@app.post("/analyze/event-summary",
          tags=["📊 Event Analytics"],
          summary="Get overall sentiment summary for an event's reviews")
def event_sentiment_summary(request: BatchRequest):
    """
    Pass all reviews/reactions for a specific event and get back an
    **event-level sentiment summary** with:

    - Overall sentiment label (mostly_positive / mostly_negative / mixed)
    - Average confidence score
    - Breakdown by sentiment class (count + percentage)
    - Individual results (truncated to 100 chars)

    **Perfect for:** Event organizer dashboard (Vibe Check).
    """
    results = []
    for text in request.texts:
        req = SentimentRequest(text=text, language=LanguageEnum.auto)
        results.append(analyze(req))

    pos = sum(1 for r in results if r.prediction.label == "positive")
    neu = sum(1 for r in results if r.prediction.label == "neutral")
    neg = sum(1 for r in results if r.prediction.label == "negative")
    total = len(results)
    avg_conf = sum(r.prediction.score for r in results) / total if total else 0

    if pos >= neu and pos >= neg:
        overall = "mostly_positive"
    elif neg >= pos and neg >= neu:
        overall = "mostly_negative"
    else:
        overall = "mixed"

    return {
        "overall_sentiment": overall,
        "total_reviews": total,
        "average_confidence": round(avg_conf, 4),
        "breakdown": {
            "positive": {
                "count": pos,
                "percentage": round(pos / total * 100, 2) if total else 0,
            },
            "neutral": {
                "count": neu,
                "percentage": round(neu / total * 100, 2) if total else 0,
            },
            "negative": {
                "count": neg,
                "percentage": round(neg / total * 100, 2) if total else 0,
            },
        },
        "individual_results": [
            {
                "text": r.text[:100],
                "sentiment": r.prediction.label,
                "confidence": r.prediction.score,
                "language": r.language,
            }
            for r in results
        ],
    }
