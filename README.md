# Sentiment Analysis — Arabic & English 🎭

Unified sentiment analysis system combining **two independent models** that serve predictions through a single interface. The models have **different numbers of classes** and that is fully supported.

## ✅ Models at a Glance

| Feature | Arabic Model | English Model |
|---|---|---|
| **Base model** | [UBC-NLP/MARBERT](https://huggingface.co/UBC-NLP/MARBERT) | [distilbert-base-uncased](https://huggingface.co/distilbert-base-uncased) |
| **Classes** | **2** — Positive / Negative | **3** — Positive / Neutral / Negative |
| **Dataset** | Elnagara/hard (Hotel Arabic Reviews) | Sp1786/multiclass-sentiment-analysis-dataset |
| **Saved to** | `Final Arabic Model/final_model/` | `Final English Model/saved_model/` |

> **Different class counts are fully supported.** Each model is loaded independently with its own tokenizer, weights, and label mapping. The application routes text to the correct model and returns results using that model's classes.


---

## 🌐 Live Deployment

The API is live and publicly accessible on Azure:
- **Interactive Swagger UI:** [https://sentiment-api-tegy.azurewebsites.net/docs](https://sentiment-api-tegy.azurewebsites.net/docs)
- **Base URL:** `https://sentiment-api-tegy.azurewebsites.net`

---


## 📂 Project Structure

```
Sentiment Analysis project/
├── app.py                      # Streamlit UI (both models)
├── api.py                      # FastAPI / Swagger UI (both models)
├── requirements.txt            # All dependencies
├── README.md                   # This file
├── Final Arabic Model/
│   ├── arabic-sentiment-marbert.ipynb   # Training notebook
│   └── final_model/                     # Saved model (after training)
└── Final English Model/
    ├── English-Sentiment-DistilBERT-EndtoEnd.ipynb  # Training notebook
    ├── saved_model/                                 # Saved model (already trained)
    ├── app.py                                       # Original standalone Streamlit app
    ├── sentiment_api.py                             # Original standalone API
    └── requirements.txt                             # Original requirements
```

---

## 🛠️ Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Make sure models exist

- **English model**: Already trained — files are in `Final English Model/saved_model/`.
- **Arabic model**: Train using the notebook `Final Arabic Model/arabic-sentiment-marbert.ipynb` (e.g. on Kaggle with GPU), then download the `final_model/` folder and place it inside `Final Arabic Model/`.

---

## 🚀 Running the Apps

### Streamlit App (Interactive UI)

```bash
streamlit run app.py
```

- Opens in browser at `http://localhost:8501`
- **Auto-detects language** or lets you choose manually
- Shows prediction + all class probabilities
- Keeps analysis history in the session

### FastAPI / Swagger UI (REST API)

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

- Swagger UI (Local): `http://localhost:8000/docs`
- Swagger UI (Live): [https://sentiment-api-tegy.azurewebsites.net/docs](https://sentiment-api-tegy.azurewebsites.net/docs)
- ReDoc: `http://localhost:8000/redoc`

#### API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Welcome message |
| `GET` | `/health` | Health check — shows which models are loaded |
| `GET` | `/models` | List models with their classes and status |
| `POST` | `/analyze` | Analyze text (auto-detect or specify language) |
| `POST` | `/analyze/arabic` | Force Arabic model (2-class) |
| `POST` | `/analyze/english` | Force English model (3-class) |

#### Example Request

```json
POST /analyze
{
    "text": "The event was amazing and well organized!",
    "language": "auto"
}
```

#### Example Response

```json
{
    "text": "The event was amazing and well organized!",
    "language": "English",
    "model": "English-DistilBERT",
    "num_classes": 3,
    "prediction": {
        "label": "positive",
        "score": 0.9876
    },
    "all_scores": [
        {"label": "positive", "score": 0.9876},
        {"label": "neutral",  "score": 0.0098},
        {"label": "negative", "score": 0.0026}
    ]
}
```

#### Example Arabic Request

```json
POST /analyze/arabic
{
    "text": "الفندق ممتاز والخدمة رائعة جدا"
}
```

#### Example Arabic Response

```json
{
    "text": "الفندق ممتاز والخدمة رائعة جدا",
    "language": "Arabic",
    "model": "Arabic-MARBERT",
    "num_classes": 2,
    "prediction": {
        "label": "positive",
        "score": 0.9571
    },
    "all_scores": [
        {"label": "positive", "score": 0.9571},
        {"label": "negative", "score": 0.0429}
    ]
}
```

---

## 🔗 Integration with Backend (C# / ASP.NET)

Your backend can call the API like this:

```csharp
using var client = new HttpClient();
client.BaseAddress = new Uri("http://localhost:8000");

var payload = new {
    text = "Great event, really enjoyed it!",
    language = "auto"
};

var json = JsonSerializer.Serialize(payload);
var content = new StringContent(json, Encoding.UTF8, "application/json");

var response = await client.PostAsync("/analyze", content);
var result = await response.Content.ReadAsStringAsync();
// Parse result JSON — it includes: language, model, num_classes, prediction, all_scores
```

The API always tells you:
- Which **language** was detected/used
- Which **model** ran the inference
- How many **classes** the model has
- The full **probability distribution** over all classes

This lets the backend handle both 2-class and 3-class results correctly.

---

## 📊 How Different Classes Work Together

The two models are **completely independent**:

1. **Arabic model** outputs: `{"negative": 0.04, "positive": 0.96}` — always sums to 1.0 over 2 classes
2. **English model** outputs: `{"negative": 0.01, "neutral": 0.02, "positive": 0.97}` — always sums to 1.0 over 3 classes

The backend simply reads the `num_classes` and `all_scores` fields to know how to interpret the result. There is **no conflict** because each model has its own weights and label mapping.

---

*Events & Tickets Graduation Project*
"# Multilingual-Sentiment-Analysis-System" 
