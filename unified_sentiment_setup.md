# Unified Sentiment Analysis — Summary

## ✅ Answer: Yes, Different Classes Work Together

Both models can absolutely work in the **same app** even though they have **different numbers of classes**:

| | Arabic Model | English Model |
|---|---|---|
| **Base** | MARBERT | DistilBERT |
| **Classes** | **2** (Positive, Negative) | **3** (Positive, Neutral, Negative) |
| **Model Path** | `Final Arabic Model/final_model/` | `Final English Model/saved_model/` |

Each model is **completely independent** — it has its own tokenizer, weights, and [config.json](file:///e:/University/Graduation%20Project/AI/Sentiment%20Analysis%20project/Final%20English%20Model/saved_model/config.json) with its own label mapping. The app simply routes text to the correct model and returns that model's predictions.

> [!IMPORTANT]
> The English model was **NOT modified** in any way. All original files remain exactly as they were.

---

## 📁 Files Created

All files are in `e:\University\Graduation Project\AI\Sentiment Analysis project\`:

| File | Purpose |
|---|---|
| [app.py](file:///e:/University/Graduation%20Project/AI/Sentiment%20Analysis%20project/app.py) | **Streamlit app** — beautiful UI, auto-detection, both models |
| [api.py](file:///e:/University/Graduation%20Project/AI/Sentiment%20Analysis%20project/api.py) | **FastAPI / Swagger UI** — REST API, both models |
| [requirements.txt](file:///e:/University/Graduation%20Project/AI/Sentiment%20Analysis%20project/requirements.txt) | All dependencies |
| [README.md](file:///e:/University/Graduation%20Project/AI/Sentiment%20Analysis%20project/README.md) | Full documentation |

---

## 🚀 How to Run

### Streamlit (Interactive UI)
```bash
cd "e:\University\Graduation Project\AI\Sentiment Analysis project"
pip install -r requirements.txt
streamlit run app.py
```
Opens at **http://localhost:8501**

### FastAPI (Swagger UI)
```bash
cd "e:\University\Graduation Project\AI\Sentiment Analysis project"
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
Swagger (Local): **http://localhost:8000/docs**
Swagger (Live): **[https://sentiment-api-tegy.azurewebsites.net/docs](https://sentiment-api-tegy.azurewebsites.net/docs)**

---

## 🔌 API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Which models are loaded |
| `GET` | `/models` | List models + their class info |
| `POST` | `/analyze` | Auto-detect language, analyze |
| `POST` | `/analyze/arabic` | Force Arabic (2-class) |
| `POST` | `/analyze/english` | Force English (3-class) |

---

## 🏗️ Features

### Streamlit App
- 🌐 **Auto-detects Arabic vs English** (or manual selection)
- 📊 Shows **all class probabilities** with visual bars
- 📜 Keeps **analysis history** in session
- 🎨 Premium dark UI with glassmorphism

### FastAPI
- 📋 **Swagger UI** with full documentation
- 🔍 **3 analysis endpoints** (auto, arabic-only, english-only)
- 📊 Every response includes `num_classes` and `all_scores`
- 🌐 **CORS enabled** for frontend integration

---

## ⚠️ Prerequisites

- **English model**: Already trained and saved ✅
- **Arabic model**: Must be trained first using the notebook, then place `final_model/` in `Final Arabic Model/`
  - The apps gracefully handle missing models and show a warning
