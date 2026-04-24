# Arabic Sentiment Analysis with MARBERT 🎭

Binary sentiment classifier for Arabic text (MSA + dialects), fine-tuned on the **HARD** (Hotel Arabic Reviews Dataset).

## ✅ Model Details

| Property | Value |
|---|---|
| **Base model** | [UBC-NLP/MARBERT](https://huggingface.co/UBC-NLP/MARBERT) |
| **Task** | Binary Sentiment Classification |
| **Classes** | `0` = Negative, `1` = Positive |
| **Max sequence length** | 128 tokens |
| **Dataset** | Elnagara/hard (~93K hotel reviews) |
| **Training samples** | 25,000 (12,500 positive + 12,500 negative, balanced) |

## 🧠 Why Only 2 Classes?

The model is trained on **positive** (4–5 ★) and **negative** (1–2 ★) reviews only.  
Neutral reviews (3 ★) are **excluded** from training.

This is intentional:
- The model learns strong, clear positive/negative patterns
- When given truly neutral text, it outputs **lower confidence scores** (e.g. 60–75%) instead of confidently guessing wrong
- Your application can use confidence thresholds to decide how to display borderline predictions

---

## 📂 Project Structure

```
Final Arabic Model/
├── arabic-sentiment-marbert.ipynb   ← Full training pipeline
├── README.md                        ← This file
├── requirements.txt                 ← Training dependencies
└── final_model/                     ← Created after training
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── special_tokens_map.json
    ├── vocab.txt
    └── label_map.json
```

---

## 🛠️ Training

### Step 1 — Open the notebook
Open `arabic-sentiment-marbert.ipynb` in any Jupyter-compatible environment with GPU access.

### Step 2 — Run all cells
The notebook handles everything:
1. Installs dependencies
2. Loads and cleans the HARD dataset
3. Samples 25,000 balanced examples
4. Trains MARBERT for 3 epochs (~20–35 min on a GPU)
5. Evaluates on a held-out test set
6. Saves the model to `./final_model/`
7. Creates `final_model.zip` for download

### Step 3 — Download & place locally
After training, download `final_model.zip`, extract it, and place the `final_model/` folder here:
```
Sentiment Analysis project/
  Final Arabic Model/
    final_model/      ← here
```

---

## ⚙️ Key Hyperparameters

| Parameter | Value | Reason |
|---|---|---|
| `MAX_LENGTH` | 128 | Reviews are short; 2× faster than 256 with same quality |
| `TOTAL_SAMPLES` | 25,000 | Enough for strong generalization, fast training |
| `EPOCHS` | 3 | Sweet spot for fine-tuning BERT-based models |
| `BATCH_SIZE` | 32 | Good GPU utilization |
| `GRAD_ACCUM` | 2 | Effective batch = 64 |
| `LEARNING_RATE` | 2e-5 | Standard for BERT fine-tuning |
| `LABEL_SMOOTHING` | 0.1 | Reduces overconfidence |
| `WEIGHT_DECAY` | 0.01 | Regularization |

---

## 🚀 Running Inference (after training)

### Option A — Unified Streamlit App
From the root `Sentiment Analysis project/` folder:
```bash
streamlit run app.py
```

### Option B — Unified FastAPI / Swagger UI
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
Then open `http://localhost:8000/docs`

### Option C — Direct Python
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch, torch.nn.functional as F

model_path = "./final_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

text = "الفندق ممتاز والخدمة رائعة جدا"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    probs = F.softmax(model(**inputs).logits, dim=-1)

id2label = model.config.id2label
pred_id  = probs.argmax().item()
print(f"{id2label[str(pred_id)].upper()}  ({probs[0, pred_id]:.2%})")
```

---

## 📊 Expected Performance

| Metric | Expected Range |
|---|---|
| Test Accuracy | 92–96% |
| Weighted F1 | 92–96% |
| Training Time | ~20–35 min (T4 GPU) |

---

## 🔗 Integration with the Ticket & Events Project

The Arabic model is used through the unified `api.py`:

```
POST /analyze
{ "text": "الفعالية كانت رائعة جدا", "language": "auto" }
→ { "prediction": { "label": "positive", "score": 0.955 }, "num_classes": 2, ... }

POST /analyze/arabic
{ "text": "لن أعود مرة أخرى" }
→ { "prediction": { "label": "negative", "score": 0.972 }, "num_classes": 2, ... }
```

The `num_classes` field tells the backend which model answered, so Arabic (2-class) and English (3-class) results are unambiguous.

---

*Events & Tickets Graduation Project*
