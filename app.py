"""
Unified Sentiment Analysis — Streamlit App
Supports both Arabic (MARBERT, 2-class) and English (DistilBERT, 3-class) models.
"""

import streamlit as st
import os
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
import time
import re

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analysis — Arabic & English",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    .main-header {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        font-size: 2.8rem;
        background: linear-gradient(to right, #60a5fa, #a855f7, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
    }
    .stTextArea textarea {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        color: #f8fafc !important;
        border-radius: 12px !important;
        padding: 15px !important;
        font-size: 1.1rem !important;
        transition: all 0.3s ease;
    }
    .stTextArea textarea:focus {
        border-color: #60a5fa !important;
        box-shadow: 0 0 0 2px rgba(96, 165, 250, 0.2) !important;
    }
    .result-card {
        background: rgba(30, 41, 59, 0.8);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 28px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
        margin-top: 20px;
    }
    .badge-positive {
        background-color: #065f46; color: #34d399;
        padding: 5px 14px; border-radius: 9999px;
        font-weight: 600; font-size: 0.9rem;
    }
    .badge-negative {
        background-color: #7f1d1d; color: #f87171;
        padding: 5px 14px; border-radius: 9999px;
        font-weight: 600; font-size: 0.9rem;
    }
    .badge-neutral {
        background-color: #4338ca; color: #a5b4fc;
        padding: 5px 14px; border-radius: 9999px;
        font-weight: 600; font-size: 0.9rem;
    }
    .prob-bar {
        background: #1e293b; border-radius: 8px; padding: 8px 14px;
        margin: 4px 0; border: 1px solid #334155;
    }
    .lang-badge-ar {
        background: linear-gradient(135deg, #065f46, #0d9488);
        color: white; padding: 4px 12px; border-radius: 8px;
        font-weight: 600; font-size: 0.85rem;
    }
    .lang-badge-en {
        background: linear-gradient(135deg, #1e40af, #3b82f6);
        color: white; padding: 4px 12px; border-radius: 8px;
        font-weight: 600; font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Paths (relative to this file)
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARABIC_MODEL_PATH  = os.path.join(BASE_DIR, "Final Arabic Model", "final_model")
ENGLISH_MODEL_PATH = os.path.join(BASE_DIR, "Final English Model", "saved_model")

# ──────────────────────────────────────────────
# Helper — detect Arabic text
# ──────────────────────────────────────────────
ARABIC_PATTERN = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+')

def is_arabic(text: str) -> bool:
    """Return True if the majority of word-characters are Arabic."""
    arabic_chars = len(ARABIC_PATTERN.findall(text))
    return arabic_chars > 0 and (arabic_chars / max(len(text.split()), 1)) > 0.3

# ──────────────────────────────────────────────
# Model loaders (cached so they load only once)
# ──────────────────────────────────────────────
@st.cache_resource
def load_arabic_model():
    """Load Arabic MARBERT sentiment model (2 classes: negative, positive)."""
    if not os.path.exists(ARABIC_MODEL_PATH):
        return None, None, None
    try:
        tokenizer = AutoTokenizer.from_pretrained(ARABIC_MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(ARABIC_MODEL_PATH)
        model.eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        id2label = model.config.id2label
        return model, tokenizer, id2label
    except Exception as e:
        st.error(f"❌ Error loading Arabic model: {e}")
        return None, None, None


@st.cache_resource
def load_english_model():
    """Load English DistilBERT sentiment model (3 classes: negative, neutral, positive)."""
    if not os.path.exists(ENGLISH_MODEL_PATH):
        return None, None, None
    try:
        tokenizer = AutoTokenizer.from_pretrained(ENGLISH_MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(ENGLISH_MODEL_PATH)
        model.eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        id2label = model.config.id2label
        return model, tokenizer, id2label
    except Exception as e:
        st.error(f"❌ Error loading English model: {e}")
        return None, None, None


def predict(text: str, model, tokenizer, id2label):
    """Run inference, return list of {label, score} sorted by score desc."""
    device = next(model.parameters()).device
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       padding=True, max_length=256)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = F.softmax(logits, dim=-1).squeeze().cpu().tolist()
    if not isinstance(probs, list):
        probs = [probs]
    results = []
    for idx, prob in enumerate(probs):
        results.append({
            "label": id2label[str(idx)] if str(idx) in id2label else id2label.get(idx, f"class_{idx}"),
            "score": round(prob, 4),
        })
    results.sort(key=lambda x: x["score"], reverse=True)
    return results

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎭 Sentiment AI")
    st.markdown("---")

    st.markdown("### 🔧 Settings")
    language_mode = st.radio(
        "Language mode",
        ["Auto-detect", "Arabic (العربية)", "English"],
        index=0,
        help="Auto-detect guesses the language from the input text."
    )
    st.markdown("---")

    st.markdown("### 📋 Model Info")
    st.markdown("""
    | | Arabic | English |
    |---|---|---|
    | **Base** | MARBERT | DistilBERT |
    | **Classes** | 2 (Pos / Neg) | 3 (Pos / Neu / Neg) |
    """)
    st.markdown("---")

    # Arabic model status
    ar_model, ar_tok, ar_labels = load_arabic_model()
    en_model, en_tok, en_labels = load_english_model()

    if ar_model is not None:
        st.success("✅ Arabic model loaded")
    else:
        st.warning("⚠️ Arabic model not found — train it first")

    if en_model is not None:
        st.success("✅ English model loaded")
    else:
        st.warning("⚠️ English model not found")

    st.markdown("---")
    if "history" not in st.session_state:
        st.session_state.history = []

    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ──────────────────────────────────────────────
# Main UI
# ──────────────────────────────────────────────
st.markdown('<h1 class="main-header">Sentiment Analysis 🎭</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Bilingual sentiment classification — Arabic (MARBERT) &amp; English (DistilBERT)</p>', unsafe_allow_html=True)

text_input = st.text_area(
    "Enter text to analyze",
    placeholder="Type or paste Arabic or English text here…",
    height=150,
)

col_btn, _, _ = st.columns([1, 1, 1])
with col_btn:
    analyze_btn = st.button("✨ Analyze Sentiment", use_container_width=True, type="primary")

# ──────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────
if analyze_btn:
    if not text_input or not text_input.strip():
        st.warning("⚠️ Please enter some text first!")
    else:
        # Resolve language
        if language_mode == "Auto-detect":
            detected_ar = is_arabic(text_input)
            lang = "ar" if detected_ar else "en"
        elif "Arabic" in language_mode:
            lang = "ar"
        else:
            lang = "en"

        # Pick model
        if lang == "ar":
            model, tokenizer, id2label = ar_model, ar_tok, ar_labels
            lang_label = "Arabic"
            lang_badge = "lang-badge-ar"
            model_name = "MARBERT"
        else:
            model, tokenizer, id2label = en_model, en_tok, en_labels
            lang_label = "English"
            lang_badge = "lang-badge-en"
            model_name = "DistilBERT"

        if model is None:
            st.error(f"❌ {lang_label} model is not available. Please make sure the model files exist.")
        else:
            with st.spinner(f"🧠 Analyzing with {model_name}…"):
                results = predict(text_input, model, tokenizer, id2label)

            top = results[0]

            # Save history
            st.session_state.history.insert(0, {
                "text": text_input[:60] + ("…" if len(text_input) > 60 else ""),
                "language": lang_label,
                "label": top["label"],
                "score": f"{top['score']:.2%}",
            })

            # ── Result card ──
            st.markdown('<div class="result-card">', unsafe_allow_html=True)

            # Language badge + overall result
            emoji_map = {"positive": "🟢", "negative": "🔴", "neutral": "🟡"}
            emoji = emoji_map.get(top["label"], "⚪")
            badge_cls = f"badge-{top['label']}"

            rc1, rc2 = st.columns([2, 1])
            with rc1:
                st.markdown(
                    f'<span class="{lang_badge}">{lang_label} • {model_name}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"### {emoji} {top['label'].upper()}")
                st.markdown(
                    f'<span class="{badge_cls}">{top["label"].capitalize()} — {top["score"]:.2%}</span>',
                    unsafe_allow_html=True,
                )
            with rc2:
                st.metric("Confidence", f"{top['score']:.2%}")

            st.progress(top["score"], text="Model Confidence")

            # All class probabilities
            st.markdown("#### Class Probabilities")
            for r in results:
                pct = r["score"] * 100
                color = {"positive": "#34d399", "negative": "#f87171", "neutral": "#a5b4fc"}.get(r["label"], "#94a3b8")
                st.markdown(
                    f'<div class="prob-bar">'
                    f'<strong>{r["label"].capitalize()}</strong>: {r["score"]:.2%}'
                    f'<div style="background:{color}; height:6px; width:{pct}%; border-radius:4px; margin-top:4px;"></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown('</div>', unsafe_allow_html=True)

            if top["label"] == "positive":
                st.balloons()

# ──────────────────────────────────────────────
# History
# ──────────────────────────────────────────────
if st.session_state.get("history"):
    st.markdown("---")
    st.subheader("📜 Recent Analyses")
    df = pd.DataFrame(st.session_state.history)
    st.table(df)

# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; margin-top:60px; opacity:0.45; font-size:0.8rem;">
    Powered by Hugging Face Transformers &amp; Streamlit — Events &amp; Tickets Graduation Project
</div>
""", unsafe_allow_html=True)
