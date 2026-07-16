# app.py
import streamlit as st
import pickle
import json
import os
import sys

# Connect app.py to the 'src' folder to use the clean_text function
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from preprocess import clean_text

# ─────────────────────────────────────────────────────────────────────────
# 1. Page setup
# ─────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentix — Sentiment Signal Analyzer",
    page_icon="◈",
    layout="centered"
)

# ─────────────────────────────────────────────────────────────────────────
# 2. Design tokens + global styling
#    Identity: sentiment as a measured signal, read off a calibrated
#    instrument rather than a generic "AI card" UI.
# ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg: #10131A;
    --panel: #171B24;
    --panel-2: #1D2230;
    --border: #2A3142;
    --text: #E9ECF2;
    --text-dim: #8B93A7;
    --accent: #4FD1C5;
    --positive: #4ADE80;
    --negative: #F87171;
    --neutral: #FBBF24;
    --font-display: 'Space Grotesk', sans-serif;
    --font-body: 'Inter', sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

.stApp { background: var(--bg); color: var(--text); font-family: var(--font-body); }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
    background: var(--panel);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text); }

.sx-eyebrow {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    color: var(--accent);
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}
.sx-sidebar-title {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 1.25rem;
    letter-spacing: 0.02em;
}
.sx-sidebar-sub {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--text-dim);
    letter-spacing: 0.08em;
    margin-top: -2px;
}
.sx-divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1.1rem 0;
}
.sx-spec-row {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--text-dim);
    padding: 0.32rem 0;
    border-bottom: 1px dashed var(--border);
}
.sx-spec-row span:last-child { color: var(--text); }

.sx-gauge-label {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    color: var(--text-dim);
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.sx-gauge-value {
    font-family: var(--font-mono);
    font-size: 2.1rem;
    font-weight: 600;
    color: var(--accent);
    line-height: 1.15;
}
.sx-gauge-caption {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    color: var(--text-dim);
}

/* ---- Main header ---- */
.sx-header-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    margin-bottom: 0.1rem;
}
.sx-title {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 2.3rem;
    letter-spacing: 0.01em;
    margin: 0;
}
.sx-tagline {
    font-family: var(--font-mono);
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    color: var(--text-dim);
    text-transform: uppercase;
    margin-top: -0.3rem;
    margin-bottom: 1.4rem;
}
.sx-status {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    border: 1px solid var(--border);
    white-space: nowrap;
}
.sx-status.online { color: var(--positive); border-color: rgba(74,222,128,0.35); }
.sx-status.offline { color: var(--negative); border-color: rgba(248,113,113,0.35); }

hr.sx-rule { border: none; border-top: 1px solid var(--border); margin: 1.4rem 0; }

.sx-section-eyebrow {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    color: var(--accent);
    text-transform: uppercase;
    margin-bottom: 0.15rem;
}
.sx-section-title {
    font-family: var(--font-display);
    font-weight: 600;
    font-size: 1.05rem;
    color: var(--text);
    margin-bottom: 0.7rem;
}

/* ---- Text area ---- */
[data-testid="stTextArea"] textarea {
    background: var(--panel) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-family: var(--font-body) !important;
}
[data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 1px var(--accent) !important;
}
[data-testid="stTextArea"] label { color: var(--text-dim) !important; font-family: var(--font-mono); font-size: 0.8rem; }

/* ---- Buttons ---- */
[data-testid="stButton"] button {
    font-family: var(--font-mono) !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.04em;
    border-radius: 8px !important;
    border: 1px solid var(--border) !important;
    transition: all 0.15s ease;
}
[data-testid="stButton"] button[kind="primary"] {
    background: var(--accent) !important;
    color: #0A0C10 !important;
    border: 1px solid var(--accent) !important;
    font-weight: 600 !important;
}
[data-testid="stButton"] button[kind="primary"]:hover { filter: brightness(1.08); }
[data-testid="stButton"] button[kind="secondary"] {
    background: transparent !important;
    color: var(--text-dim) !important;
}
[data-testid="stButton"] button[kind="secondary"]:hover {
    color: var(--text) !important;
    border-color: var(--text-dim) !important;
}

/* ---- Result card ---- */
.sx-result-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.4rem 1.5rem;
    margin-top: 0.4rem;
}
.sx-result-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.sx-result-label {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 1.3rem;
    letter-spacing: 0.01em;
}
.sx-result-conf {
    font-family: var(--font-mono);
    font-size: 0.85rem;
    color: var(--text-dim);
}

/* ---- Meter ---- */
.sx-meter-wrap { margin-top: 1.1rem; }
.sx-meter-track {
    position: relative;
    height: 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--negative) 0%, var(--neutral) 50%, var(--positive) 100%);
    opacity: 0.85;
}
.sx-meter-marker {
    position: absolute;
    top: -6px;
    width: 3px;
    height: 20px;
    background: var(--text);
    border-radius: 2px;
    box-shadow: 0 0 8px rgba(233,236,242,0.7);
    transform: translateX(-50%);
}
.sx-meter-scale {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: var(--text-dim);
    letter-spacing: 0.06em;
    margin-top: 0.5rem;
}

/* ---- Readout row ---- */
.sx-readout-row {
    display: flex;
    gap: 0.6rem;
    margin-top: 1.1rem;
}
.sx-readout {
    flex: 1;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.55rem 0.7rem;
    text-align: center;
}
.sx-readout-label {
    font-family: var(--font-mono);
    font-size: 0.62rem;
    letter-spacing: 0.1em;
    color: var(--text-dim);
}
.sx-readout-value {
    font-family: var(--font-mono);
    font-size: 1rem;
    font-weight: 600;
    margin-top: 0.15rem;
}

/* ---- Empty / idle state ---- */
.sx-idle {
    font-family: var(--font-mono);
    font-size: 0.82rem;
    color: var(--text-dim);
    border: 1px dashed var(--border);
    border-radius: 10px;
    padding: 1rem 1.1rem;
    margin-top: 0.4rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────
# 3. State management
# ─────────────────────────────────────────────────────────────────────────
if 'text_value' not in st.session_state:
    st.session_state.text_value = ""
if 'last_result' not in st.session_state:
    st.session_state.last_result = None

# ─────────────────────────────────────────────────────────────────────────
# 4. Cached model loader
# ─────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    vectorizer_path = os.path.join(base_dir, 'models', 'tfidf_vectorizer.pkl')
    model_path = os.path.join(base_dir, 'models', 'best_model.pkl')

    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return vectorizer, model

@st.cache_resource
def load_training_metadata():
    """
    Reads real accuracy instead of a hardcoded number — and always prefers
    whichever report is freshest, train.py's or evaluate.py's, so the
    sidebar can't silently go stale relative to the other.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_meta_path = os.path.join(base_dir, 'models', 'training_metadata.json')
    eval_meta_path = os.path.join(base_dir, 'reports', 'model_performance.json')

    candidates = []
    if os.path.exists(train_meta_path):
        candidates.append((os.path.getmtime(train_meta_path), 'train.py', train_meta_path))
    if os.path.exists(eval_meta_path):
        candidates.append((os.path.getmtime(eval_meta_path), 'evaluate.py', eval_meta_path))

    if not candidates:
        return None

    _, source, path = max(candidates, key=lambda c: c[0])
    with open(path, 'r') as f:
        data = json.load(f)

    if source == 'train.py':
        return {
            'accuracy': data.get('test_accuracy'),
            'n_test_samples': data.get('n_test_samples'),
            'model_name': data.get('chosen_model'),
            'source': source,
        }
    return {
        'accuracy': data.get('accuracy'),
        'n_test_samples': data.get('n_test_samples'),
        'model_name': None,
        'source': source,
    }

try:
    vectorizer, model = load_models()
    model_loaded = True
except Exception:
    model_loaded = False

# ─────────────────────────────────────────────────────────────────────────
# 5. Sidebar — instrument spec sheet
# ─────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sx-sidebar-title">◈ SENTIX</div>', unsafe_allow_html=True)
    st.markdown('<div class="sx-sidebar-sub">SIGNAL ENGINE // v1.0.0</div>', unsafe_allow_html=True)
    st.markdown('<hr class="sx-divider">', unsafe_allow_html=True)

    metadata = load_training_metadata()
    if metadata and metadata.get('accuracy') is not None:
        accuracy_display = f"{metadata['accuracy'] * 100:.2f}%"
        n_test = metadata.get('n_test_samples')
        accuracy_caption = f"held-out split · {n_test} samples" if n_test else "held-out test split"
        accuracy_caption += f" · via {metadata['source']}"
        model_name = (metadata.get('model_name') or "Logistic Regression").replace('_', ' ').title()
    else:
        accuracy_display = "N/A"
        accuracy_caption = "run train.py or evaluate.py to generate accuracy metrics"
        model_name = "Logistic Regression"

    st.markdown('<div class="sx-eyebrow">Validation Accuracy</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sx-gauge-value">{accuracy_display}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sx-gauge-caption">{accuracy_caption}</div>', unsafe_allow_html=True)

    st.markdown('<hr class="sx-divider">', unsafe_allow_html=True)
    st.markdown('<div class="sx-eyebrow">Model Spec</div>', unsafe_allow_html=True)
    specs = [
        ("Classifier", model_name),
        ("Vectorizer", "TF-IDF · 5,000 feat."),
        ("Preprocessor", "Regex normalizer"),
        ("Classes", "Neg · Neu · Pos"),
    ]
    rows_html = "".join(
        f'<div class="sx-spec-row"><span>{k}</span><span>{v}</span></div>' for k, v in specs
    )
    st.markdown(rows_html, unsafe_allow_html=True)

    st.markdown('<hr class="sx-divider">', unsafe_allow_html=True)
    st.markdown(
        '<div class="sx-eyebrow">Privacy</div>'
        '<div style="font-family:var(--font-mono); font-size:0.72rem; color:var(--text-dim);">'
        'All text is processed locally. Nothing is logged or transmitted.</div>',
        unsafe_allow_html=True
    )

# ─────────────────────────────────────────────────────────────────────────
# 6. Header
# ─────────────────────────────────────────────────────────────────────────
status_class = "online" if model_loaded else "offline"
status_text = "● ENGINE ONLINE" if model_loaded else "● ENGINE OFFLINE"

st.markdown(f"""
<div class="sx-header-row">
    <div>
        <p class="sx-title">◈ Sentix</p>
    </div>
    <div class="sx-status {status_class}">{status_text}</div>
</div>
<div class="sx-tagline">Sentiment signal analysis for social text</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.markdown(
        '<div class="sx-idle">⚠ Core engine offline. Run <code>python src/train.py</code> '
        'to generate the model artifacts, then reload this page.</div>',
        unsafe_allow_html=True
    )

st.markdown('<hr class="sx-rule">', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────
# 7. Input channel
# ─────────────────────────────────────────────────────────────────────────
st.markdown('<div class="sx-section-eyebrow">Input — 01</div>', unsafe_allow_html=True)
st.markdown('<div class="sx-section-title">Feed a text sample into the engine</div>', unsafe_allow_html=True)

user_input = st.text_area(
    "Paste a post, review, or comment",
    value=st.session_state.text_value,
    height=120,
    placeholder="Paste your social media post, customer review, or tweet here…",
    label_visibility="collapsed"
)

col1, col2 = st.columns([1, 1])
with col1:
    predict_btn = st.button("Run Analysis", use_container_width=True, type="primary")
with col2:
    clear_btn = st.button("Clear", use_container_width=True, type="secondary")

if clear_btn:
    st.session_state.text_value = ""
    st.session_state.last_result = None
    st.rerun()

# ─────────────────────────────────────────────────────────────────────────
# 8. Prediction
# ─────────────────────────────────────────────────────────────────────────
SENTIMENT_META = {
    0: {"name": "Negative", "icon": "▼", "color": "var(--negative)"},
    1: {"name": "Neutral",  "icon": "▬", "color": "var(--neutral)"},
    2: {"name": "Positive", "icon": "▲", "color": "var(--positive)"},
}

if predict_btn:
    if model_loaded and user_input.strip() != "":
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = int(model.predict(vectorized)[0])

        # Try to get class probabilities for the meter + readouts
        proba_map = None
        try:
            proba = model.predict_proba(vectorized)[0]
            proba_map = {int(c): float(p) for c, p in zip(model.classes_, proba)}
        except Exception:
            proba_map = None

        st.session_state.last_result = {
            "prediction": prediction,
            "proba_map": proba_map,
        }
    elif not model_loaded:
        st.warning("System offline. Please initialize the model engine.")
    else:
        st.warning("Input layer empty. Please write or paste some text first.")

# ─────────────────────────────────────────────────────────────────────────
# 9. Output
# ─────────────────────────────────────────────────────────────────────────
st.markdown('<hr class="sx-rule">', unsafe_allow_html=True)
st.markdown('<div class="sx-section-eyebrow">Output — 02</div>', unsafe_allow_html=True)
st.markdown('<div class="sx-section-title">Reading</div>', unsafe_allow_html=True)

result = st.session_state.last_result

if result is None:
    st.markdown(
        '<div class="sx-idle">Awaiting input signal — run an analysis above to see a reading here.</div>',
        unsafe_allow_html=True
    )
else:
    pred = result["prediction"]
    meta = SENTIMENT_META.get(pred, SENTIMENT_META[1])
    proba_map = result["proba_map"]

    if proba_map:
        neg = proba_map.get(0, 0.0)
        neu = proba_map.get(1, 0.0)
        pos = proba_map.get(2, 0.0)
        confidence = max(proba_map.values())
        # Polarity score from -1 (negative) to +1 (positive), mapped to 0-100%
        polarity = (pos - neg + 1) / 2 * 100
        polarity = max(2, min(98, polarity))
    else:
        neg = neu = pos = None
        confidence = None
        polarity = {0: 8, 1: 50, 2: 92}.get(pred, 50)

    conf_text = f"{confidence*100:.1f}% confidence" if confidence is not None else "confidence unavailable"

    st.markdown(f"""
    <div class="sx-result-card">
        <div class="sx-result-top">
            <div class="sx-result-label" style="color:{meta['color']};">{meta['icon']} {meta['name'].upper()}</div>
            <div class="sx-result-conf">{conf_text}</div>
        </div>
        <div class="sx-meter-wrap">
            <div class="sx-meter-track">
                <div class="sx-meter-marker" style="left:{polarity}%;"></div>
            </div>
            <div class="sx-meter-scale">
                <span>NEGATIVE</span><span>NEUTRAL</span><span>POSITIVE</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if proba_map:
        st.markdown(f"""
        <div class="sx-readout-row">
            <div class="sx-readout">
                <div class="sx-readout-label">NEG</div>
                <div class="sx-readout-value" style="color:var(--negative);">{neg*100:.1f}%</div>
            </div>
            <div class="sx-readout">
                <div class="sx-readout-label">NEU</div>
                <div class="sx-readout-value" style="color:var(--neutral);">{neu*100:.1f}%</div>
            </div>
            <div class="sx-readout">
                <div class="sx-readout-label">POS</div>
                <div class="sx-readout-value" style="color:var(--positive);">{pos*100:.1f}%</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.toast(f"Analysis complete: {meta['name'].lower()} tone identified.")