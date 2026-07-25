import streamlit as st
import pickle
import json
import os
import sys
import numpy as np  # Added for probability math

# Connect app.py to the 'src' folder to use the clean_text function
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from preprocess import clean_text

# ─────────────────────────────────────────────────────────────────────────
# 1. Page setup
# ─────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentix AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────
# 2. Gemini-style CSS Styling
# ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;700&display=swap');

.stApp { font-family: 'Google Sans', sans-serif; }
[data-testid="stHeader"] { background: transparent; }

.gemini-greeting {
    font-size: 3rem; font-weight: 500;
    background: -webkit-linear-gradient(74deg, #4285f4 0, #9b72cb 9%, #d96570 20%, #d96570 24%, #9b72cb 35%, #4285f4 44%, #9b72cb 50%, #d96570 56%, #131314 75%, #131314 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem; margin-top: 2rem;
}
.gemini-subtext { font-size: 1.5rem; color: #c4c7c5; margin-bottom: 2rem; }

.metric-container {
    background-color: transparent; border: 1px solid #444746;
    border-radius: 12px; padding: 1rem; margin-top: 0.5rem; display: flex; gap: 2rem;
}
.metric-box { display: flex; flex-direction: column; }
.metric-label { font-size: 0.75rem; color: #a8c7fa; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 500; }
.metric-value { font-size: 1.1rem; font-weight: 500; }

[data-testid="stSidebar"] button {
    border-radius: 24px !important; font-weight: 500 !important;
    background-color: transparent !important; color: #e3e3e3 !important;
    border: none !important; justify-content: flex-start !important;
    padding-left: 1rem !important; text-align: left !important; margin-bottom: 0.2rem !important;
}
[data-testid="stSidebar"] button:hover { background-color: #333537 !important; }
.new-chat-btn button { background-color: #1e1f20 !important; }

.history-title { font-size: 0.85rem; color: #c4c7c5; margin-top: 1.5rem; margin-bottom: 0.5rem; padding-left: 0.5rem; font-weight: 500; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────
# 3. Cached model loader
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
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_meta_path = os.path.join(base_dir, 'models', 'training_metadata.json')
    eval_meta_path = os.path.join(base_dir, 'reports', 'model_performance.json')

    # Fetching both Accuracy and F1-Score to match train.py standard
    if os.path.exists(train_meta_path):
        try:
            with open(train_meta_path, 'r') as f:
                data = json.load(f)
            return {
                'accuracy': data.get('test_accuracy'), 
                'f1_score': data.get('test_macro_f1'), 
                'model_name': data.get('chosen_model', 'Linear SVC')
            }
        except Exception:
            pass

    if os.path.exists(eval_meta_path):
        try:
            with open(eval_meta_path, 'r') as f:
                data = json.load(f)
            return {
                'accuracy': data.get('accuracy'), 
                'f1_score': None, # Old evaluate script might not have it
                'model_name': data.get('chosen_model', 'Linear SVC')
            }
        except Exception:
            pass
            
    return None

try:
    vectorizer, model = load_models()
    model_loaded = True
except Exception:
    model_loaded = False

metadata = load_training_metadata()

# Formatting metrics cleanly
if metadata:
    model_display_name = metadata['model_name'].replace('_', ' ').title()
    sys_acc = f"{metadata['accuracy']*100:.2f}%" if metadata.get('accuracy') else "N/A"
    sys_f1 = f"{metadata['f1_score']*100:.2f}%" if metadata.get('f1_score') else "N/A"
else:
    model_display_name = "Unknown"
    sys_acc = "N/A"
    sys_f1 = "N/A"

# ─────────────────────────────────────────────────────────────────────────
# 4. Session State for Chat & History
# ─────────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ─────────────────────────────────────────────────────────────────────────
# 5. Sidebar (Gemini-style Menu + History)
# ─────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="new-chat-btn">', unsafe_allow_html=True)
    if st.button("➕ New chat", use_container_width=True):
        if st.session_state.messages:
            title_text = st.session_state.messages[0]["content"][:25]
            title = title_text + "..." if len(title_text) == 25 else title_text
            st.session_state.chat_history.insert(0, {"title": title, "messages": st.session_state.messages.copy()})
        st.session_state.messages = []
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
    
    if st.session_state.chat_history:
        st.markdown("<div class='history-title'>Recent</div>", unsafe_allow_html=True)
        for i, chat in enumerate(st.session_state.chat_history):
            if st.button(f"💬 {chat['title']}", key=f"hist_{i}", use_container_width=True):
                st.session_state.messages = chat["messages"].copy()
                st.rerun()

    st.markdown("<br><br><br>", unsafe_allow_html=True)
    st.markdown("### Settings")
    st.markdown("---")
    st.markdown(f"**Model Engine:** {model_display_name}")
    st.markdown(f"**Test Accuracy:** {sys_acc}")
    if sys_f1 != "N/A":
        st.markdown(f"**Macro F1-Score:** {sys_f1}")
    st.markdown("**Features:** TF-IDF")

# ─────────────────────────────────────────────────────────────────────────
# 6. Main Chat Interface
# ─────────────────────────────────────────────────────────────────────────
GEMINI_ICON = "https://www.gstatic.com/lamda/images/gemini_sparkle_v002_d4735304ff6292a690345.svg"
USER_ICON = "👤"

if not st.session_state.messages:
    st.markdown('<div class="gemini-greeting">Hello, User.</div>', unsafe_allow_html=True)
    st.markdown('<div class="gemini-subtext">How can I help you analyze sentiment today?</div>', unsafe_allow_html=True)
    if not model_loaded:
        st.error("System models are currently offline. Please run `python src/train.py`.")

for message in st.session_state.messages:
    avatar = GEMINI_ICON if message["role"] == "assistant" else USER_ICON
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if "metrics" in message:
            m = message["metrics"]
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-box">
                    <span class="metric-label">Negative</span>
                    <span class="metric-value" style="color: #f28b82;">{m['neg']:.1f}%</span>
                </div>
                <div class="metric-box">
                    <span class="metric-label">Neutral</span>
                    <span class="metric-value" style="color: #fdd663;">{m['neu']:.1f}%</span>
                </div>
                <div class="metric-box">
                    <span class="metric-label">Positive</span>
                    <span class="metric-value" style="color: #81c995;">{m['pos']:.1f}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────
# 7. Chat Input & Processing
# ─────────────────────────────────────────────────────────────────────────
prompt = st.chat_input("Enter text to analyze sentiment...")

if prompt and model_loaded:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=USER_ICON):
        st.markdown(prompt)

    cleaned = clean_text(prompt)
    vectorized = vectorizer.transform([cleaned])
    prediction = int(model.predict(vectorized)[0])
    
    sentiment_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
    predicted_sentiment = sentiment_map.get(prediction, "Neutral")
    
    # 🌟 ADVANCED PROBABILITY CALCULATION (Like train.py)
    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(vectorized)[0]
        elif hasattr(model, "decision_function"):
            # Linear SVC fallback: convert raw distance into Softmax probability percentages
            decisions = model.decision_function(vectorized)[0]
            exp_scores = np.exp(decisions - np.max(decisions))
            proba = exp_scores / exp_scores.sum()
        else:
            proba = [1.0 if i == prediction else 0.0 for i in range(3)]

        neg = proba[0] * 100
        neu = proba[1] * 100
        pos = proba[2] * 100
        confidence = max(proba) * 100
    except Exception:
        neg = 100.0 if prediction == 0 else 0.0
        neu = 100.0 if prediction == 1 else 0.0
        pos = 100.0 if prediction == 2 else 0.0
        confidence = 100.0

    response_text = f"Based on my analysis, the sentiment of this text is **{predicted_sentiment}** (Confidence: {confidence:.1f}%)."
    
    with st.chat_message("assistant", avatar=GEMINI_ICON):
        st.markdown(response_text)
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-box">
                <span class="metric-label">Negative</span>
                <span class="metric-value" style="color: #f28b82;">{neg:.1f}%</span>
            </div>
            <div class="metric-box">
                <span class="metric-label">Neutral</span>
                <span class="metric-value" style="color: #fdd663;">{neu:.1f}%</span>
            </div>
            <div class="metric-box">
                <span class="metric-label">Positive</span>
                <span class="metric-value" style="color: #81c995;">{pos:.1f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.session_state.messages.append({
        "role": "assistant", 
        "content": response_text,
        "metrics": {"neg": neg, "neu": neu, "pos": pos}
    })