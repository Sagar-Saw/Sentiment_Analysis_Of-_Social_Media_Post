# app.py
import streamlit as st
import pickle
import os
import sys

# Connect app.py to the 'src' folder to use the clean_text function
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from preprocess import clean_text

# 1. Page Setup
st.set_page_config(page_title="Sentiment Analyzer", page_icon="📊", layout="centered")

# 2. Load Models
@st.cache_resource
def load_models():
    # Looks for the models directly in the 'models' folder
    base_dir = os.path.dirname(os.path.abspath(__file__))
    vectorizer_path = os.path.join(base_dir, 'models', 'tfidf_vectorizer.pkl')
    model_path = os.path.join(base_dir, 'models', 'best_model.pkl')
    
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return vectorizer, model

try:
    vectorizer, model = load_models()
    model_loaded = True
except Exception as e:
    st.error("⚠️ Model files missing! Please run 'python src/train.py' first to generate them.")
    model_loaded = False

# 3. Dashboard UI
st.title("📊 Social Media Sentiment Analyzer")
st.markdown("Enter any text below (e.g., a product review or tweet) to detect its emotional sentiment.")

# Text box for user input
user_input = st.text_area("Your Text:", height=120)

# 4. Prediction Logic
if st.button("Predict Sentiment"):
    if model_loaded and user_input.strip() != "":
        # Process data using the exact same pipeline
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        
        # Display Results
        st.markdown("---")
        if prediction == 2:
            st.success("### 😃 Positive Sentiment")
        elif prediction == 1:
            st.info("### 😐 Neutral Sentiment")
        else:
            st.error("### 😡 Negative Sentiment")
            
    elif not model_loaded:
        st.warning("Please train the model first by running 'python src/train.py'.")
    else:
        st.warning("Please enter some text to analyze.")