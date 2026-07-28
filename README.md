Sentix — Social Media Sentiment Analysis Engine 

Sentix is an end-to-end NLP sentiment engine designed to classify social media posts (Tweets) into **Negative**, **Neutral**, or **Positive** sentiments. 

It features custom text preprocessing, automated model selection via cross-validation, detailed performance reporting, a CLI tester, and an interactive **Streamlit** web app.

---

##  User Interface Preview

![Sentix Web App UI](<img width="1852" height="872" alt="Image" src="https://github.com/user-attachments/assets/eb084729-fba0-4e0a-afd4-268f6ea3c601" />)

---

##  Key Features

* **Custom NLP Preprocessing**: Text normalization pipeline with contraction expansion, URL/@mention removal, character de-elongation, and stopword filtering (negations preserved).
* **Automated Model Selection**: Evaluates candidates (**Logistic Regression**, **Linear SVC**, **Multinomial Naive Bayes**) using `GridSearchCV` on Macro $F_1$-score to handle class imbalance.
* **Automated Evaluation Reports**: Generates normalized confusion matrices, class metric charts, and detailed evaluation summaries (`.txt` & `.json`).
* **Developer CLI**: Terminal REPL with ANSI colored outputs and confidence metrics for fast local debugging.
* **Streamlit Web App**: Dark-mode Google Gemini-inspired interface with live confidence score breakdowns, session history, and model metadata.

---

##  Project Structure

```
SENTIX/
├── data/
│   ├── processed/
│   │   └── cleaned_dataset.csv
│   └── raw/
│       └── Tweets.csv
├── docs/
│   └── ui_preview.png
├── models/
│   ├── best_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── training_metadata.json
├── notebooks/
│   └── exploration.ipynb
├── reports/
│   ├── class_metrics.png
│   ├── confusion_matrix.png
│   ├── model_performance.json
│   └── model_performance.txt
├── src/
│   ├── __init__.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── preprocess.py
│   └── train.py
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

---
## Tech Stack

* **Language**: Python 3.9+
* **ML & NLP**: `scikit-learn`, `pandas`, `numpy`, `nltk`, `re`
* **Web Framework**: `streamlit`
* **Visualization**: `matplotlib`, `seaborn`

---

##  Quick Start

### 1. Installation
cd sentix

python -m venv .venv
source .venv\Scripts\activate

pip install -r requirements.txt

### 2. Dataset Setup
Place your raw labeled CSV dataset at `data/raw/Tweets.csv`. The CSV file must contain at least the following two columns:
* `text`: Raw social media text content.
* `sentiment`: Associated sentiment labels (`negative`, `neutral`, `positive`).

---

##  Usage Commands

### 1. Data Preprocessing (`src/preprocess.py`)
Normalizes raw social media text (URL/@mention removal, contraction expansion, stopword filtering) to prepare it for vectorization.

### 2. Train Model (`src/train.py`)
Cross-validate candidate algorithms, run hyperparameter tuning, and save the winning artifacts to `models/`:

python src/train.py

### 3. Evaluate Performance (`src/evaluate.py`)
Generate performance reports and plot heatmaps inside the `reports/` folder:

python src/evaluate.py

### 4. Terminal CLI Prediction (`src/predict.py`)
Run real-time sentiment inference directly from your command line interface:

python src/predict.py

### 5. Launch Web Interface (`app.py`)
Start the interactive Streamlit application:

streamlit run app.py

---

##  Label Mapping

| Class Code | Label | Emoji | Color Indicator |
| :---: | :---: | :---: | :---: |
| **`0`** | Negative | 😠 | Red |
| **`1`** | Neutral | 😐 | Yellow |
| **`2`** | Positive | 😄 | Green |