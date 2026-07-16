# src/train.py
import pandas as pd
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Import clean_text from preprocess.py
from preprocess import clean_text 

def run_training():
    print("🚀 Starting Model Training Pipeline...\n")
    
    # Path settings (Dynamic)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(current_dir)
    
    data_path = os.path.join(root_dir, 'data', 'raw', 'Tweets.csv')
    model_dir = os.path.join(root_dir, 'models')
    
    # Load and clean data
    print("-> Loading and cleaning data...")
    df = pd.read_csv(data_path)
    df.dropna(subset=['text', 'sentiment'], inplace=True)
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    sentiment_mapping = {'negative': 0, 'neutral': 1, 'positive': 2}
    df['sentiment_label'] = df['sentiment'].map(sentiment_mapping)
    
    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], df['sentiment_label'], test_size=0.2, random_state=42
    )
    
    # TF-IDF Vectorization
    print("-> Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Model Training
    print("-> Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_tfidf, y_train)
    
    # Accuracy check
    acc = accuracy_score(y_test, model.predict(X_test_tfidf))
    print(f"\n✅ Training Complete! Accuracy: {acc * 100:.2f}%")
    
    # Save the models
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, 'tfidf_vectorizer.pkl'), 'wb') as f:
        pickle.dump(vectorizer, f)
    with open(os.path.join(model_dir, 'best_model.pkl'), 'wb') as f:
        pickle.dump(model, f)
        
    print(f"✅ Models saved successfully in 'models/' folder.\n")

if __name__ == "__main__":
    run_training()