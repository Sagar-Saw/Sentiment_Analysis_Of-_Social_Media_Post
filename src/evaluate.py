# src/evaluate.py
import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import sys
sys.path.append(os.path.dirname(__file__))
from preprocess import clean_text

def generate_report():
    print("📊 Generating Model Performance Report & Confusion Matrix...\n")
    
    # 1. Path Setup
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(current_dir)
    
    data_path = os.path.join(root_dir, 'data', 'raw', 'Tweets.csv')
    reports_dir = os.path.join(root_dir, 'reports')
    
    vectorizer_path = os.path.join(root_dir, 'models', 'tfidf_vectorizer.pkl')
    model_path = os.path.join(root_dir, 'models', 'best_model.pkl')
    
    # 2. Load Models
    try:
        with open(vectorizer_path, 'rb') as f:
            vectorizer = pickle.load(f)
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
    except FileNotFoundError:
        print("❌ Error: Models not found. Please run 'python src/train.py' first.")
        return

    # 3. Load Data & Prepare exactly like training
    df = pd.read_csv(data_path)
    df.dropna(subset=['text', 'sentiment'], inplace=True)
    
    sentiment_mapping = {'negative': 0, 'neutral': 1, 'positive': 2}
    df['sentiment_label'] = df['sentiment'].map(sentiment_mapping)
    
    _, X_test, _, y_test = train_test_split(
        df['text'], df['sentiment_label'], test_size=0.2, random_state=42
    )
    
    # 4. Predict
    X_test_cleaned = X_test.apply(clean_text)
    X_test_tfidf = vectorizer.transform(X_test_cleaned)
    y_pred = model.predict(X_test_tfidf)
    
    # 5. Save the Text Report
    acc = accuracy_score(y_test, y_pred)
    report_str = classification_report(
        y_test, y_pred, target_names=['Negative', 'Neutral', 'Positive']
    )
    
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, 'model_performance.txt')
    
    with open(report_path, 'w') as f:
        f.write(f"Overall Accuracy: {acc * 100:.2f}%\n\n{report_str}")
    
    # 6. Draw and Save the Confusion Matrix Image
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Neutral', 'Positive'], 
                yticklabels=['Negative', 'Neutral', 'Positive'])
    
    plt.title('Sentiment Analysis Confusion Matrix')
    plt.ylabel('Actual Sentiment')
    plt.xlabel('Predicted Sentiment')
    
    # This specifically saves it as a valid image file
    image_path = os.path.join(reports_dir, 'confusion_matrix.png')
    plt.savefig(image_path, bbox_inches='tight')
    plt.close() # Close to free up memory
        
    print(f"✅ Text Report saved at: {report_path}")
    print(f"✅ Confusion Matrix Image saved at: {image_path}")

if __name__ == "__main__":
    generate_report()