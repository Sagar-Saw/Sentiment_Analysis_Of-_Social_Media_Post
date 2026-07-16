# src/predict.py
import pickle
import os
import sys

# Connect to preprocess.py
sys.path.append(os.path.dirname(__file__))
from preprocess import clean_text

def predict_sentiment(custom_text):
    # Paths to models
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(current_dir)
    vectorizer_path = os.path.join(root_dir, 'models', 'tfidf_vectorizer.pkl')
    model_path = os.path.join(root_dir, 'models', 'best_model.pkl')

    # Load models
    try:
        with open(vectorizer_path, 'rb') as f:
            vectorizer = pickle.load(f)
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
    except FileNotFoundError:
        return "Error: Models not found. Run 'python src/train.py' first."

    # Predict
    cleaned_text = clean_text(custom_text)
    vectorized_text = vectorizer.transform([cleaned_text])
    prediction = model.predict(vectorized_text)[0]

    sentiment_map = {0: "Negative 😠", 1: "Neutral 😐", 2: "Positive 😊"}
    return sentiment_map.get(prediction, "Unknown")

if __name__ == "__main__":
    print("--- Sentiment Tester ---")
    print("(Type 'exit' or 'quit' to stop the program)\n")
    
    # Continuous loop for testing multiple sentences
    while True:
        test_text = input("Enter a sentence to test: ")
        
        # Check if the user wants to stop
        if test_text.strip().lower() in ['exit', 'quit']:
            print("Stopping the tester. Goodbye!")
            break
            
        # Ignore empty inputs
        if test_text.strip() == "":
            print("Please enter some text.")
            continue
            
        result = predict_sentiment(test_text)
        print(f"Predicted Sentiment: {result}\n")