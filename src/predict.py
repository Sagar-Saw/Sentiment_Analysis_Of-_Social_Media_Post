"""
Command-line sentiment predictor for the Sentix model.

Usage:
    python src/predict.py                  # interactive REPL
    python src/predict.py "I love this!"   # one-off prediction, then exit
"""

import os
import pickle
import sys
from dataclasses import dataclass
from typing import Optional

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

SENTIMENT_LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}
SENTIMENT_ICONS = {0: "😠", 1: "😐", 2: "😄"}
_ANSI_COLOR = {0: "\033[91m", 1: "\033[93m", 2: "\033[92m"}  # red, yellow, green
_ANSI_RESET = "\033[0m"


@dataclass
class PredictionResult:
    label_id: int
    label: str
    icon: str
    confidence: Optional[float]

    def format(self) -> str:
        color = _ANSI_COLOR.get(self.label_id, "")
        conf = f" ({self.confidence * 100:.1f}% confidence)" if self.confidence is not None else ""
        return f"{color}{self.icon} {self.label}{_ANSI_RESET}{conf}"


class SentimentPredictor:
    """Loads the vectorizer + model once and reuses them across predictions."""

    def __init__(self, model_dir: Optional[str] = None):
        here = os.path.dirname(os.path.abspath(__file__))
        root = os.path.dirname(here)
        model_dir = model_dir or os.path.join(root, "models")

        vectorizer_path = os.path.join(model_dir, "tfidf_vectorizer.pkl")
        model_path = os.path.join(model_dir, "best_model.pkl")

        missing = [p for p in (vectorizer_path, model_path) if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                "Model artifacts not found. Run 'python src/train.py' first. Missing: "
                + ", ".join(missing)
            )

        with open(vectorizer_path, "rb") as f:
            self.vectorizer = pickle.load(f)
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

    def predict(self, text: str) -> PredictionResult:
        cleaned = clean_text(text)
        vectorized = self.vectorizer.transform([cleaned])
        label_id = int(self.model.predict(vectorized)[0])

        # Safely handle models without predict_proba (like LinearSVC)
        confidence = 1.0
        try:
            if hasattr(self.model, "predict_proba"):
                confidence = float(self.model.predict_proba(vectorized)[0].max())
        except Exception:
            pass

        return PredictionResult(
            label_id=label_id,
            label=SENTIMENT_LABELS.get(label_id, "Unknown"),
            icon=SENTIMENT_ICONS.get(label_id, "❔"),
            confidence=confidence,
        )


def run_repl(predictor: SentimentPredictor):
    print("--- Sentix Sentiment Tester ---")
    print("Type a sentence to analyze, or 'exit' / 'quit' to stop.\n")

    while True:
        try:
            text = input("Enter a sentence to test: ")
        except (EOFError, KeyboardInterrupt):
            print("\nStopping the tester. Goodbye!")
            break

        if text.strip().lower() in ("exit", "quit"):
            print("Stopping the tester. Goodbye!")
            break
        if not text.strip():
            print("Please enter some text.")
            continue

        result = predictor.predict(text)
        print(f"Predicted Sentiment: {result.format()}\n")


def main():
    try:
        predictor = SentimentPredictor()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        result = predictor.predict(text)
        print(f"Predicted Sentiment: {result.format()}")
    else:
        run_repl(predictor)


if __name__ == "__main__":
    main()