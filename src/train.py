# src/train.py
"""
Trains and selects a sentiment classifier for the Sentix pipeline.

Steps:
    1. Load and clean the labeled tweet data.
    2. TF-IDF vectorize the cleaned text.
    3. Cross-validate a small set of candidate classifiers (with a
       hyperparameter grid each), ranked by macro F1.
    4. Refit the winning candidate and evaluate it on a held-out test split.
    5. Save the winning model + vectorizer + training_metadata.json to models/.

Usage:
    python src/train.py
    python src/train.py --max-features 8000 --ngram-max 2
"""

import argparse
import json
import logging
import os
import pickle
import sys
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

SENTIMENT_MAP = {"negative": 0, "neutral": 1, "positive": 2}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Sentix sentiment model.")
    parser.add_argument("--data", help="Path to labeled CSV (default: data/raw/Tweets.csv)")
    parser.add_argument("--model-dir", help="Where to save model artifacts (default: models/)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--ngram-max", type=int, default=1, help="Upper bound of the TF-IDF ngram range.")
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace):
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    data_path = args.data or os.path.join(root, "data", "raw", "Tweets.csv")
    model_dir = args.model_dir or os.path.join(root, "models")
    return data_path, model_dir


def load_data(data_path: str) -> pd.DataFrame:
    if not os.path.exists(data_path):
        log.error("Dataset not found: %s", data_path)
        sys.exit(1)

    df = pd.read_csv(data_path)
    df = df.dropna(subset=["text", "sentiment"]).copy()
    df["sentiment_label"] = df["sentiment"].map(SENTIMENT_MAP)

    unmapped = df["sentiment_label"].isna().sum()
    if unmapped:
        log.warning("Dropping %d rows with an unrecognized sentiment label.", unmapped)
        df = df.dropna(subset=["sentiment_label"])
    df["sentiment_label"] = df["sentiment_label"].astype(int)
    df["cleaned_text"] = df["text"].apply(clean_text)
    return df


def candidate_models(random_state: int):
    """
    A small, deliberately interpretable model zoo for a from-scratch NLP
    pipeline — a linear model, a max-margin model, and a generative
    baseline — each with a light hyperparameter grid.
    """
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced"),
            {"C": [0.1, 1, 10]},
        ),
        "linear_svc": (
            LinearSVC(random_state=random_state, class_weight="balanced"),
            {"C": [0.1, 1, 10]},
        ),
        "multinomial_nb": (
            MultinomialNB(),
            {"alpha": [0.1, 0.5, 1.0]},
        ),
    }


def select_best_model(X_train_tfidf, y_train, random_state: int, cv_folds: int):
    """Cross-validate each candidate + grid, ranked by macro F1. Returns (best, leaderboard)."""
    best = {"name": None, "estimator": None, "score": -1.0, "params": None}
    leaderboard = []

    for name, (estimator, grid) in candidate_models(random_state).items():
        log.info("Cross-validating %s...", name)
        search = GridSearchCV(estimator, grid, scoring="f1_macro", cv=cv_folds, n_jobs=-1)
        search.fit(X_train_tfidf, y_train)

        leaderboard.append({
            "model": name,
            "best_cv_f1_macro": search.best_score_,
            "best_params": search.best_params_,
        })
        log.info("   %s -> best CV macro-F1: %.4f  (params: %s)",
                  name, search.best_score_, search.best_params_)

        if search.best_score_ > best["score"]:
            best.update(
                name=name,
                estimator=search.best_estimator_,
                score=search.best_score_,
                params=search.best_params_,
            )

    return best, leaderboard


def run_training():
    print("Starting Model Training Pipeline...\n")
    args = parse_args()
    data_path, model_dir = resolve_paths(args)

    log.info("Loading and cleaning data...")
    df = load_data(data_path)
    log.info("Loaded %d labeled samples.", len(df))

    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned_text"], df["sentiment_label"],
        test_size=args.test_size, random_state=args.random_state,
        stratify=df["sentiment_label"],
    )

    log.info("Vectorizing text (max_features=%d, ngram_range=(1,%d))...",
              args.max_features, args.ngram_max)
    vectorizer = TfidfVectorizer(max_features=args.max_features, ngram_range=(1, args.ngram_max))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    log.info("Selecting best model via %d-fold cross-validation on macro F1...", args.cv_folds)
    start = time.time()
    best, leaderboard = select_best_model(X_train_tfidf, y_train, args.random_state, args.cv_folds)
    elapsed = time.time() - start

    model = best["estimator"]
    test_pred = model.predict(X_test_tfidf)
    test_acc = accuracy_score(y_test, test_pred)
    test_f1_macro = f1_score(y_test, test_pred, average="macro")

    log.info("Winner: %s (CV macro-F1: %.4f)", best["name"], best["score"])
    log.info("Held-out test accuracy: %.2f%%   macro-F1: %.4f", test_acc * 100, test_f1_macro)
    log.info("Model selection took %.1fs", elapsed)

    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    with open(os.path.join(model_dir, "best_model.pkl"), "wb") as f:
        pickle.dump(model, f)

    metadata = {
        "chosen_model": best["name"],
        "chosen_params": best["params"],
        "cv_macro_f1": best["score"],
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1_macro,
        "n_train_samples": int(X_train.shape[0]),
        "n_test_samples": int(X_test.shape[0]),
        "max_features": args.max_features,
        "ngram_range": [1, args.ngram_max],
        "leaderboard": leaderboard,
    }
    with open(os.path.join(model_dir, "training_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nTraining complete! Best model: {best['name']} — test accuracy {test_acc * 100:.2f}%")
    print(f"Models + training_metadata.json saved in '{model_dir}'\n")


if __name__ == "__main__":
    run_training()