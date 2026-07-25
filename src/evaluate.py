"""
src/evaluate.py

Evaluates the trained Sentix sentiment model on a held-out test split and
writes a full evaluation bundle to `reports/`:

    reports/model_performance.txt   — human-readable metrics report
    reports/model_performance.json  — same metrics, machine-readable
    reports/confusion_matrix.png    — raw counts + row-normalized heatmaps
    reports/class_metrics.png       — precision / recall / F1 per class

Usage:
    python src/evaluate.py
    python src/evaluate.py --data data/raw/Tweets.csv --test-size 0.2
"""

import argparse
import json
import logging
import os
import pickle
import sys
import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

LABELS = [0, 1, 2]
LABEL_NAMES = ["Negative", "Neutral", "Positive"]
SENTIMENT_MAP = {"negative": 0, "neutral": 1, "positive": 2}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("evaluate")


@dataclass
class Paths:
    """Resolved filesystem paths for one evaluation run."""
    root: str
    data: str
    vectorizer: str
    model: str
    reports_dir: str

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "Paths":
        here = os.path.dirname(os.path.abspath(__file__))
        root = os.path.dirname(here)
        return cls(
            root=root,
            data=args.data or os.path.join(root, "data", "raw", "Tweets.csv"),
            vectorizer=args.vectorizer or os.path.join(root, "models", "tfidf_vectorizer.pkl"),
            model=args.model or os.path.join(root, "models", "best_model.pkl"),
            reports_dir=args.reports_dir or os.path.join(root, "reports"),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the Sentix sentiment model.")
    parser.add_argument("--data", help="Path to the labeled CSV used for evaluation.")
    parser.add_argument("--vectorizer", help="Path to the fitted TF-IDF vectorizer (.pkl).")
    parser.add_argument("--model", help="Path to the trained classifier (.pkl).")
    parser.add_argument("--reports-dir", dest="reports_dir", help="Where to write report artifacts.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out fraction (default: 0.2).")
    parser.add_argument("--random-state", type=int, default=42, help="Must match the split used in train.py.")
    return parser.parse_args()


def load_artifacts(paths: Paths):
    """Load the fitted vectorizer and model, failing with a clear, actionable message."""
    missing = [p for p in (paths.vectorizer, paths.model) if not os.path.exists(p)]
    if missing:
        for p in missing:
            log.error("Missing artifact: %s", p)
        log.error("Run 'python src/train.py' first to generate model artifacts.")
        sys.exit(1)

    with open(paths.vectorizer, "rb") as f:
        vectorizer = pickle.load(f)
    with open(paths.model, "rb") as f:
        model = pickle.load(f)
    return vectorizer, model


def load_test_split(paths: Paths, test_size: float, random_state: int):
    """Recreate the exact same held-out split used at training time."""
    if not os.path.exists(paths.data):
        log.error("Dataset not found: %s", paths.data)
        sys.exit(1)

    df = pd.read_csv(paths.data)
    df = df.dropna(subset=["text", "sentiment"]).copy()
    df["sentiment_label"] = df["sentiment"].map(SENTIMENT_MAP)

    unmapped = df["sentiment_label"].isna().sum()
    if unmapped:
        log.warning("Dropping %d rows with an unrecognized sentiment label.", unmapped)
        df = df.dropna(subset=["sentiment_label"])
    df["sentiment_label"] = df["sentiment_label"].astype(int)

    _, X_test, _, y_test = train_test_split(
        df["text"], df["sentiment_label"],
        test_size=test_size, random_state=random_state, stratify=df["sentiment_label"],
    )
    return X_test, y_test


def run_inference(vectorizer, model, X_test):
    X_clean = X_test.apply(clean_text)
    X_vec = vectorizer.transform(X_clean)
    y_pred = model.predict(X_vec)

    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_vec)
    return y_pred, y_proba


def build_metrics(y_test, y_pred) -> dict:
    """Return accuracy + full per-class / macro / weighted metrics as a dict."""
    acc = accuracy_score(y_test, y_pred)
    report_dict = classification_report(
        y_test, y_pred, labels=LABELS, target_names=LABEL_NAMES,
        output_dict=True, zero_division=0,
    )
    report_str = classification_report(
        y_test, y_pred, labels=LABELS, target_names=LABEL_NAMES, zero_division=0,
    )
    return {"accuracy": acc, "report_dict": report_dict, "report_str": report_str}


def save_text_and_json_report(metrics: dict, paths: Paths, n_test: int, elapsed: float, model_name: str):
    os.makedirs(paths.reports_dir, exist_ok=True)

    text_path = os.path.join(paths.reports_dir, "model_performance.txt")
    with open(text_path, "w") as f:
        f.write("SENTIX — MODEL PERFORMANCE REPORT\n")
        f.write("=" * 36 + "\n\n")
        f.write(f"Test samples : {n_test}\n")
        f.write(f"Eval time    : {elapsed:.2f}s\n")
        f.write(f"Accuracy     : {metrics['accuracy'] * 100:.2f}%\n\n")
        f.write(metrics["report_str"])

    json_path = os.path.join(paths.reports_dir, "model_performance.json")
    with open(json_path, "w") as f:
        json.dump(
            {
                "n_test_samples": n_test,
                "eval_seconds": round(elapsed, 3),
                "accuracy": metrics["accuracy"],
                "chosen_model": model_name,
                "per_class": metrics["report_dict"],
            },
            f, indent=2,
        )
    return text_path, json_path


def save_confusion_matrices(y_test, y_pred, paths: Paths) -> str:
    """Side-by-side confusion matrix: raw counts and row-normalized percentages."""
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    cm_pct = cm.astype("float") / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=axes[0], cbar=False,
    )
    axes[0].set_title("Confusion Matrix — Counts")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.heatmap(
        cm_pct, annot=True, fmt=".1f", cmap="Blues",
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=axes[1], cbar=False,
    )
    axes[1].set_title("Confusion Matrix — % of Actual Class")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    fig.suptitle("Sentix — Sentiment Classifier Confusion Matrix", fontsize=13, fontweight="bold")
    fig.tight_layout()

    out_path = os.path.join(paths.reports_dir, "confusion_matrix.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return out_path


def save_class_metrics_chart(report_dict: dict, paths: Paths) -> str:
    """Grouped bar chart of precision / recall / F1 per class — good at-a-glance scorecard."""
    metrics_df = pd.DataFrame(
        {name: report_dict[name] for name in LABEL_NAMES}
    ).T[["precision", "recall", "f1-score"]]

    ax = metrics_df.plot(kind="bar", figsize=(8, 5), rot=0, ylim=(0, 1), colormap="Blues_r")
    ax.set_title("Sentix — Per-Class Precision / Recall / F1", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.legend(loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)

    out_path = os.path.join(paths.reports_dir, "class_metrics.png")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    return out_path


def generate_report():
    args = parse_args()
    paths = Paths.from_args(args)

    log.info("Loading model artifacts...")
    vectorizer, model = load_artifacts(paths)
    model_name = type(model).__name__

    log.info("Rebuilding held-out test split (test_size=%.2f, random_state=%d)...",
              args.test_size, args.random_state)
    X_test, y_test = load_test_split(paths, args.test_size, args.random_state)

    log.info("Running inference on %d test samples...", len(X_test))
    start = time.time()
    y_pred, _ = run_inference(vectorizer, model, X_test)
    elapsed = time.time() - start

    metrics = build_metrics(y_test, y_pred)
    text_path, json_path = save_text_and_json_report(metrics, paths, len(X_test), elapsed, model_name)
    cm_path = save_confusion_matrices(y_test, y_pred, paths)
    chart_path = save_class_metrics_chart(metrics["report_dict"], paths)

    log.info("Accuracy: %.2f%%", metrics["accuracy"] * 100)
    print("\n" + metrics["report_str"])
    log.info("Saved: %s", text_path)
    log.info("Saved: %s", json_path)
    log.info("Saved: %s", cm_path)
    log.info("Saved: %s", chart_path)


if __name__ == "__main__":
    generate_report()