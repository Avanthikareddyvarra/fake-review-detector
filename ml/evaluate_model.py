"""
evaluate_model.py — Comprehensive Model Evaluation Script

Loads a saved LSTM or BERT model and generates a full evaluation report
with confusion matrix heatmap, ROC curve, and precision-recall curve.

Usage:
    python evaluate_model.py --model lstm --data path/to/test.csv
    python evaluate_model.py --model bert --data path/to/test.csv

All plots are saved to ml/evaluation_plots/.

WHY separate evaluation script: Training scripts track val metrics during
training, but a dedicated evaluation script provides a clean, reproducible
way to benchmark models against a fresh test set without re-running training.
"""

import os
import sys
import argparse
import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, classification_report,
    average_precision_score,
)

# ─── Path Setup ───────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
PLOTS_DIR = os.path.join(SCRIPT_DIR, "evaluation_plots")
sys.path.insert(0, BACKEND_DIR)

from preprocessor import TextPreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─── Argument Parsing ─────────────────────────────────────────────────────────

def parse_arguments():
    parser = argparse.ArgumentParser(description="Evaluate a trained fake review model")
    parser.add_argument(
        "--model", choices=["lstm", "bert"], default="lstm",
        help="Which model to evaluate"
    )
    parser.add_argument(
        "--data", required=True,
        help="Path to CSV with 'text' and 'label' columns (0=Real, 1=Fake)"
    )
    parser.add_argument(
        "--max-len", type=int, default=200,
        help="Sequence length (must match training setting)"
    )
    return parser.parse_args()


# ─── Inference Helpers ────────────────────────────────────────────────────────

def get_lstm_predictions(texts: list, max_len: int) -> np.ndarray:
    """Load LSTM and return fake probability scores."""
    import tensorflow as tf

    model_path = os.path.join(BACKEND_DIR, "models", "model_lstm.h5")
    if not os.path.exists(model_path):
        logger.error(f"LSTM model not found at {model_path}")
        sys.exit(1)

    model = tf.keras.models.load_model(model_path)
    preprocessor = TextPreprocessor(
        tokenizer_path=os.path.join(BACKEND_DIR, "models", "tokenizer.pkl")
    )
    cleaned = [preprocessor.remove_stopwords(preprocessor.clean_text(t)) for t in texts]
    padded = preprocessor.tokenize_for_lstm(cleaned, max_len=max_len, fit=False)
    return model.predict(padded, verbose=0).flatten()


def get_bert_predictions(texts: list, max_len: int) -> np.ndarray:
    """Load BERT and return fake probability scores."""
    import torch
    from transformers import BertForSequenceClassification, AutoTokenizer

    model_path = os.path.join(BACKEND_DIR, "models", "bert_model")
    if not os.path.isdir(model_path):
        logger.error(f"BERT model not found at {model_path}")
        sys.exit(1)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    model.eval()

    preprocessor = TextPreprocessor()
    cleaned = [preprocessor.clean_text(t) for t in texts]

    all_probs = []
    BATCH_SIZE = 8
    for i in range(0, len(cleaned), BATCH_SIZE):
        batch = cleaned[i : i + BATCH_SIZE]
        encoded = tokenizer(
            batch, max_length=max_len, padding="max_length",
            truncation=True, return_tensors="pt"
        )
        with torch.no_grad():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        all_probs.extend(probs.tolist())

    return np.array(all_probs)


# ─── Plot Functions ───────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, model_name: str):
    """Heatmap of confusion matrix with absolute counts."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Real", "Fake"],
        yticklabels=["Real", "Fake"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name.upper()}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"confusion_matrix_{model_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    logger.info(f"Confusion matrix saved to {path}")


def plot_roc_curve(y_true, y_scores, model_name: str):
    """ROC curve with AUC annotation."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#E53935", lw=2, label=f"ROC AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name.upper()}", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"roc_curve_{model_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    logger.info(f"ROC curve saved to {path}")


def plot_precision_recall_curve(y_true, y_scores, model_name: str):
    """Precision-Recall curve useful when classes are imbalanced."""
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    avg_precision = average_precision_score(y_true, y_scores)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, color="#1565C0", lw=2,
            label=f"Avg Precision = {avg_precision:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve — {model_name.upper()}",
                 fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"pr_curve_{model_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    logger.info(f"PR curve saved to {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_arguments()
    os.makedirs(PLOTS_DIR, exist_ok=True)

    logger.info(f"Loading dataset from {args.data}")
    dataframe = pd.read_csv(args.data).dropna(subset=["text", "label"])
    dataframe["label"] = dataframe["label"].astype(int)

    texts  = dataframe["text"].tolist()
    labels = dataframe["label"].values

    logger.info(f"Running {args.model.upper()} inference on {len(texts):,} reviews...")
    if args.model == "lstm":
        fake_scores = get_lstm_predictions(texts, args.max_len)
    else:
        fake_scores = get_bert_predictions(texts, args.max_len)

    predictions = (fake_scores >= 0.5).astype(int)

    # ── Print Report ──────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print(f"  {args.model.upper()} EVALUATION REPORT")
    print("=" * 55)
    print(classification_report(labels, predictions, target_names=["Real", "Fake"]))

    # ── Generate Plots ────────────────────────────────────────────────
    plot_confusion_matrix(labels, predictions, args.model)
    plot_roc_curve(labels, fake_scores, args.model)
    plot_precision_recall_curve(labels, fake_scores, args.model)

    logger.info(f"\nAll plots saved to {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
