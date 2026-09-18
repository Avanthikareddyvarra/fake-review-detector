"""
train_lstm.py — Bidirectional LSTM Training Script

Trains a Bidirectional LSTM model to classify movie/product reviews
as Real (0) or Fake (1). Saves the trained model and tokenizer to
backend/models/ so the Flask API can load them immediately.

Usage:
    python train_lstm.py --data path/to/dataset.csv
    python train_lstm.py --data dataset.csv --epochs 20 --batch-size 64

WHY LSTM over simpler models: LSTMs capture long-range dependencies in
review text (e.g. "would have been great if not...") that TF-IDF + logistic
regression misses. The bidirectional variant reads context from both
directions, which is especially helpful for nuanced sentiment.
"""

import os
import sys
import argparse
import pickle
import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures without display
import matplotlib.pyplot as plt

# ─── Setup ────────────────────────────────────────────────────────────────────

# Ensure imports work whether run from ml/ or the project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)

from preprocessor import TextPreprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Argument Parsing ─────────────────────────────────────────────────────────

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train Bidirectional LSTM for fake review detection"
    )
    parser.add_argument(
        "--data", required=True,
        help="Path to CSV file with 'text' and 'label' columns (0=Real, 1=Fake)"
    )
    parser.add_argument(
        "--epochs", type=int, default=15,
        help="Maximum training epochs (EarlyStopping may halt earlier)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Mini-batch size for SGD"
    )
    parser.add_argument(
        "--max-len", type=int, default=200,
        help="Maximum token sequence length (shorter reviews padded)"
    )
    parser.add_argument(
        "--vocab-size", type=int, default=20000,
        help="Maximum vocabulary size for the Keras Tokenizer"
    )
    return parser.parse_args()

# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load CSV and validate required columns. Handles common issues:
    - Missing 'text' or 'label' columns → clear error message
    - NaN values → dropped with warning
    - Duplicate rows → deduplicated since duplicates can inflate metrics
    """
    logger.info(f"Loading dataset from: {csv_path}")

    if not os.path.exists(csv_path):
        logger.error(f"Dataset file not found: {csv_path}")
        logger.error("See ml/dataset/README_DATASET.md for download instructions.")
        sys.exit(1)

    dataframe = pd.read_csv(csv_path)

    if "text" not in dataframe.columns or "label" not in dataframe.columns:
        # Try to auto-remap common column name variations
        col_map = {}
        for col in dataframe.columns:
            lower_col = col.lower()
            if "review" in lower_col or "text" in lower_col or "content" in lower_col:
                col_map[col] = "text"
            elif "label" in lower_col or "fake" in lower_col or "class" in lower_col:
                col_map[col] = "label"
        if len(col_map) >= 2:
            dataframe = dataframe.rename(columns=col_map)
            logger.warning(f"Auto-mapped columns: {col_map}")
        else:
            logger.error(
                f"Dataset must have 'text' and 'label' columns. "
                f"Found: {list(dataframe.columns)}"
            )
            sys.exit(1)

    original_length = len(dataframe)
    dataframe = dataframe.dropna(subset=["text", "label"])
    dataframe = dataframe.drop_duplicates(subset=["text"])
    dataframe["label"] = dataframe["label"].astype(int)

    removed = original_length - len(dataframe)
    logger.info(f"Loaded {len(dataframe):,} rows ({removed:,} removed as NaN/duplicate)")

    # Print class distribution so we can spot imbalance before training
    class_counts = dataframe["label"].value_counts()
    logger.info(f"Class distribution:\n  Real (0): {class_counts.get(0, 0):,}\n  Fake (1): {class_counts.get(1, 0):,}")

    logger.info(f"\nSample rows:\n{dataframe[['text', 'label']].sample(min(5, len(dataframe))).to_string()}\n")

    return dataframe

# ─── Model Architecture ───────────────────────────────────────────────────────

def build_lstm_model(vocab_size: int, max_len: int):
    """
    Build the Bidirectional LSTM architecture.

    Architecture choices:
    - Embedding(128d): learns dense word representations from training data.
      Using 128d instead of pretrained GloVe keeps the model self-contained.
    - SpatialDropout1D(0.3): drops entire feature maps, better for text than
      vanilla Dropout because it removes correlated time steps.
    - Bidirectional LSTM (return_sequences=True): captures context from
      both directions; 128 units in each direction = 256 effective units.
    - Second Bidirectional LSTM: learns higher-level sequential patterns.
    - Dense(64) + BatchNorm: non-linear classification with stable gradients.
    - Dense(1, sigmoid): binary output — fake probability.
    """
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Embedding, SpatialDropout1D, Bidirectional, LSTM,
        Dense, Dropout, BatchNormalization,
    )

    model = Sequential([
        Embedding(vocab_size, 128, input_length=max_len),
        SpatialDropout1D(0.3),
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.3),
        Bidirectional(LSTM(64)),
        Dropout(0.3),
        Dense(64, activation="relu"),
        BatchNormalization(),
        Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    model.summary(print_fn=logger.info)
    return model

# ─── Training Plot ────────────────────────────────────────────────────────────

def plot_training_curves(history, output_path: str):
    """
    Save training and validation curves as PNG.
    Useful for diagnosing overfitting (train loss ↓ while val loss ↑).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("LSTM Training Curves", fontsize=14, fontweight="bold")

    # Loss
    axes[0].plot(history.history["loss"], label="Train Loss", color="#E53935")
    axes[0].plot(history.history["val_loss"], label="Val Loss", color="#1565C0")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(history.history["accuracy"], label="Train Acc", color="#E53935")
    axes[1].plot(history.history["val_accuracy"], label="Val Acc", color="#1565C0")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"Training curves saved to {output_path}")

# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_and_report(model, x_test, y_test):
    """
    Run full evaluation on the held-out test set and print metrics.
    WHY hold out a separate test set: validation data is used for early
    stopping/LR scheduling, so it influences training. The test set must
    be completely unseen for honest evaluation.
    """
    from sklearn.metrics import (
        classification_report, confusion_matrix, roc_auc_score, f1_score
    )

    y_pred_proba = model.predict(x_test, verbose=0).flatten()
    y_pred = (y_pred_proba >= 0.5).astype(int)

    print("\n" + "=" * 55)
    print("  FINAL TEST SET EVALUATION")
    print("=" * 55)
    print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))

    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("=" * 55)

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    import tensorflow as tf
    from sklearn.model_selection import train_test_split

    args = parse_arguments()

    # Output paths
    output_model_path = os.path.join(BACKEND_DIR, "models", "model_lstm.h5")
    output_tokenizer_path = os.path.join(BACKEND_DIR, "models", "tokenizer.pkl")
    output_curves_path = os.path.join(SCRIPT_DIR, "training_curves.png")
    os.makedirs(os.path.join(BACKEND_DIR, "models"), exist_ok=True)

    # ── Load and Preprocess Data ─────────────────────────────────────
    dataframe = load_dataset(args.data)
    preprocessor = TextPreprocessor(tokenizer_path=output_tokenizer_path)

    logger.info("Cleaning text and removing stopwords...")
    dataframe["clean_text"] = dataframe["text"].apply(
        lambda raw: preprocessor.remove_stopwords(preprocessor.clean_text(raw))
    )
    dataframe = dataframe[dataframe["clean_text"].str.len() > 0]

    texts = dataframe["clean_text"].tolist()
    labels = dataframe["label"].values

    # ── Tokenize ─────────────────────────────────────────────────────
    logger.info("Fitting tokenizer and padding sequences...")
    padded_sequences = preprocessor.tokenize_for_lstm(
        texts, max_len=args.max_len, fit=True
    )

    # ── Train/Val/Test Split (70 / 15 / 15) ──────────────────────────
    x_trainval, x_test, y_trainval, y_test = train_test_split(
        padded_sequences, labels, test_size=0.15, random_state=42, stratify=labels
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval, y_trainval, test_size=0.15 / 0.85, random_state=42, stratify=y_trainval
    )

    logger.info(
        f"Split: train={len(x_train):,}  val={len(x_val):,}  test={len(x_test):,}"
    )

    # ── Build Model ───────────────────────────────────────────────────
    model = build_lstm_model(
        vocab_size=args.vocab_size + 1,  # +1 for the OOV token
        max_len=args.max_len
    )

    # ── Callbacks ─────────────────────────────────────────────────────
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,  # Roll back to best epoch weights
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=output_model_path,
            monitor="val_loss",
            save_best_only=True,      # Only save when val_loss improves
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,               # Halve LR on plateau
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # ── Train ─────────────────────────────────────────────────────────
    logger.info(f"Starting training for up to {args.epochs} epochs...")
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Post-training ─────────────────────────────────────────────────
    plot_training_curves(history, output_curves_path)
    evaluate_and_report(model, x_test, y_test)

    logger.info(f"Model saved to {output_model_path}")
    logger.info(f"Tokenizer saved to {output_tokenizer_path}")
    logger.info("Training complete. Start the backend: python backend/app.py")


if __name__ == "__main__":
    main()
