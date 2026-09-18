"""
train_bert.py — BERT Fine-tuning Script

Fine-tunes bert-base-uncased for binary fake review classification.
Saves the model in HuggingFace format to backend/models/bert_model/
so it can be loaded with from_pretrained() for inference.

Usage:
    python train_bert.py --data path/to/dataset.csv
    python train_bert.py --data dataset.csv --epochs 3 --batch-size 8

WHY BERT over LSTM: BERT has bidirectional attention across the entire
review at once (not just sequential context), making it significantly
better at catching subtle linguistic patterns that indicate deception.
The trade-off is much higher compute — expect 10-30 minutes per epoch
on a GPU, hours on CPU.
"""

import os
import sys
import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup,
)

# ─── Setup ────────────────────────────────────────────────────────────────────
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

BERT_MODEL_NAME = "bert-base-uncased"


# ─── Dataset Class ────────────────────────────────────────────────────────────

class ReviewDataset(Dataset):
    """
    PyTorch Dataset wrapping tokenized review tensors.
    WHY a custom Dataset: DataLoader requires this interface for
    batching, shuffling, and parallel data loading.
    """

    def __init__(self, encodings: dict, labels: list):
        self.input_ids      = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.token_type_ids = encodings.get("token_type_ids",
                               torch.zeros_like(encodings["input_ids"]))
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index: int):
        return {
            "input_ids":      self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "token_type_ids": self.token_type_ids[index],
            "labels":         self.labels[index],
        }


# ─── Argument Parsing ─────────────────────────────────────────────────────────

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Fine-tune BERT for fake review detection"
    )
    parser.add_argument(
        "--data", required=True,
        help="Path to CSV file with 'text' and 'label' columns"
    )
    parser.add_argument("--epochs",     type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len",    type=int, default=128)
    parser.add_argument("--lr",         type=float, default=2e-5)
    return parser.parse_args()


# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_dataset(csv_path: str) -> pd.DataFrame:
    logger.info(f"Loading dataset from: {csv_path}")

    if not os.path.exists(csv_path):
        logger.error(f"Dataset not found: {csv_path}")
        sys.exit(1)

    dataframe = pd.read_csv(csv_path)
    dataframe = dataframe.dropna(subset=["text", "label"])
    dataframe = dataframe.drop_duplicates(subset=["text"])
    dataframe["label"] = dataframe["label"].astype(int)

    class_counts = dataframe["label"].value_counts()
    logger.info(
        f"Loaded {len(dataframe):,} rows — "
        f"Real: {class_counts.get(0,0):,}  Fake: {class_counts.get(1,0):,}"
    )
    return dataframe


# ─── Training Loop ────────────────────────────────────────────────────────────

def train_epoch(model, data_loader, optimizer, scheduler, device):
    """
    One full pass over the training data.
    Returns average loss for the epoch.
    """
    model.train()
    total_loss = 0.0

    for batch_index, batch in enumerate(data_loader):
        optimizer.zero_grad()  # Clear gradients from previous step

        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        loss = outputs.loss
        loss.backward()  # Compute gradients

        # Gradient clipping prevents exploding gradients common in BERT fine-tuning
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        if (batch_index + 1) % 50 == 0:
            logger.info(
                f"  Batch {batch_index + 1}/{len(data_loader)} "
                f"— Loss: {loss.item():.4f}"
            )

    return total_loss / len(data_loader)


def evaluate(model, data_loader, device):
    """Run inference on val/test set and return loss + predictions."""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in data_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            total_loss += outputs.loss.item()
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(data_loader)
    return avg_loss, np.array(all_preds), np.array(all_labels)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_arguments()

    output_dir = os.path.join(BACKEND_DIR, "models", "bert_model")
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # ── Load Data ─────────────────────────────────────────────────────
    dataframe = load_dataset(args.data)
    preprocessor = TextPreprocessor()

    # BERT uses its own tokenizer — only apply HTML/URL cleaning, not stopword removal
    logger.info("Cleaning texts (keeping stopwords for BERT)...")
    dataframe["clean_text"] = dataframe["text"].apply(preprocessor.clean_text)

    texts  = dataframe["clean_text"].tolist()
    labels = dataframe["label"].tolist()

    # ── Split ─────────────────────────────────────────────────────────
    x_trainval, x_test, y_trainval, y_test = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval, y_trainval,
        test_size=0.15 / 0.85,
        random_state=42,
        stratify=y_trainval,
    )
    logger.info(f"Split — train: {len(x_train):,}  val: {len(x_val):,}  test: {len(x_test):,}")

    # ── Tokenize ──────────────────────────────────────────────────────
    logger.info(f"Loading tokenizer: {BERT_MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)

    def tokenize_batch(text_list):
        return tokenizer(
            text_list,
            max_length=args.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

    logger.info("Tokenizing datasets...")
    train_encodings = tokenize_batch(x_train)
    val_encodings   = tokenize_batch(x_val)
    test_encodings  = tokenize_batch(x_test)

    train_dataset = ReviewDataset(train_encodings, y_train)
    val_dataset   = ReviewDataset(val_encodings,   y_val)
    test_dataset  = ReviewDataset(test_encodings,  y_test)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size)
    test_loader  = DataLoader(test_dataset,  batch_size=args.batch_size)

    # ── Model & Optimizer ─────────────────────────────────────────────
    logger.info(f"Loading {BERT_MODEL_NAME} for sequence classification...")
    model = BertForSequenceClassification.from_pretrained(
        BERT_MODEL_NAME, num_labels=2
    )
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01
    )

    total_training_steps = len(train_loader) * args.epochs
    warmup_steps = int(0.10 * total_training_steps)  # 10% warmup

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    # ── Training ──────────────────────────────────────────────────────
    best_val_loss = float("inf")

    for epoch_num in range(1, args.epochs + 1):
        logger.info(f"\n{'─'*40}\nEpoch {epoch_num}/{args.epochs}\n{'─'*40}")

        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_preds, val_labels = evaluate(model, val_loader, device)

        logger.info(f"Train Loss: {train_loss:.4f}  |  Val Loss: {val_loss:.4f}")
        logger.info(
            f"\nValidation Report:\n"
            f"{classification_report(val_labels, val_preds, target_names=['Real','Fake'])}"
        )

        # Save the checkpoint that achieves the best validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            logger.info(f"✓ Best model saved to {output_dir}")

    # ── Final Test Evaluation ─────────────────────────────────────────
    logger.info("\n" + "=" * 55)
    logger.info("  FINAL TEST EVALUATION")
    logger.info("=" * 55)
    _, test_preds, test_labels = evaluate(model, test_loader, device)
    print(classification_report(test_labels, test_preds, target_names=["Real", "Fake"]))

    logger.info(f"\nBERT model saved to: {output_dir}")
    logger.info("Start backend: python backend/app.py")


if __name__ == "__main__":
    main()
