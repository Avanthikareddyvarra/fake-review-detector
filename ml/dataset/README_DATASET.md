# Dataset Download Guide

This directory is intentionally empty in the repository.
Download one or more datasets below and place the CSV file here before training.

---

## Recommended Datasets

### 1. Yelp Fake Review Dataset
- **URL:** https://www.kaggle.com/datasets/vivekgediya/yelp-restaurant-review-dataset
- **Size:** ~380K reviews
- **Columns:** `reviewText` (text), `label` (1=Fake, 0=Real)
- **Column mapping:**
  ```python
  df = df.rename(columns={"reviewText": "text"})
  ```

---

### 2. Amazon Fake Reviews Dataset
- **URL:** https://www.kaggle.com/datasets/lievgarcia/amazon-reviews
- **Size:** ~21K reviews
- **Columns:** `text_` (review text), `label` (CG=Fake, OR=Real)
- **Column mapping:**
  ```python
  df = df.rename(columns={"text_": "text"})
  df["label"] = (df["label"] == "CG").astype(int)  # CG=Fake→1, OR=Real→0
  ```

---

### 3. Deceptive Opinion Spam Corpus (Movie Reviews)
- **URL:** http://myleott.com/op-spam.html  
  Direct: https://cs.cornell.edu/~cs4670/2014fa/projects/deceptive-opinion-spam-corpus.zip
- **Size:** 1,600 reviews (balanced; small but high-quality gold standard)
- **Format:** Positive/negative × truth/deceptive × 8 hotels → 4 CSV files
- **Column mapping:**
  ```python
  # Each file has: polarity, deceptive, hotel, id, text columns
  df["label"] = (df["deceptive"] == "deceptive").astype(int)
  ```

---

## Merging Multiple Datasets

Use this script to merge and balance datasets before training:

```python
import pandas as pd

# Load each dataset (adjust paths as needed)
yelp_df   = pd.read_csv("yelp_reviews.csv")[["text", "label"]]
amazon_df = pd.read_csv("amazon_reviews.csv")[["text", "label"]]

# Concatenate all sources
combined = pd.concat([yelp_df, amazon_df], ignore_index=True)

# Remove nulls and duplicates
combined = combined.dropna(subset=["text", "label"])
combined = combined.drop_duplicates(subset=["text"])
combined["label"] = combined["label"].astype(int)

# Balance classes by undersampling the majority class
real_df = combined[combined["label"] == 0]
fake_df = combined[combined["label"] == 1]
min_size = min(len(real_df), len(fake_df))

balanced = pd.concat([
    real_df.sample(min_size, random_state=42),
    fake_df.sample(min_size, random_state=42),
]).sample(frac=1, random_state=42).reset_index(drop=True)

# Save for training
balanced.to_csv("dataset_balanced.csv", index=False)
print(f"Saved {len(balanced):,} rows ({min_size:,} per class)")
```

---

## Expected Final Format

The CSV file fed to `train_lstm.py` or `train_bert.py` must have exactly these columns:

| Column  | Type   | Description                      |
|---------|--------|----------------------------------|
| `text`  | string | Full review text (raw is fine)   |
| `label` | int    | 0 = Real/Genuine, 1 = Fake/Spam  |

**Training command (after placing dataset here):**
```bash
python ml/train_lstm.py --data ml/dataset/dataset_balanced.csv
```
