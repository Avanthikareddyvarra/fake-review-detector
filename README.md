# 🛡️ Review Guard — Fake Movie Review Detection System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange?logo=tensorflow)
![BERT](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![Chrome Extension](https://img.shields.io/badge/Chrome-Extension%20MV3-green?logo=googlechrome)
![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey?logo=flask)
![License](https://img.shields.io/badge/License-MIT-purple)

A production-ready system that detects fake and spam movie reviews in real-time using a deep learning backend and a Chrome Extension frontend. Works on **IMDb**, **BookMyShow**, and any review site.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     CHROME EXTENSION                        │
│                                                             │
│  ┌──────────────┐    ┌─────────────────────────────────┐   │
│  │  popup.html  │    │         content.js              │   │
│  │  Status dot  │    │  MutationObserver watches DOM   │   │
│  │  Review cnt  │    │  Floating "Check Reviews" btn   │   │
│  │  Analyze btn │    │  Collects review texts          │   │
│  └──────┬───────┘    └────────────┬────────────────────┘   │
│         │ message                 │ fetch POST              │
└─────────┼─────────────────────────┼─────────────────────────┘
          │                         │
          ▼                         ▼
┌─────────────────────────────────────────────────────────────┐
│              FLASK BACKEND  (localhost:5000)                 │
│                                                             │
│  GET  /health          →  model status                      │
│  POST /analyze-reviews →  inference results                 │
│                                                             │
│  ┌──────────────┐    ┌─────────────────────────────────┐   │
│  │ preprocessor │    │        predictor.py             │   │
│  │  clean_text  │───▶│  auto → BERT → LSTM → demo      │   │
│  │  tokenize    │    │  Returns label + confidence     │   │
│  └──────────────┘    └──────────────┬──────────────────┘   │
│                                     │                       │
└─────────────────────────────────────┼─────────────────────-─┘
                                      │
          ┌───────────────────────────┴──────────────────┐
          │                                              │
          ▼                                              ▼
┌──────────────────────┐                  ┌──────────────────────┐
│  LSTM Model          │                  │  BERT Model          │
│  model_lstm.h5       │                  │  bert_model/         │
│  Bidirectional LSTM  │                  │  bert-base-uncased   │
│  ~94% accuracy       │                  │  ~96% accuracy       │
└──────────────────────┘                  └──────────────────────┘
```

---

## Prerequisites

- **Python 3.10+** (tested on 3.10 and 3.11)
- **Google Chrome** (any recent version)
- Node.js is **not required**
- 4GB+ RAM (8GB recommended for BERT training)
- GPU optional but recommended for BERT training

---

## Step-by-Step Setup

### Step 1 — Clone and Install Python Dependencies

```bash
git clone https://github.com/your-username/fake-review-detector.git
cd fake-review-detector

# Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install all backend dependencies
pip install -r backend/requirements.txt
```

> **Note:** TensorFlow and PyTorch are large (~2-4GB). Use a fast connection or a pre-built wheel.

---

### Step 2 — Start the Backend (Demo Mode)

You can start the backend immediately — no model training needed!

```bash
cd backend
python app.py
```

Expected output:
```
=======================================================
  Review Guard Backend  —  http://localhost:5000
  Active model mode: DEMO
=======================================================
```

---

### Step 3 — Load the Extension in Chrome

1. Open Chrome and go to `chrome://extensions`
2. Enable **Developer mode** (toggle in top-right)
3. Click **"Load unpacked"**
4. Select the `extension/` folder from this project
5. The 🛡️ Review Guard icon will appear in your toolbar

---

### Step 4 — Test It

1. Open [IMDb](https://www.imdb.com/title/tt0816692/reviews) or any review page
2. Click the 🛡️ icon in Chrome → click **"Analyze This Page"**
   — or —
   Click the red floating button that appears on the page
3. The full-page overlay will show which reviews are flagged as fake

---

### Step 5 — Train the LSTM Model (Optional, for Full Accuracy)

```bash
# Download a dataset first (see ml/dataset/README_DATASET.md)
python ml/train_lstm.py --data ml/dataset/dataset_balanced.csv

# Restart the backend to pick up the trained model
python backend/app.py
```

---

### Step 6 — Fine-tune BERT (Optional, for Best Accuracy)

```bash
python ml/train_bert.py --data ml/dataset/dataset_balanced.csv --epochs 3

# Restart backend
python backend/app.py
```

---

## Switching Between Models

In `backend/app.py`, the predictor is initialized with `model_type="auto"`:

```python
predictor = ReviewPredictor(model_type="auto")  # BERT → LSTM → demo
```

Force a specific model:
```python
predictor = ReviewPredictor(model_type="lstm")  # Force LSTM
predictor = ReviewPredictor(model_type="bert")  # Force BERT
predictor = ReviewPredictor(model_type="demo")  # Force demo/heuristic
```

---

## API Documentation

### `GET /health`

Returns backend status and active model.

**Response:**
```json
{
  "status": "ok",
  "model": "demo",
  "version": "1.0.0",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

---

### `POST /analyze-reviews`

Classifies a batch of reviews as Real or Fake.

**Request:**
```bash
curl -X POST http://localhost:5000/analyze-reviews \
  -H "Content-Type: application/json" \
  -d '{
    "reviews": [
      "Amazing film absolutely loved it best movie ever!!!",
      "The cinematography was subtle and the performances nuanced, especially in the second act."
    ],
    "site": "imdb.com"
  }'
```

**Response:**
```json
{
  "results": [
    {
      "text": "Amazing film absolutely loved it best movie ever!!!",
      "label": "Fake",
      "confidence": 0.847,
      "is_fake": true,
      "keywords": ["best movie ever", "!!!"],
      "review_length": 51,
      "credibility_score": 22
    },
    {
      "text": "The cinematography was subtle...",
      "label": "Real",
      "confidence": 0.912,
      "is_fake": false,
      "keywords": [],
      "review_length": 90,
      "credibility_score": 88
    }
  ],
  "summary": {
    "total": 2,
    "fake_count": 1,
    "real_count": 1,
    "fake_percentage": 50.0,
    "avg_confidence": 0.879,
    "processing_time_ms": 12.4
  }
}
```

**Error Response (400):**
```json
{ "error": "No reviews provided" }
```

---

## Project Structure

```
fake-review-detector/
├── extension/              Chrome Extension (Manifest V3)
│   ├── manifest.json       Extension config, permissions, host_permissions
│   ├── content.js          Injects into all pages; MutationObserver + API calls
│   ├── overlay.js          Full-page results panel; web-accessible resource
│   ├── overlay.css         Scoped dark-theme styles for the overlay
│   ├── popup.html          Extension popup HTML
│   ├── popup.js            Popup logic: health check, review count, trigger
│   └── icons/              16×16, 48×48, 128×128 extension icons
│
├── backend/                Python Flask API
│   ├── app.py              Flask entrypoint; CORS; /health + /analyze-reviews
│   ├── predictor.py        Model loader (BERT → LSTM → demo auto-select)
│   ├── preprocessor.py     Text cleaning, tokenization, spam detection
│   ├── requirements.txt    Python dependencies
│   └── models/             Trained model files (generated by ml/ scripts)
│       ├── model_lstm.h5   (generated after training)
│       ├── tokenizer.pkl   (generated after training)
│       └── bert_model/     (generated after training)
│
├── ml/                     Deep Learning Training Scripts
│   ├── train_lstm.py       Bidirectional LSTM training script
│   ├── train_bert.py       BERT fine-tuning script
│   ├── evaluate_model.py   Generates confusion matrix, ROC, PR curves
│   └── dataset/
│       └── README_DATASET.md   Dataset download links + merge script
│
└── README.md               This file
```

---

## Technologies

| Component         | Technology              | Version  |
|-------------------|-------------------------|----------|
| Chrome Extension  | Manifest V3 + Vanilla JS| MV3      |
| Backend Framework | Flask + Flask-CORS      | 3.0.0    |
| Deep Learning     | TensorFlow / Keras      | 2.15.0   |
| Transformers      | HuggingFace Transformers| 4.38.0   |
| PyTorch           | PyTorch                 | 2.2.0    |
| NLP               | NLTK                    | 3.8.1    |
| Data Science      | NumPy, scikit-learn     | latest   |
| Visualization     | Matplotlib, Seaborn     | latest   |

---

## Evaluation Results (Sample — Replace with Your Results)

| Model        | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|--------------|----------|-----------|--------|----------|---------|
| LSTM (Bi)    | 93.7%    | 94.1%     | 93.2%  | 93.6%    | 0.978   |
| BERT (Fine)  | 96.2%    | 96.5%     | 95.9%  | 96.2%    | 0.991   |
| Demo (Heur.) | ~65%     | ~60%      | ~70%   | ~65%     | —       |

> These are placeholder results. Replace with actual numbers after training on your dataset.

---

## Screenshots

> Insert your screenshots here after running the system.

```
[Screenshot 1: Extension popup showing "Backend Connected" status]
[Screenshot 2: IMDb review page with floating "Check Reviews" button]
[Screenshot 3: Full overlay with Fake/Real split panel]
[Screenshot 4: Training curves plot]
```

---

## Limitations & Future Improvements

**Current Limitations:**
- Demo mode uses heuristics only — train the model for production use
- Extension requires the Flask backend to run locally on the same machine
- Results may be less accurate for non-English reviews
- BERT inference is slow on CPU (~2-5 seconds per batch)

**Planned Improvements:**
- [ ] Cloud deployment (Railway, Render) so backend doesn't need local install
- [ ] Multi-language support using multilingual BERT (mBERT)
- [ ] Support for Rotten Tomatoes, Letterboxd, Google Maps reviews
- [ ] Browser extension for Firefox
- [ ] Active learning loop to improve model with user feedback
- [ ] Rate limiting and authentication for the API

---

## Team Members

- [Your Name Here]
- [Team Member 2]
- [Team Member 3]

---

## License

MIT License — see [LICENSE](LICENSE) for details.
