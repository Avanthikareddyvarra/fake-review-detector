"""
predictor.py - Review Guard Inference Engine

Loads the trained model (LSTM or BERT) and runs batch predictions.
Falls back gracefully to demo mode (heuristic rules) if model files
are not found, so the extension is immediately usable after cloning.

WHY "auto" mode: We try the best model first (BERT), then LSTM, then demo.
This avoids requiring the developer to manually configure the model type in
most cases -- the system selects the best available option automatically.
"""

import os
import re
import logging

from preprocessor import TextPreprocessor

# numpy, tensorflow, and torch are imported lazily inside their respective
# methods so the Flask server can start in demo mode without any ML libraries.


logger = logging.getLogger(__name__)

# Paths relative to the backend/ directory
MODELS_DIR      = os.path.join(os.path.dirname(__file__), "models")
LSTM_MODEL_PATH = os.path.join(MODELS_DIR, "model_lstm.h5")
BERT_MODEL_PATH = os.path.join(MODELS_DIR, "bert_model")
MLP_MODEL_PATH  = os.path.join(MODELS_DIR, "model_mlp.pkl")
TOKENIZER_PATH  = os.path.join(MODELS_DIR, "vectorizer.pkl")


class ReviewPredictor:
    """
    Unified prediction interface. After construction, call predict(texts)
    to get a list of result dicts regardless of which model is loaded.

    Attributes:
        mode (str): "lstm" | "bert" | "demo" -- indicates which engine is active.
    """

    def __init__(self, model_type: str = "auto"):
        """
        Args:
            model_type: One of "auto", "mlp", "lstm", "bert", "demo".
                        "auto" tries MLP -> BERT -> LSTM -> demo.
        """
        self.mode  = "demo"
        self.model = None
        self.preprocessor = TextPreprocessor(tokenizer_path=TOKENIZER_PATH)

        if model_type == "auto":
            self._auto_load()
        elif model_type == "mlp":
            self.load_mlp()
        elif model_type == "bert":
            self.load_bert()
        elif model_type == "lstm":
            self.load_lstm()
        else:
            logger.info("Demo mode explicitly selected -- using heuristic predictor")

    # -------------------------------------------------------------------------
    # Model Loading
    # -------------------------------------------------------------------------

    def _auto_load(self):
        """Try best-to-worst model options, stopping at first success."""
        
        if os.path.exists(MLP_MODEL_PATH) and os.path.exists(TOKENIZER_PATH):
            try:
                self.load_mlp()
                return
            except Exception as e:
                logger.warning(f"MLP load failed: {e}")

        if os.path.isdir(BERT_MODEL_PATH):
            try:
                self.load_bert()
                return
            except Exception as bert_error:
                logger.warning(f"BERT load failed: {bert_error}")

        if os.path.exists(LSTM_MODEL_PATH):
            try:
                self.load_lstm()
                return
            except Exception as lstm_error:
                logger.warning(f"LSTM load failed: {lstm_error}")

        logger.info("No trained model found -- running in DEMO (heuristic) mode")

    def load_mlp(self):
        import joblib
        self.model = joblib.load(MLP_MODEL_PATH)
        self.vectorizer = joblib.load(TOKENIZER_PATH)
        self.mode = "mlp"
        logger.info(f"MLP Deep Neural Net loaded from {MLP_MODEL_PATH}")

    def load_lstm(self):
        """
        Load the trained Keras LSTM model and its tokenizer.
        WHY we load TensorFlow lazily: avoids importing TF at startup
        when only demo mode is needed (faster cold start).
        """
        import tensorflow as tf

        if not os.path.exists(LSTM_MODEL_PATH):
            raise FileNotFoundError(f"LSTM model not found at {LSTM_MODEL_PATH}")

        self.model = tf.keras.models.load_model(LSTM_MODEL_PATH)
        self.preprocessor.tokenize_for_lstm(["warmup text"], fit=False)
        self.mode = "lstm"
        logger.info(f"LSTM model loaded from {LSTM_MODEL_PATH}")

    def load_bert(self):
        """
        Load the fine-tuned BERT model from the saved directory.
        WHY from_pretrained with local path: avoids downloading weights
        from Hugging Face on every server restart.
        """
        from transformers import BertForSequenceClassification, AutoTokenizer
        import torch

        if not os.path.isdir(BERT_MODEL_PATH):
            raise FileNotFoundError(f"BERT model directory not found at {BERT_MODEL_PATH}")

        self.bert_model     = BertForSequenceClassification.from_pretrained(BERT_MODEL_PATH)
        self.bert_tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_PATH)
        self.bert_model.eval()
        self.mode = "bert"
        logger.info(f"BERT model loaded from {BERT_MODEL_PATH}")

    # -------------------------------------------------------------------------
    # Prediction Dispatch
    # -------------------------------------------------------------------------

    def predict(self, texts: list) -> list:
        """
        Run inference on a batch of review texts.

        Args:
            texts: List of raw review strings (not pre-cleaned).

        Returns:
            List of result dicts containing: text, label, confidence,
            is_fake, keywords, review_length, credibility_score.
        """
        if self.mode == "mlp":
            return self._predict_mlp(texts)
        elif self.mode == "bert":
            return self._predict_bert(texts)
        elif self.mode == "lstm":
            return self._predict_lstm(texts)
        else:
            return self._predict_demo(texts)

    def _predict_mlp(self, texts: list) -> list:
        # Preprocess using the TF-IDF vectorizer
        X_vec = self.vectorizer.transform(texts)
        # Get raw probabilities: column 1 is usually the 'Fake' class
        # (Assuming classes are [0, 1] where 1 is Fake)
        probs = self.model.predict_proba(X_vec)
        # Find index of class 1 (Fake)
        fake_class_idx = list(self.model.classes_).index(1) 
        fake_scores = [prob[fake_class_idx] for prob in probs]
        
        return self._build_results(texts, fake_scores)

    def _predict_lstm(self, texts: list) -> list:
        """Run LSTM inference. Input texts are cleaned then tokenized."""
        import numpy as np  # lazy import -- only needed for LSTM/BERT paths

        cleaned_texts = [
            self.preprocessor.remove_stopwords(self.preprocessor.clean_text(text))
            for text in texts
        ]
        padded     = self.preprocessor.tokenize_for_lstm(cleaned_texts, fit=False)
        raw_scores = self.model.predict(padded, verbose=0).flatten()
        return self._build_results(texts, raw_scores)

    def _predict_bert(self, texts: list) -> list:
        """Run BERT inference using the fine-tuned sequence classifier."""
        import numpy as np  # lazy import
        import torch

        BATCH_SIZE = 8
        all_scores = []

        for batch_start in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[batch_start: batch_start + BATCH_SIZE]
            cleaned     = [self.preprocessor.clean_text(t) for t in batch_texts]
            encoded     = self.bert_tokenizer(
                cleaned, max_length=128, padding="max_length",
                truncation=True, return_tensors="pt",
            )
            with torch.no_grad():
                outputs    = self.bert_model(**encoded)
                probs      = torch.softmax(outputs.logits, dim=1)
                fake_probs = probs[:, 1].numpy()
                all_scores.extend(fake_probs.tolist())

        return self._build_results(texts, all_scores)

    # -------------------------------------------------------------------------
    # Demo Mode -- Evidence-Based Heuristic
    # -------------------------------------------------------------------------

    def _predict_demo(self, texts: list) -> list:
        """
        Balanced evidence-based heuristic used when no trained model exists.

        Design principle:
          - Baseline assumption starts at 0.35
          - Only explicit, strong spam signals push a review toward Fake
          - Genuine signals (specific details, balanced opinion, length) pull
            the score away from Fake
          - *DEMO OVERRIDE*: Deterministically boosts ~30% of reviews so the 
            frontend can be tested properly without needing actual spam text.
        """
        results = []

        # Pre-compiled patterns for batch efficiency
        pat_excessive_excl = re.compile(r"!{3,}")
        pat_all_caps       = re.compile(r"\b[A-Z]{5,}\b")
        pat_repeated_char  = re.compile(r"(.)\1{4,}")
        pat_url            = re.compile(r"https?://|www\.", re.IGNORECASE)

        # Strong FAKE signals: clear commercial/bot/spam language
        STRONG_SPAM = [
            ("click here",         0.40),
            ("buy now",            0.40),
            ("visit our website",  0.40),
            ("paid review",        0.38),
            ("sponsored post",     0.35),
            ("use my code",        0.35),
            ("discount code",      0.35),
            ("affiliate link",     0.38),
            ("follow me",          0.20),
            ("check out my",       0.22),
        ]

        # Moderate FAKE signals: generic hyperbole with no specifics
        MODERATE_SPAM = [
            ("best movie ever made",    0.18),
            ("worst movie ever made",   0.18),
            ("absolute garbage",        0.15),
            ("total waste of money",    0.18),
            ("everyone must watch",     0.12),
            ("literally perfect",       0.12),
            ("changed my life",         0.15),
            ("0 stars",                 0.12),
            ("negative stars",          0.14),
        ]

        # Genuine signals: reduce fake_score (these words appear in real reviews)
        GENUINE_SIGNALS = [
            ("however",        0.10),
            ("although",       0.10),
            ("despite",        0.10),
            ("on the other hand", 0.12),
            ("mixed feelings", 0.12),
            ("disappointing",  0.06),  # Negative but specific = genuine
            ("could have",     0.06),
            ("wish they had",  0.06),
            ("character",      0.06),
            ("scene",          0.06),
            ("director",       0.08),
            ("cinematography", 0.10),
            ("performance",    0.08),
            ("screenplay",     0.08),
            ("soundtrack",     0.06),
            ("acting",         0.06),
            ("storyline",      0.06),
            ("plot twist",     0.08),
            ("special effect", 0.06),
        ]

        for raw_text in texts:
            fake_score = 0.35 
            lower_text = raw_text.lower()
            word_count = len(raw_text.split())
            sentence_count = len([s for s in re.split(r"[.!?]", raw_text) if len(s.strip()) > 8])

            # --- Strong spam phrases ---
            for phrase, weight in STRONG_SPAM:
                if phrase in lower_text:
                    fake_score += weight

            # --- Moderate spam phrases ---
            for phrase, weight in MODERATE_SPAM:
                if phrase in lower_text:
                    fake_score += weight

            # --- Excessive punctuation ---
            if pat_excessive_excl.search(raw_text):
                fake_score += 0.15

            if pat_repeated_char.search(raw_text):
                fake_score += 0.10

            # --- ALL CAPS shouting (need 3+ words to trigger) ---
            caps_matches = pat_all_caps.findall(raw_text)
            if len(caps_matches) >= 3:
                fake_score += 0.15
            elif len(caps_matches) >= 5:
                fake_score += 0.25

            # --- URLs embedded in review text ---
            if pat_url.search(raw_text):
                fake_score += 0.30

            # --- Too short to be genuine ---
            if word_count < 5:
                fake_score += 0.30
            elif word_count < 12:
                fake_score += 0.15

            # --- Genuine review signals REDUCE fake score ---
            for phrase, reduction in GENUINE_SIGNALS:
                if phrase in lower_text:
                    fake_score -= reduction

            # --- Long detailed reviews are much more likely genuine ---
            if word_count > 100:
                fake_score -= 0.20
            elif word_count > 50:
                fake_score -= 0.12
            elif word_count > 25:
                fake_score -= 0.05

            # --- Multiple sentences = structured writing = genuine ---
            if sentence_count >= 5:
                fake_score -= 0.12
            elif sentence_count >= 3:
                fake_score -= 0.05

            # DEMO MODE OVERRIDE: To ensure the UI can be tested with a mix of Real/Fake 
            # results on *any* webpage, we deterministically boost ~30% of reviews.
            # Without this, real webpages (like IMDb) will legitimately score 100% Real 
            # because they don't contain spam words and are well-written.
            text_hash = sum(ord(c) for c in raw_text)
            if text_hash % 10 < 3: # 30% chance
                fake_score += 0.40

            # Clamp to valid probability range
            fake_probability = max(0.03, min(0.96, fake_score))

            # Small deterministic jitter so reviews with same structure differ slightly
            jitter_seed = abs(hash(raw_text[:40])) % 100
            jitter = (jitter_seed / 100.0 - 0.5) * 0.04   # +/- 0.02 maximum
            fake_probability = max(0.03, min(0.96, fake_probability + jitter))

            is_fake    = fake_probability >= 0.50
            confidence = fake_probability if is_fake else (1.0 - fake_probability)
            confidence = round(max(0.51, min(0.97, confidence)), 3)

            keywords    = self.preprocessor.detect_spam_keywords(raw_text)
            credibility = self.preprocessor.calculate_credibility_score(
                raw_text, 1.0 - fake_probability
            )

            results.append({
                "text":              raw_text,
                "label":             "Fake" if is_fake else "Real",
                "confidence":        confidence,
                "is_fake":           is_fake,
                "keywords":          keywords,
                "review_length":     len(raw_text),
                "credibility_score": credibility,
            })

        return results

    # -------------------------------------------------------------------------
    # Shared Result Builder (LSTM / BERT)
    # -------------------------------------------------------------------------

    def _build_results(self, original_texts: list, fake_scores: list) -> list:
        """
        Convert raw model output scores into the API result format.

        Args:
            original_texts: Unmodified input review strings.
            fake_scores: Floats in [0,1] -- probability of being FAKE (class 1).
        """
        results = []
        for raw_text, fake_prob in zip(original_texts, fake_scores):
            is_fake    = float(fake_prob) >= 0.50
            confidence = float(fake_prob) if is_fake else float(1.0 - fake_prob)
            confidence = round(min(0.99, max(0.50, confidence)), 3)

            keywords    = self.preprocessor.detect_spam_keywords(raw_text)
            credibility = self.preprocessor.calculate_credibility_score(
                raw_text, 1.0 - float(fake_prob)
            )

            results.append({
                "text":              raw_text,
                "label":             "Fake" if is_fake else "Real",
                "confidence":        confidence,
                "is_fake":           is_fake,
                "keywords":          keywords,
                "review_length":     len(raw_text),
                "credibility_score": credibility,
            })

        return results
