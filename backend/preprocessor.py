"""
preprocessor.py — Text Preprocessing Pipeline

Centralises all text cleaning and tokenization so both the training scripts
(ml/) and the live backend (app.py) use identical preprocessing steps.

WHY a single shared class: Any mismatch between training-time and inference-time
preprocessing (e.g. different stopword lists, different tokenizer padding) causes
train/serve skew and degrades model accuracy silently.
"""

import os
import re
import string
import pickle
import unicodedata

# Lazy imports — only load heavy libraries when their methods are actually called
# so the Flask backend starts fast even when TF/BERT aren't needed.


class TextPreprocessor:
    """
    Handles all text preprocessing for the fake review detection pipeline.

    Usage:
        preprocessor = TextPreprocessor()
        clean = preprocessor.clean_text(raw_review)
        tokens = preprocessor.tokenize_for_lstm([clean])
    """

    # Spam signals used by both training and inference for feature extraction
    SPAM_PHRASES = [
        "fake", "paid", "sponsored", "click here", "buy now", "free",
        "discount", "offer", "limited time", "act now", "don't miss",
        "best movie ever", "waste of time", "must watch", "worst film",
        "absolute garbage", "masterpiece", "perfect movie",
    ]

    # Compile once at class level for reuse — avoids recompiling per call
    _URL_PATTERN = re.compile(
        r"https?://\S+|www\.\S+", re.IGNORECASE
    )
    _HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
    _WHITESPACE_PATTERN = re.compile(r"\s+")
    _REPEATED_PUNCT_PATTERN = re.compile(r"([!?.])\1{2,}")  # !!! → !
    _CAPS_WORD_PATTERN = re.compile(r"\b[A-Z]{4,}\b")  # Words in ALL CAPS

    def __init__(self, tokenizer_path: str = "models/tokenizer.pkl"):
        """
        Args:
            tokenizer_path: Path to save/load the Keras tokenizer.
                            Resolved relative to the backend/ directory.
        """
        self.tokenizer_path = tokenizer_path
        self._lstm_tokenizer = None  # Lazy-loaded on first use
        self._bert_tokenizer = None

    # ─── Text Cleaning ────────────────────────────────────────────────────────

    def clean_text(self, text: str) -> str:
        """
        Normalise raw review text to a clean ASCII-compatible string.

        Steps (in order so each step operates on already-cleaned text):
        1. Unicode normalisation — handle accented characters consistently
        2. Strip HTML tags — some scraped reviews contain markup
        3. Remove URLs — links carry no sentiment signal
        4. Lowercase — reduces vocabulary size without losing semantics
        5. Normalise repeated punctuation — !!! → !
        6. Strip extra whitespace
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        # Normalise unicode to NFC (canonical composition) then encode/decode
        # to remove non-ASCII characters that would OOV the tokenizer
        normalised = unicodedata.normalize("NFC", text)

        cleaned = self._HTML_TAG_PATTERN.sub(" ", normalised)
        cleaned = self._URL_PATTERN.sub(" ", cleaned)
        cleaned = cleaned.lower()
        cleaned = self._REPEATED_PUNCT_PATTERN.sub(r"\1", cleaned)
        cleaned = self._WHITESPACE_PATTERN.sub(" ", cleaned).strip()

        return cleaned

    def remove_stopwords(self, text: str) -> str:
        """
        Remove English stopwords using NLTK's built-in list.
        Downloads the 'stopwords' corpus automatically if not present.

        WHY keep some stopwords: Negations like "not good" change meaning,
        so we keep 'not', 'no', 'nor', 'never' in the vocabulary.
        """
        try:
            import nltk
            from nltk.corpus import stopwords

            try:
                stop_words = set(stopwords.words("english"))
            except LookupError:
                # First run — download the corpus silently
                nltk.download("stopwords", quiet=True)
                stop_words = set(stopwords.words("english"))

            # Preserve negation words because they flip sentiment polarity
            NEGATION_WORDS = {"not", "no", "nor", "never", "neither", "nobody"}
            stop_words -= NEGATION_WORDS

            tokens = text.split()
            filtered = [token for token in tokens if token not in stop_words]
            return " ".join(filtered)

        except ImportError:
            # NLTK not installed, return text as-is (graceful degradation)
            return text

    # ─── LSTM Tokenization ────────────────────────────────────────────────────

    def tokenize_for_lstm(self, texts: list, max_len: int = 200, fit: bool = False):
        """
        Convert a list of cleaned text strings to padded integer sequences
        suitable for the Keras LSTM model.

        Args:
            texts:   List of cleaned review strings
            max_len: Maximum sequence length; shorter reviews are zero-padded,
                     longer reviews are truncated at the end
            fit:     If True, fit a new tokenizer on these texts and save it.
                     If False, load the existing tokenizer from disk.

        Returns:
            numpy array of shape (len(texts), max_len)
        """
        from tensorflow.keras.preprocessing.text import Tokenizer
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        if fit or self._lstm_tokenizer is None:
            if fit:
                # Build vocabulary from training data
                tokenizer = Tokenizer(num_words=20000, oov_token="<OOV>")
                tokenizer.fit_on_texts(texts)
                self._lstm_tokenizer = tokenizer
                # Persist so the backend can load the same vocabulary at inference time
                os.makedirs(os.path.dirname(self.tokenizer_path) or ".", exist_ok=True)
                with open(self.tokenizer_path, "wb") as tokenizer_file:
                    pickle.dump(tokenizer, tokenizer_file)
            else:
                # Load pre-fitted tokenizer from training
                if not os.path.exists(self.tokenizer_path):
                    raise FileNotFoundError(
                        f"Tokenizer not found at {self.tokenizer_path}. "
                        "Run train_lstm.py first, or set fit=True."
                    )
                with open(self.tokenizer_path, "rb") as tokenizer_file:
                    self._lstm_tokenizer = pickle.load(tokenizer_file)

        sequences = self._lstm_tokenizer.texts_to_sequences(texts)
        padded = pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")
        return padded

    # ─── BERT Tokenization ────────────────────────────────────────────────────

    def tokenize_for_bert(self, texts: list, max_len: int = 128) -> dict:
        """
        Tokenize texts for BERT using HuggingFace AutoTokenizer.

        Returns a dict with input_ids, attention_mask, token_type_ids
        as PyTorch tensors — the format expected by BertForSequenceClassification.
        """
        from transformers import AutoTokenizer

        if self._bert_tokenizer is None:
            self._bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

        encoded = self._bert_tokenizer(
            texts,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return encoded

    # ─── Spam Keyword Detection ───────────────────────────────────────────────

    def detect_spam_keywords(self, text: str) -> list:
        """
        Returns a list of spam signals found in the review text.
        Used by the backend to populate the 'keywords' field in API responses.

        Detects:
        - Known spam phrases (case-insensitive)
        - ALL CAPS words longer than 3 characters (shouting = spam signal)
        - Excessive exclamation marks (3 or more consecutively)
        """
        found_keywords = []
        lower_text = text.lower()

        for phrase in self.SPAM_PHRASES:
            if phrase in lower_text:
                found_keywords.append(phrase)

        # Find ALL CAPS words
        caps_words = self._CAPS_WORD_PATTERN.findall(text)
        if caps_words:
            found_keywords.extend([w.lower() for w in caps_words[:3]])  # Cap at 3

        # Check for excessive punctuation
        if re.search(r"!{3,}", text):
            found_keywords.append("!!!")

        return list(set(found_keywords))  # Deduplicate

    # ─── Credibility Score ────────────────────────────────────────────────────

    def calculate_credibility_score(self, text: str, confidence: float) -> int:
        """
        Compute a composite 0-100 credibility score for a review.

        Factors (higher score = more credible):
        - Model confidence that the review is REAL (40% weight)
        - Review length — longer reviews tend to be more genuine (30% weight)
        - Absence of spam keywords (20% weight)
        - Low punctuation density — genuine reviews use measured punctuation (10% weight)

        This is a human-interpretable proxy, not a direct model output.
        """
        if not text:
            return 0

        word_count = len(text.split())
        # Length score: reviews under 10 words → 0, over 100 words → 100
        length_score = min(100, (word_count / 100) * 100)

        spam_keywords = self.detect_spam_keywords(text)
        # Each spam keyword docks 15 points, floor at 0
        spam_score = max(0, 100 - len(spam_keywords) * 15)

        # Count punctuation characters as percentage of text length
        punct_count = sum(1 for ch in text if ch in string.punctuation)
        punct_density = punct_count / max(1, len(text))
        # Normal prose has <10% punctuation; higher density → lower score
        punct_score = max(0, 100 - int(punct_density * 500))

        # Confidence from model (0→100) weighted heavily
        confidence_score = confidence * 100

        composite = (
            confidence_score * 0.40
            + length_score   * 0.30
            + spam_score     * 0.20
            + punct_score    * 0.10
        )

        return int(round(min(100, max(0, composite))))
