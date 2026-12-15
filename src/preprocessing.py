"""
ResolveAI - Text Preprocessing & Feature Engineering
====================================================
Handles English, Hinglish (Roman-script Hindi) and Hindi (Devanagari) text.

Pipeline:
    raw text -> clean_text() -> normalised tokens
             -> TF-IDF (word 1-2 grams)  +  TF-IDF (char 2-5 grams, robust to Hinglish spelling)
             +  hand-crafted numeric features (length, urgent words, '!' count, ...)
             -> one sparse matrix  (TicketFeaturizer)

Author: Shivam Singh Chauhan
"""
from __future__ import annotations

import re
from typing import Iterable, List

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")

# Common Hinglish spelling variants -> one canonical form
HINGLISH_NORMALIZE = {
    "nhi": "nahi", "nai": "nahi", "nahin": "nahi", "nahee": "nahi",
    "plz": "please", "pls": "please", "plss": "please", "plzz": "please",
    "h": "hai", "he": "hai", "hy": "hai",
    "kia": "kya", "kyaa": "kya", "kyu": "kyun", "kyon": "kyun",
    "abi": "abhi", "abhie": "abhi",
    "paise": "paisa", "pese": "paisa", "paisee": "paisa",
    "refnd": "refund", "rfnd": "refund", "refundd": "refund",
    "pymnt": "payment", "paymnt": "payment", "pmt": "payment",
    "ordr": "order", "oder": "order",
    "bhaiya": "bhai", "bhaiyya": "bhai", "bro": "bhai",
    "jaldi": "jaldi", "jldi": "jaldi",
    "hu": "hoon", "hun": "hoon", "hoo": "hoon",
    "thx": "thanks", "thnx": "thanks", "ty": "thanks",
    "u": "you", "ur": "your", "r": "are",
    "acc": "account", "a/c": "account",
}

# Words that frequently appear in Hinglish (Roman Hindi) but not in English
HINGLISH_MARKERS = {
    "hai", "nahi", "kya", "kab", "kyun", "abhi", "tak", "mera", "meri", "mere", "mujhe",
    "ho", "gaya", "gaye", "gayi", "raha", "rahi", "rahe", "kar", "karo", "kiya", "diya",
    "bhai", "yaar", "paisa", "wapas", "aaya", "aayega", "din", "baar", "jaldi", "bahut",
    "kahan", "kaise", "chahiye", "karna", "hoon", "bhi", "par", "pe", "se", "ka", "ki", "ke",
    "aur", "toh", "sahi", "galat", "bakwas", "ghatiya", "dhanyawad", "ji", "turant", "abhi",
}

# Urgency lexicon (English + Hinglish + Hindi). Used as a feature AND for explainability.
URGENT_WORDS = [
    "urgent", "urgently", "asap", "immediately", "refund", "fraud", "scam", "cheat", "cheated",
    "consumer court", "legal", "police", "complaint", "worst", "pathetic", "today", "now",
    "5 din", "7 din", "10 din", "15 din", "5 days", "7 days", "10 days", "15 days",
    "jaldi", "turant", "abhi ke abhi", "abhi", "dhokha", "paisa kat", "paise kat", "kat gaye",
    "debited", "deducted", "double payment", "kat gaya", "cut gaya", "crash", "crashing", "crashes",
    "not working", "kaam nahi", "hacked", "blocked", "stolen",
    "तुरंत", "जल्दी", "धोखा", "रिफंड", "कट गए",
]

# Critical-impact terms: money lost, app unusable, account compromised
CRITICAL_WORDS = [
    "crash", "crashes", "crashing", "not working", "kaam nahi", "band ho", "hang", "kat gaya", "kat gaye",
    "cut gaya", "debited", "deducted", "double payment", "hacked", "stolen", "blocked", "otp", "fraud",
    "कट गए", "बंद", "धोखा",
]

NEGATIVE_WORDS = [
    "worst", "pathetic", "bad", "frustrated", "disappointed", "unacceptable", "useless",
    "bakwas", "ghatiya", "bura", "pareshan", "pagal", "fraud", "cheat", "never", "angry",
    "खराब", "परेशान", "बेकार", "धोखा",
]

POSITIVE_WORDS = [
    "thanks", "thank", "great", "love", "appreciate", "good", "badhiya", "mast", "dhanyawad",
    "awesome", "happy", "धन्यवाद", "अच्छी", "अच्छा",
]

NUMERIC_FEATURES = [
    "text_length", "word_count", "urgent_word_count", "exclamation_count", "question_count",
    "caps_ratio", "critical_word_count", "negative_word_count", "positive_word_count", "max_days_mentioned",
    "has_amount", "devanagari_ratio",
]


# ---------------------------------------------------------------------------
# Language detection (rule based, no external API)
# ---------------------------------------------------------------------------
def detect_language(text: str) -> str:
    """Return 'Hindi', 'Hinglish' or 'English'."""
    if not isinstance(text, str) or not text.strip():
        return "English"
    letters = [c for c in text if c.isalpha()]
    if letters:
        dev = sum(1 for c in letters if DEVANAGARI_RE.match(c)) / len(letters)
        if dev > 0.3:
            return "Hindi"
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    tokens = [HINGLISH_NORMALIZE.get(t, t) for t in tokens]
    if not tokens:
        return "English"
    hits = sum(1 for t in tokens if t in HINGLISH_MARKERS)
    # English also contains "par"/"ho" rarely; require a minimum density
    return "Hinglish" if hits >= 2 and hits / len(tokens) >= 0.18 else "English"


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_ORDER_RE = re.compile(r"#?\b(?:od|zm|jio|ord)\s?\d{4,}\b", re.IGNORECASE)
_AMOUNT_RE = re.compile(r"(?:rs\.?|inr|₹)\s?\d+[\d,]*", re.IGNORECASE)
_PHONE_RE = re.compile(r"\b[6-9]\d{9}\b")
_NON_TEXT_RE = re.compile(r"[^a-z0-9ऀ-ॿ\s!?]")
_MULTI_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, mask PII / ids, normalise Hinglish spellings. Keeps Devanagari."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = _URL_RE.sub(" urltoken ", t)
    t = _EMAIL_RE.sub(" emailtoken ", t)
    t = _ORDER_RE.sub(" ordertoken ", t)
    t = _AMOUNT_RE.sub(" amounttoken ", t)
    t = _PHONE_RE.sub(" phonetoken ", t)
    t = t.replace("।", " ")
    t = _NON_TEXT_RE.sub(" ", t)
    t = re.sub(r"([!?])", r" \1 ", t)
    tokens = [HINGLISH_NORMALIZE.get(tok, tok) for tok in t.split()]
    return _MULTI_SPACE.sub(" ", " ".join(tokens)).strip()


# ---------------------------------------------------------------------------
# Hand-crafted features
# ---------------------------------------------------------------------------
def _count_terms(text_lower: str, terms: Iterable[str]) -> int:
    count = 0
    for term in terms:
        if DEVANAGARI_RE.search(term) or " " in term:
            count += text_lower.count(term)
        else:
            count += len(re.findall(rf"\b{re.escape(term)}\b", text_lower))
    return count


def find_urgent_words(text: str) -> List[str]:
    tl = clean_text(text) + " " + (text or "").lower()
    found = []
    for w in URGENT_WORDS:
        if (DEVANAGARI_RE.search(w) or " " in w) and w in tl:
            found.append(w)
        elif re.search(rf"\b{re.escape(w)}\b", tl):
            found.append(w)
    return sorted(set(found))


def extract_handcrafted(text: str) -> dict:
    raw = text if isinstance(text, str) else ""
    clean = clean_text(raw)
    # we count on the raw (lowercased) text so "5 din" etc. survive
    raw_lower = raw.lower()
    letters = [c for c in raw if c.isalpha()]
    upper = sum(1 for c in letters if c.isupper())
    dev = sum(1 for c in letters if DEVANAGARI_RE.match(c))
    days = [int(d) for d in re.findall(r"\b(\d{1,2})\s*(?:din|days?|दिन)", raw_lower)]
    return {
        "text_length": len(raw),
        "word_count": len(raw.split()),
        "urgent_word_count": len(find_urgent_words(raw)),
        "exclamation_count": raw.count("!"),
        "question_count": raw.count("?"),
        "caps_ratio": upper / max(1, len(letters) - dev),
        "critical_word_count": _count_terms(raw_lower + " " + clean, CRITICAL_WORDS),
        "negative_word_count": _count_terms(clean, NEGATIVE_WORDS),
        "positive_word_count": _count_terms(clean, POSITIVE_WORDS),
        "max_days_mentioned": max(days) if days else 0,
        "has_amount": int(bool(_AMOUNT_RE.search(raw_lower))),
        "devanagari_ratio": dev / max(1, len(letters)),
    }


def handcrafted_frame(texts: Iterable[str]) -> pd.DataFrame:
    return pd.DataFrame([extract_handcrafted(t) for t in texts], columns=NUMERIC_FEATURES)


# ---------------------------------------------------------------------------
# Featurizer (sklearn compatible)
# ---------------------------------------------------------------------------
class TicketFeaturizer(BaseEstimator, TransformerMixin):
    """Word TF-IDF + Char TF-IDF + scaled numeric features -> sparse CSR matrix."""

    def __init__(self, max_word_features: int = 5000, max_char_features: int = 6000):
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features

    def fit(self, texts, y=None):
        texts = list(texts)
        cleaned = [clean_text(t) for t in texts]
        self.word_vec_ = TfidfVectorizer(
            ngram_range=(1, 2), max_features=self.max_word_features, min_df=2,
            sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[!?]",
        )
        self.char_vec_ = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), max_features=self.max_char_features,
            min_df=3, sublinear_tf=True,
        )
        self.word_vec_.fit(cleaned)
        self.char_vec_.fit(cleaned)
        self.scaler_ = StandardScaler().fit(handcrafted_frame(texts).values)
        return self

    def transform(self, texts):
        texts = list(texts)
        cleaned = [clean_text(t) for t in texts]
        w = self.word_vec_.transform(cleaned)
        c = self.char_vec_.transform(cleaned)
        n = sparse.csr_matrix(self.scaler_.transform(handcrafted_frame(texts).values))
        return sparse.hstack([w, c, n]).tocsr()

    def get_feature_names_out(self, input_features=None):
        words = [f"word::{f}" for f in self.word_vec_.get_feature_names_out()]
        chars = [f"char::{f}" for f in self.char_vec_.get_feature_names_out()]
        nums = [f"num::{f}" for f in NUMERIC_FEATURES]
        return np.array(words + chars + nums, dtype=object)


if __name__ == "__main__":
    samples = [
        "Bhaiya refund kab aayega, 5 din ho gaye",
        "Payment failed but money debited Rs 499!! URGENT",
        "मेरा रिफंड अभी तक नहीं आया, 7 दिन हो गए",
    ]
    for s in samples:
        print(detect_language(s), "|", clean_text(s), "|", extract_handcrafted(s), find_urgent_words(s))
