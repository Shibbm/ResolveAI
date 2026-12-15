"""
ResolveAI - Dataset Builder
===========================
Builds the final training CSV:  data/support_tickets.csv

    ticket_text, category, priority, sentiment, language, is_fraud, source

Sources
-------
1. REAL data from Hugging Face (``datasets`` library)
   * clinc/clinc_oos  (config "plus")  - real user queries, 150 intents.
     Support-related intents are mapped to ResolveAI categories
     (card_declined -> Payment Failed, account_blocked -> Account,
      report_fraud -> Fraud, order_status -> Order Late, ...).
   * cardiffnlp/tweet_eval (config "sentiment") - real tweets with
     Negative / Neutral / Positive labels. Used (a) to weak-label the
     sentiment of clinc queries and (b) as extra training data for the
     sentiment model (saved to data/tweet_eval_sentiment.csv).
2. SYNTHETIC tickets (src/synthetic_data.py): 500+ Hinglish + Hindi tickets,
   plus English Refund / Bug tickets (categories clinc does not cover).
3. If Hugging Face is unreachable, everything falls back to synthetic data,
   so the project never breaks.

Priority labels are produced with *labelling functions* (weak supervision,
Snorkel-style): category risk + urgency words + negativity + delay + noise.

Run:
    python -m src.build_dataset

Author: Shivam Singh Chauhan
"""
from __future__ import annotations

import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import clean_text, find_urgent_words
from src.synthetic_data import ALL_CATEGORIES, generate

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_CSV = DATA_DIR / "support_tickets.csv"
TWEET_CSV = DATA_DIR / "tweet_eval_sentiment.csv"
SEED = 42

# clinc_oos intent -> ResolveAI category
CLINC_MAP = {
    "card_declined": "Payment Failed",
    "account_blocked": "Account", "freeze_account": "Account", "pin_change": "Account",
    "change_user_name": "Account", "user_name": "Account", "report_lost_card": "Account",
    "damaged_card": "Account", "new_card": "Account",
    "report_fraud": "Fraud",
    "order_status": "Order Late", "lost_luggage": "Order Late",
    "replacement_card_duration": "Order Late",
}
CLINC_PER_CATEGORY = 300

# Exact examples requested in the project brief (always present in the CSV)
SEED_EXAMPLES = [
    ("Bhaiya refund kab aayega, 5 din ho gaye, urgent hai", "Refund", "HIGH", "Negative", "Hinglish", 0),
    ("Bhaiya refund kab aayega, 5 din ho gaye", "Refund", "HIGH", "Negative", "Hinglish", 0),
    ("Mera order abhi tak nahi aaya", "Order Late", "MEDIUM", "Negative", "Hinglish", 0),
    ("App baar baar crash ho raha hai", "Bug", "HIGH", "Negative", "Hinglish", 0),
    ("Mera payment kat gaya par order confirm nahi hua", "Payment Failed", "HIGH", "Negative", "Hinglish", 0),
    ("Mera OTP share kar do refund ke liye chahiye", "Fraud", "HIGH", "Negative", "Hinglish", 1),
]

# ---------------------------------------------------------------------------
# Labelling functions for PRIORITY
# ---------------------------------------------------------------------------
CATEGORY_RISK = {"Fraud": 3.0, "Payment Failed": 1.2, "Refund": 0.9,
                 "Account": 0.6, "Order Late": 0.5, "Bug": 0.3}
CRITICAL_TERMS = [
    "crash", "crashes", "crashing", "kat gaya", "kat gaye", "cut gaya", "debited", "deducted",
    "double payment", "do baar", "hacked", "someone else", "kisi ne", "fraud", "stolen",
    "otp", "consumer court", "not working", "kaam nahi", "blocked", "block ho",
    "कट गए", "कटे", "धोखा", "ब्लॉक",
]


def label_priority(text: str, category: str, sentiment: str, rng: np.random.Generator) -> str:
    if category == "Fraud":
        return "HIGH"
    t = (text or "").lower()
    score = CATEGORY_RISK.get(category, 0.5)
    score += 1.0 * min(len(find_urgent_words(text)), 2)
    score += 2.0 if any(term in t for term in CRITICAL_TERMS) else 0
    score += 0.8 if sentiment == "Negative" else (-0.4 if sentiment == "Positive" else 0)
    days = [int(d) for d in re.findall(r"\b(\d{1,2})\s*(?:din|days?|दिन)", t)]
    score += 0.6 if days and max(days) >= 5 else 0
    score += 0.4 * np.sqrt(t.count("!"))
    score += rng.normal(0, 0.3)
    return "HIGH" if score >= 2.6 else ("MEDIUM" if score >= 1.3 else "LOW")


# ---------------------------------------------------------------------------
# Hugging Face loaders
# ---------------------------------------------------------------------------
def _hf_env():
    # plain HTTPS downloads are more proxy / firewall friendly than Xet
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def load_tweet_eval() -> pd.DataFrame | None:
    _hf_env()
    try:
        from datasets import load_dataset
        ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")
        names = {0: "Negative", 1: "Neutral", 2: "Positive"}
        frames = [pd.DataFrame({"text": ds[s]["text"], "label": ds[s]["label"]}) for s in ds.keys()]
        df = pd.concat(frames, ignore_index=True)
        df["sentiment"] = df["label"].map(names)
        df["text"] = df["text"].str.replace(r"@user", "", regex=True).str.strip()
        print(f"[tweet_eval] loaded {len(df)} real tweets")
        return df[["text", "sentiment"]]
    except Exception as exc:  # noqa: BLE001
        print(f"[tweet_eval] could not load from Hugging Face ({type(exc).__name__}): {exc}")
        return None


def load_clinc(rng: np.random.Generator) -> pd.DataFrame | None:
    _hf_env()
    try:
        from datasets import load_dataset
        ds = load_dataset("clinc/clinc_oos", "plus")
        names = ds["train"].features["intent"].names
        frames = [pd.DataFrame({"text": ds[s]["text"], "intent": [names[i] for i in ds[s]["intent"]]})
                  for s in ds.keys()]
        df = pd.concat(frames, ignore_index=True)
        df = df[df["intent"].isin(CLINC_MAP)].copy()
        df["category"] = df["intent"].map(CLINC_MAP)
        parts = []
        for cat, grp in df.groupby("category"):
            n = min(CLINC_PER_CATEGORY, len(grp))
            parts.append(grp.sample(n=n, random_state=SEED))
        df = pd.concat(parts, ignore_index=True)
        print(f"[clinc_oos] loaded {len(df)} real support queries "
              f"({df['category'].value_counts().to_dict()})")
        return df[["text", "category"]]
    except Exception as exc:  # noqa: BLE001
        print(f"[clinc_oos] could not load from Hugging Face ({type(exc).__name__}): {exc}")
        return None


def tweet_sentiment_labeler(tweets: pd.DataFrame):
    """Train a quick TF-IDF + LR on real tweets, used to weak-label clinc sentiment."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0),
    )
    pipe.fit(tweets["text"].map(clean_text), tweets["sentiment"])
    return pipe


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build(use_hf: bool = True, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    random.seed(seed)

    clinc = load_clinc(rng) if use_hf else None
    tweets = load_tweet_eval() if use_hf else None

    # ---- synthetic counts --------------------------------------------------
    counts = {}
    for cat in ALL_CATEGORIES:
        counts[(cat, "Hinglish")] = 95       # 6 x 95 = 570 Hinglish tickets
        counts[(cat, "Hindi")] = 40          # 6 x 40 = 240 Hindi tickets
    if clinc is not None:
        # clinc has no Refund / Bug intents -> synthetic English for those
        english = {"Refund": 300, "Bug": 300, "Order Late": 60, "Payment Failed": 220,
                   "Account": 60, "Fraud": 120}
    else:
        english = {c: 330 for c in ALL_CATEGORIES}
    for cat, n in english.items():
        counts[(cat, "English")] = n
    synth = generate(counts, seed=seed)

    frames = [synth]

    # ---- real clinc rows ---------------------------------------------------
    if clinc is not None:
        if tweets is not None:
            labeler = tweet_sentiment_labeler(tweets)
            proba = labeler.predict_proba(clinc["text"].map(clean_text))
            classes = list(labeler.classes_)
            sent = []
            for p in proba:
                # requests are mostly neutral; only call it pos/neg when confident
                best = classes[int(np.argmax(p))]
                sent.append(best if (best == "Neutral" or p.max() >= 0.6) else "Neutral")
            clinc["sentiment"] = sent
        else:
            clinc["sentiment"] = "Neutral"
        clinc_rows = pd.DataFrame({
            "ticket_text": clinc["text"], "category": clinc["category"],
            "sentiment": clinc["sentiment"], "language": "English",
            "is_fraud": (clinc["category"] == "Fraud").astype(int), "source": "clinc_oos",
        })
        frames.append(clinc_rows)

    df = pd.concat(frames, ignore_index=True)

    # ---- priority via labelling functions + 5% annotator noise --------------
    df["priority"] = [label_priority(t, c, s, rng)
                      for t, c, s in zip(df["ticket_text"], df["category"], df["sentiment"])]
    noise = rng.random(len(df)) < 0.05
    df.loc[noise & (df["category"] != "Fraud"), "priority"] = rng.choice(
        ["HIGH", "MEDIUM", "LOW"], size=int((noise & (df["category"] != "Fraud")).sum()))

    # ---- brief's exact examples -------------------------------------------
    seeds = pd.DataFrame(SEED_EXAMPLES, columns=["ticket_text", "category", "priority",
                                                 "sentiment", "language", "is_fraud"])
    seeds["source"] = "seed_example"
    df = pd.concat([df, seeds], ignore_index=True)

    df = df.drop_duplicates(subset=["ticket_text"], keep="last").sample(frac=1, random_state=seed)
    cols = ["ticket_text", "category", "priority", "sentiment", "language", "is_fraud", "source"]
    df = df[cols].reset_index(drop=True)

    # ---- save --------------------------------------------------------------
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    if tweets is not None:
        tweets.sample(n=min(12000, len(tweets)), random_state=seed).to_csv(
            TWEET_CSV, index=False, encoding="utf-8")
    print(f"\nSaved {len(df)} tickets -> {OUT_CSV}")
    for col in ["category", "priority", "sentiment", "language", "source"]:
        print(f"\n{df[col].value_counts().to_string()}")
    return df


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="skip Hugging Face, synthetic only")
    build(use_hf=not ap.parse_args().offline)
