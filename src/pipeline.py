"""
ResolveAI - End-to-end engine
=============================
One object used by BOTH the FastAPI backend and the Streamlit app:

    engine = ResolveAIEngine()
    result = engine.analyze("Bhaiya refund kab aayega, 5 din ho gaye", customer_id="CUST1001")

Flow:  text -> language detect -> ML (category / priority / sentiment) -> SHAP explanation
            -> fraud rules + ML -> escalation rules -> RAG + Gemini (summary, reply, next action)
            -> similar past tickets (FAISS) -> logged to TicketStore

If models/model.pkl is missing (e.g. fresh Streamlit Cloud deploy, since model.pkl is
git-ignored) the engine trains it automatically in --fast mode on first start.

Author: Shivam Singh Chauhan
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.explain import explain_prediction, explanation_sentence
from src.intelligence import TicketStore, check_escalation, detect_fraud
from src.preprocessing import detect_language, find_urgent_words

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.pkl"


def load_or_train_bundle() -> dict:
    if not MODEL_PATH.exists():
        print("[engine] models/model.pkl not found -> training (fast mode)...")
        from src.train import train
        return train(fast=True, make_reports=False)
    return joblib.load(MODEL_PATH)


class ResolveAIEngine:
    def __init__(self, enable_llm: bool = True):
        self.bundle = load_or_train_bundle()
        self.store = TicketStore()
        self._responder = None
        self._ticket_index = None
        self.enable_llm = enable_llm

    # lazy: sentence-transformers load takes a few seconds
    @property
    def responder(self):
        if self._responder is None:
            from src.llm_rag import AIResponder
            self._responder = AIResponder()
        return self._responder

    @property
    def ticket_index(self):
        if self._ticket_index is None:
            from src.embeddings import get_ticket_index
            self._ticket_index = get_ticket_index()
        return self._ticket_index

    # ------------------------------------------------------------------
    def predict_ml(self, text: str) -> dict:
        X = self.bundle["featurizer"].transform([text])
        out = {}
        for task, info in self.bundle["tasks"].items():
            proba = info["model"].predict_proba(X)[0]
            idx = int(np.argmax(proba))
            out[task] = {"label": info["classes"][idx], "confidence": round(float(proba[idx]), 3),
                         "probabilities": {c: round(float(p), 3) for c, p in zip(info["classes"], proba)},
                         "model": info["model_name"]}
        return out

    def analyze(self, text: str, customer_id: str | None = None, use_llm: bool = True,
                save: bool = True, explain: bool = True, similar: bool = True,
                source: str = "live") -> dict:
        t0 = time.time()
        text = (text or "").strip()
        if not text:
            raise ValueError("ticket_text is empty")
        language = detect_language(text)
        ml = self.predict_ml(text)

        fraud = detect_fraud(text, ml["category"]["probabilities"].get("Fraud", 0.0))
        category = "Fraud" if fraud["is_fraud"] else ml["category"]["label"]
        priority = "HIGH" if fraud["is_fraud"] else ml["priority"]["label"]
        sentiment = ml["sentiment"]["label"]

        prev = self.store.customer_ticket_count(customer_id)
        escalation = check_escalation(text, sentiment, ml["sentiment"]["probabilities"].get("Negative", 0),
                                      prev + 1, fraud["is_fraud"], priority)

        result = {
            "ticket_text": text, "customer_id": customer_id, "language": language,
            "category": category, "priority": priority, "sentiment": sentiment,
            "ml": ml, "urgent_words": find_urgent_words(text),
            "fraud": fraud, "escalation": escalation,
            "customer_ticket_count": prev + 1,
        }
        if explain:
            exp = explain_prediction(self.bundle, text, task="priority",
                                     target_class=ml["priority"]["label"])
            exp["sentence"] = explanation_sentence(exp)
            result["explanation"] = exp

        llm_in = {"category": category, "priority": priority, "sentiment": sentiment,
                  "language": language, "is_fraud": fraud["is_fraud"], "escalate": escalation["escalate"]}
        result["ai"] = self.responder.respond(text, llm_in, use_llm=use_llm and self.enable_llm)
        if similar:
            result["similar_tickets"] = [s for s in self.ticket_index.search(text, k=4)
                                         if s["ticket_text"] != text][:3]
        if save:
            self.store.add(result, customer_id, source=source)
        result["latency_ms"] = int((time.time() - t0) * 1000)
        return result

    def ask(self, question: str) -> dict:
        return self.responder.ask(question)

    def stats(self) -> dict:
        s = self.store.stats()
        s["model_info"] = {t: i["model_name"] for t, i in self.bundle["tasks"].items()}
        s["model_f1"] = {t: round(self.bundle["metrics"][t][i["model_name"]]["f1_macro"], 3)
                         for t, i in self.bundle["tasks"].items()}
        return s


# ---------------------------------------------------------------------------
# Live simulation: a stream of realistic incoming tickets
# ---------------------------------------------------------------------------
class TicketSimulator:
    """Yields a new realistic ticket every call (mix of real clinc + Hinglish + Hindi)."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        csv = ROOT / "data" / "support_tickets.csv"
        self.pool = pd.read_csv(csv)["ticket_text"].tolist() if csv.exists() else []
        # a few "angry repeat customers" so auto-escalation shows up live
        self.repeaters = [f"CUST{9000 + i}" for i in range(4)]

    def next(self) -> dict:
        from src.synthetic_data import ALL_CATEGORIES, make_ticket
        if self.pool and self.rng.random() < 0.6:
            text = self.rng.choice(self.pool)
        else:
            lang = self.rng.choices(["Hinglish", "English", "Hindi"], [0.5, 0.3, 0.2])[0]
            text = make_ticket(self.rng.choice(ALL_CATEGORIES), lang)["ticket_text"]
        cust = self.rng.choice(self.repeaters) if self.rng.random() < 0.3 \
            else f"CUST{self.rng.randint(2000, 8999)}"
        return {"ticket_text": text, "customer_id": cust}


if __name__ == "__main__":
    import json
    eng = ResolveAIEngine()
    r = eng.analyze("Bhaiya refund kab aayega, 5 din ho gaye, urgent hai", customer_id="CUST1001")
    r.pop("ml")
    print(json.dumps(r, indent=2, ensure_ascii=False, default=str))
    print(json.dumps(eng.stats(), indent=2, ensure_ascii=False, default=str))
