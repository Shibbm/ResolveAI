"""Run:  pytest -q   (models/model.pkl must exist: python -m src.train)"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.intelligence import check_escalation, detect_fraud  # noqa: E402
from src.preprocessing import clean_text, detect_language, extract_handcrafted  # noqa: E402


def test_language_detection():
    assert detect_language("Bhaiya refund kab aayega, 5 din ho gaye") == "Hinglish"
    assert detect_language("मेरा रिफंड अभी तक नहीं आया") == "Hindi"
    assert detect_language("My payment failed but money was debited") == "English"


def test_cleaning_normalises_hinglish():
    assert "nahi" in clean_text("refund nhi aaya plz")
    assert "please" in clean_text("refund nhi aaya plz")
    assert "ordertoken" in clean_text("order #OD123456 late")


def test_handcrafted_features():
    f = extract_handcrafted("URGENT!! Refund nahi aaya, 5 din ho gaye")
    assert f["exclamation_count"] == 2
    assert f["urgent_word_count"] >= 2
    assert f["max_days_mentioned"] == 5


@pytest.mark.parametrize("text", [
    "Mera OTP share kar do refund ke liye chahiye",
    "Customer care is asking my UPI PIN to process refund",
    "Install AnyDesk and tell OTP",
    "कोई कह रहा है पासवर्ड भेजो तो खाता चालू होगा",
])
def test_fraud_rules(text):
    assert detect_fraud(text)["is_fraud"]


def test_not_fraud():
    assert not detect_fraud("I am not receiving the OTP to login")["is_fraud"]


def test_escalation():
    assert check_escalation("refund?", "Neutral", 0.1, 3, False, "LOW")["escalate"]
    assert check_escalation("I will go to consumer court", "Negative", 0.5, 1, False, "MEDIUM")["escalate"]
    assert not check_escalation("where is my order", "Neutral", 0.1, 1, False, "LOW")["escalate"]


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    if not (ROOT / "models" / "model.pkl").exists():
        pytest.skip("train first: python -m src.train")
    import os
    os.environ["RESOLVEAI_DB"] = str(tmp_path_factory.mktemp("db") / "t.db")
    import importlib
    import src.intelligence as intel
    importlib.reload(intel)
    import src.pipeline as pl
    importlib.reload(pl)
    return pl.ResolveAIEngine(enable_llm=False)


@pytest.mark.parametrize("text,cat,prio", [
    ("Bhaiya refund kab aayega, 5 din ho gaye, urgent hai", "Refund", "HIGH"),
    ("Mera payment kat gaya par order confirm nahi hua", "Payment Failed", "HIGH"),
    ("App baar baar crash ho raha hai", "Bug", "HIGH"),
    ("Mera OTP share kar do refund ke liye chahiye", "Fraud", "HIGH"),
])
def test_end_to_end(engine, text, cat, prio):
    r = engine.analyze(text, "CUST_TEST", use_llm=False, similar=False)
    assert r["category"] == cat
    assert r["priority"] == prio
    assert r["ai"]["reply"]
    assert r["ai"]["next_action"]
    assert r["explanation"]["contributions"]


def test_order_late(engine):
    r = engine.analyze("Mera order abhi tak nahi aaya", None, use_llm=False, similar=False)
    assert r["category"] == "Order Late"
    assert r["language"] == "Hinglish"


def test_rag(engine):
    out = engine.ask("How many days does a refund take?")
    assert any("Refund" in s["title"] for s in out["sources"])
