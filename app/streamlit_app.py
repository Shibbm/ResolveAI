"""
ResolveAI - Streamlit Frontend (Premium Dark UI)
================================================
Run locally:
    streamlit run app/streamlit_app.py
 
Modes
    * Direct mode (default, used on Streamlit Cloud): imports the engine in-process.
    * API mode: set RESOLVEAI_API_URL=http://localhost:8000 to talk to the FastAPI backend.
 
v2 upgrade
    * Real-data ML: TF-IDF + Logistic Regression trained on the public Bitext Customer Service
      dataset (8,175 support tickets, downloaded from public GitHub mirrors, no Kaggle login).
      Category (Refund / Delivery / Product / Payment / Account), Priority (High / Medium / Low),
      Sentiment (Angry / Neutral / Happy). Accuracy is shown in the UI.
    * If the dataset / model is unavailable the app never crashes: it falls back to the local
      repo data and finally to a rule-based classifier.
    * Agent assignment (Rahul / Priya / Aman / Neha), status (Open / In Progress / Resolved),
      filters, and a "Submit Real Ticket" form. Live tickets are kept in st.session_state and
      saved to data/live_tickets.json, so assignments survive reruns and page refreshes.
 
Author: Shivam Singh Chauhan
"""
from __future__ import annotations
 
import json
import os
import re
import sys
import threading
from datetime import datetime
from pathlib import Path
 
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
 
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
 
st.set_page_config(page_title="ResolveAI - Smart Customer Support Intelligence",
                   page_icon="🎯", layout="wide", initial_sidebar_state="collapsed")
 
# Streamlit Cloud secrets -> env (GEMINI_API_KEY)
try:
    for _k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL", "RESOLVEAI_API_URL"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # noqa: BLE001  (no secrets.toml locally is fine)
    pass
 
API_URL = os.getenv("RESOLVEAI_API_URL", "").rstrip("/")
 
# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #1e1b4b 0%, #0b0f1a 45%, #070a12 100%); }
.block-container { padding-top: 1.2rem; max-width: 1400px; }
.hero { padding: 18px 26px; border-radius: 18px; margin-bottom: 14px;
        background: linear-gradient(135deg, rgba(124,92,255,.22), rgba(34,211,238,.10));
        border: 1px solid rgba(148,163,184,.18); }
.hero h1 { margin: 0; font-size: 2.0rem; font-weight: 800;
        background: linear-gradient(90deg,#a78bfa,#22d3ee); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { margin: 4px 0 0 0; color: #94a3b8; }
.kpi { background: rgba(15,23,42,.75); border: 1px solid rgba(148,163,184,.15); border-radius: 16px;
       padding: 14px 18px; }
.kpi .l { color:#94a3b8; font-size:.80rem; text-transform: uppercase; letter-spacing:.06em; }
.kpi .v { color:#f8fafc; font-size:1.7rem; font-weight:800; }
.card { background: rgba(15,23,42,.78); border: 1px solid rgba(148,163,184,.15); border-radius: 18px;
        padding: 18px 20px; margin-bottom: 12px; }
.badge { display:inline-block; padding:5px 12px; border-radius:999px; font-weight:700; font-size:.82rem;
         margin: 2px 6px 2px 0; }
.HIGH { background:#7f1d1d; color:#fecaca; border:1px solid #ef4444; }
.MEDIUM { background:#713f12; color:#fde68a; border:1px solid #f59e0b; }
.LOW { background:#14532d; color:#bbf7d0; border:1px solid #22c55e; }
.cat { background:#312e81; color:#c7d2fe; border:1px solid #6366f1; }
.neu { background:#1e293b; color:#cbd5e1; border:1px solid #475569; }
.Positive { background:#064e3b; color:#a7f3d0; border:1px solid #10b981; }
.Negative { background:#4c0519; color:#fecdd3; border:1px solid #f43f5e; }
.Neutral { background:#1e293b; color:#e2e8f0; border:1px solid #64748b; }
.fraud { background:#dc2626; color:white; border:1px solid #fecaca; animation: pulse 1.4s infinite; }
.esc { background:#ea580c; color:white; border:1px solid #fed7aa; }
@keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(220,38,38,.7)} 70%{box-shadow:0 0 0 12px rgba(220,38,38,0)} 100%{box-shadow:0 0 0 0 rgba(220,38,38,0)} }
.sec { color:#a5b4fc; font-weight:700; font-size:.85rem; text-transform:uppercase; letter-spacing:.06em; margin-top:10px; }
.reply { background: rgba(2,6,23,.6); border-left: 3px solid #22d3ee; padding: 10px 14px; border-radius: 8px; color:#e2e8f0; }
.root { background: linear-gradient(90deg, rgba(245,158,11,.18), rgba(245,158,11,.04)); border:1px solid rgba(245,158,11,.35);
        color:#fde68a; padding:10px 16px; border-radius:12px; font-weight:600; margin: 8px 0 4px 0; }
.acc { background: linear-gradient(90deg, rgba(124,92,255,.16), rgba(34,211,238,.05)); border:1px solid rgba(124,92,255,.35);
        color:#c7d2fe; padding:10px 16px; border-radius:12px; font-weight:600; margin: 6px 0 4px 0; }
.live { border-left: 4px solid #22d3ee; animation: slidein .6s ease-out; }
@keyframes slidein { from { opacity:0; transform: translateY(-8px);} to {opacity:1; transform:none;} }
.dot { height:10px; width:10px; background:#22c55e; border-radius:50%; display:inline-block; margin-right:6px; animation: pulse 1.2s infinite; }
footer, #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)
 
 
# ===========================================================================
# FEATURE 1 - Real-data ML model (TF-IDF + Logistic Regression)
# ===========================================================================
# Public Bitext Customer Service dataset (CDLA-Sharing license), mirrored on public GitHub repos.
# Several mirrors are tried in order, so one repo disappearing does not break the app.
_BITEXT_FILES = ["Training", "Validation", "Testing"]
_BITEXT_MIRRORS = [
    "https://raw.githubusercontent.com/AmanPausker/Customer_Service-Intent-Classification/main/data/"
    "Bitext_Sample_Customer_Service_{split}_Dataset.csv",
    "https://raw.githubusercontent.com/Prabesh1sharma/Machine-Learning-AI-Project/main/Customer%20support/Dataset/"
    "Bitext_Sample_Customer_Service_{split}_Dataset.csv",
    "https://raw.githubusercontent.com/Hareesh12923/AI_Based_Customer_Intent_Classification/main/"
    "Bitext_Sample_Customer_Service_{split}_Dataset.csv",
]
REAL_DATA_CACHE = ROOT / "data" / "real_tickets_bitext.csv"
REAL_MODEL_PATH = ROOT / "models" / "real_ticket_model.pkl"
LIVE_TICKETS_PATH = ROOT / "data" / "live_tickets.json"
 
CATEGORIES = ["Refund", "Delivery", "Product", "Payment", "Account"]
PRIORITIES = ["High", "Medium", "Low"]
SENTIMENTS = ["Angry", "Neutral", "Happy"]
AGENTS = ["Rahul", "Priya", "Aman", "Neha"]
STATUSES = ["Open", "In Progress", "Resolved"]
 
# Bitext intent -> ResolveAI category ("contact" intents are dropped: they are not an issue type)
INTENT_TO_CATEGORY = {
    "get_refund": "Refund", "track_refund": "Refund", "check_refund_policy": "Refund", "cancel_order": "Refund",
    "delivery_options": "Delivery", "delivery_period": "Delivery", "track_order": "Delivery",
    "change_shipping_address": "Delivery", "set_up_shipping_address": "Delivery",
    "place_order": "Product", "change_order": "Product", "complaint": "Product", "review": "Product",
    "payment_issue": "Payment", "check_payment_methods": "Payment", "check_invoice": "Payment",
    "get_invoice": "Payment", "check_cancellation_fee": "Payment",
    "create_account": "Account", "delete_account": "Account", "edit_account": "Account",
    "recover_password": "Account", "registration_problems": "Account", "switch_account": "Account",
    "newsletter_subscription": "Account",
}
HIGH_INTENTS = {"payment_issue", "get_refund", "track_refund", "complaint", "recover_password",
                "registration_problems", "cancel_order"}
LOW_INTENTS = {"review", "newsletter_subscription", "check_payment_methods", "delivery_options",
               "check_refund_policy", "check_cancellation_fee", "create_account",
               "set_up_shipping_address", "check_invoice"}
URGENT_RE = re.compile(r"\b(urgent|urgently|asap|immediately|right now|today|fraud|scam|charged twice|double|"
                       r"debited|deducted|not working|crash\w*|blocked|hacked|stolen|consumer court|legal|"
                       r"jaldi|turant|kat gaya|kat gaye)\b|!!", re.IGNORECASE)
ANGRY_RE = re.compile(r"\b(damn|goddamn|fucking|fuck|shit|worst|terrible|horrible|pathetic|useless|ridiculous|"
                      r"angry|furious|frustrated|disappointed|unacceptable|complain\w*|bakwas|ghatiya|pagal)\b",
                      re.IGNORECASE)
HAPPY_RE = re.compile(r"\b(thank\w*|thx|appreciate\w*|great|love|awesome|amazing|excellent|happy|"
                      r"wonderful|good job|dhanyawad|badhiya|mast)\b", re.IGNORECASE)
 
# Rule-based fallback keywords (used only if no model can be trained)
RULE_KEYWORDS = {
    "Refund": r"refund|money back|return|cancel|wapas|रिफंड",
    "Delivery": r"deliver|shipping|ship|track|courier|late|parcel|address|order kahan|डिलीवरी",
    "Payment": r"payment|paid|pay\b|card|upi|invoice|bill|debit|deduct|charge|kat gaya|पेमेंट|भुगतान",
    "Account": r"account|login|password|otp|sign ?up|register|profile|email|खाता|लॉगिन",
    "Product": r"product|item|damaged|broken|quality|wrong item|app|crash|bug|review|complaint",
}
 
 
def label_bitext(df: pd.DataFrame) -> pd.DataFrame:
    """Map Bitext intents to our 5 categories + documented labelling rules for priority & sentiment
    (the public dataset has intent / category / linguistic tags, but no priority or sentiment)."""
    df = df[df["intent"].isin(INTENT_TO_CATEGORY)].copy()
    tags = df["tags"].fillna("").astype(str)
    text = df["utterance"].astype(str)
 
    def _priority(t, intent, tg):
        if intent in HIGH_INTENTS or "W" in tg or URGENT_RE.search(t):
            return "High"
        if intent in LOW_INTENTS:
            return "Low"
        return "Medium"
 
    def _sentiment(t, intent, tg):
        if "W" in tg or intent == "complaint" or ANGRY_RE.search(t):
            return "Angry"
        if HAPPY_RE.search(t) or "P" in tg:
            return "Happy"
        return "Neutral"
 
    return pd.DataFrame({
        "ticket_text": text,
        "category": df["intent"].map(INTENT_TO_CATEGORY),
        "priority": [_priority(t, i, g) for t, i, g in zip(text, df["intent"], tags)],
        "sentiment": [_sentiment(t, i, g) for t, i, g in zip(text, df["intent"], tags)],
        "source": "bitext_github",
    })
 
 
def load_local_multilingual() -> pd.DataFrame:
    """Hinglish + Hindi tickets already in this repo (data/support_tickets.csv), mapped to the new labels,
    so customers writing in Hinglish / Hindi are still understood."""
    csv = ROOT / "data" / "support_tickets.csv"
    if not csv.exists():
        return pd.DataFrame()
    d = pd.read_csv(csv)
    cat_map = {"Refund": "Refund", "Order Late": "Delivery", "Payment Failed": "Payment",
               "Account": "Account", "Bug": "Product", "Fraud": "Account"}
    d = d[d["category"].isin(cat_map)]
    return pd.DataFrame({
        "ticket_text": d["ticket_text"].astype(str),
        "category": d["category"].map(cat_map),
        "priority": d["priority"].str.title(),
        "sentiment": d["sentiment"].map({"Negative": "Angry", "Neutral": "Neutral", "Positive": "Happy"}),
        "language": d.get("language", "English"),
        "source": "repo_" + d.get("language", "English").astype(str).str.lower(),
    }).dropna()
 
 
def download_bitext() -> pd.DataFrame | None:
    if REAL_DATA_CACHE.exists():
        try:
            return pd.read_csv(REAL_DATA_CACHE)
        except Exception:  # noqa: BLE001
            pass
    for mirror in _BITEXT_MIRRORS:
        try:
            parts = [pd.read_csv(mirror.format(split=s), storage_options={"User-Agent": "ResolveAI"})
                     for s in _BITEXT_FILES]
            raw = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["utterance"])
            if len(raw) < 5000:
                continue
            try:
                REAL_DATA_CACHE.parent.mkdir(parents=True, exist_ok=True)
                raw.to_csv(REAL_DATA_CACHE, index=False)
            except Exception:  # noqa: BLE001  (read-only disk is fine)
                pass
            return raw
        except Exception:  # noqa: BLE001  try the next mirror
            continue
    return None
 
 
def _make_pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True,
                                 max_features=20000)),
    ])
    return Pipeline([("tfidf", feats),
                     ("clf", LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"))])
 
 
@st.cache_resource(show_spinner="📥 Downloading real support tickets from GitHub and training the model...")
def get_ticket_model() -> dict:
    """Returns {"mode": "ml"|"rules", "pipes": {...}, "metrics": {...}, ...}. Never raises."""
    try:
        import joblib
        if REAL_MODEL_PATH.exists():
            try:
                bundle = joblib.load(REAL_MODEL_PATH)
                if bundle.get("version") == 2:
                    return bundle
            except Exception:  # noqa: BLE001  corrupted / old pickle -> retrain
                pass
 
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
        from sklearn.model_selection import train_test_split
 
        raw = download_bitext()
        frames, source = [], []
        if raw is not None:
            frames.append(label_bitext(raw).assign(language="English"))
            source.append(f"Bitext Customer Service dataset from GitHub ({len(frames[0]):,} tickets)")
        local = load_local_multilingual()
        if not local.empty:
            multi = local[local["language"] != "English"] if raw is not None else local
            if not multi.empty:
                frames.append(multi)
                source.append(f"repo data/support_tickets.csv ({len(multi):,} "
                              f"{'Hinglish + Hindi' if raw is not None else ''} tickets)".replace("  ", " "))
        if not frames:
            raise RuntimeError("no training data available")
        data = pd.concat(frames, ignore_index=True).dropna(subset=["ticket_text"])
        data = data.drop_duplicates(subset=["ticket_text"]).reset_index(drop=True)
 
        train_df, test_df = train_test_split(data, test_size=0.2, random_state=42, stratify=data["category"])
        pipes, metrics = {}, {}
        for task, classes in (("category", CATEGORIES), ("priority", PRIORITIES), ("sentiment", SENTIMENTS)):
            pipe = _make_pipeline().fit(train_df["ticket_text"], train_df[task])
            pred = pipe.predict(test_df["ticket_text"])
            real_mask = (test_df["source"] == "bitext_github").values
            metrics[task] = {
                "accuracy": float(accuracy_score(test_df[task], pred)),
                "f1_macro": float(f1_score(test_df[task], pred, average="macro")),
                "accuracy_real_only": float(accuracy_score(test_df[task][real_mask], pred[real_mask]))
                if real_mask.any() else None,
                "confusion_matrix": confusion_matrix(test_df[task], pred, labels=classes).tolist(),
                "classes": classes,
            }
            pipes[task] = pipe
        bundle = {
            "version": 2, "mode": "ml", "pipes": pipes, "metrics": metrics,
            "n_rows": int(len(data)), "n_train": int(len(train_df)), "n_test": int(len(test_df)),
            "n_real": int((data["source"] == "bitext_github").sum()),
            "source": " + ".join(source), "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "label_counts": {t: data[t].value_counts().to_dict() for t in ("category", "priority", "sentiment")},
        }
        try:
            REAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, REAL_MODEL_PATH, compress=3)
        except Exception:  # noqa: BLE001
            pass
        return bundle
    except Exception as exc:  # noqa: BLE001  -> rule-based fallback, app keeps running
        return {"mode": "rules", "pipes": {}, "metrics": {}, "n_rows": 0, "n_real": 0,
                "source": "rule-based fallback", "error": f"{type(exc).__name__}: {exc}"}
 
 
def _rule_predict(text: str) -> dict:
    t = text.lower()
    scores = {c: len(re.findall(p, t)) for c, p in RULE_KEYWORDS.items()}
    cat = max(scores, key=scores.get) if max(scores.values()) > 0 else "Product"
    pri = "High" if URGENT_RE.search(text) else ("Low" if HAPPY_RE.search(text) else "Medium")
    sen = "Angry" if ANGRY_RE.search(text) else ("Happy" if HAPPY_RE.search(text) else "Neutral")
    return {"category": {"label": cat, "confidence": None}, "priority": {"label": pri, "confidence": None},
            "sentiment": {"label": sen, "confidence": None}, "mode": "rules"}
 
 
def predict_ticket(text: str) -> dict:
    model = get_ticket_model()
    if model.get("mode") != "ml":
        return _rule_predict(text)
    try:
        out = {"mode": "ml"}
        for task, pipe in model["pipes"].items():
            proba = pipe.predict_proba([text])[0]
            i = int(np.argmax(proba))
            out[task] = {"label": str(pipe.classes_[i]), "confidence": float(proba[i]),
                         "probabilities": {str(c): float(p) for c, p in zip(pipe.classes_, proba)}}
        return out
    except Exception:  # noqa: BLE001
        return _rule_predict(text)
 
 
def explain_ticket(text: str, task: str, label: str, top_k: int = 8) -> list[tuple[str, float]]:
    """Linear SHAP-style attribution for Logistic Regression: coef[label] * tfidf(x), folded to words,
    reported as points (share of total evidence, scaled to 100)."""
    model = get_ticket_model()
    if model.get("mode") != "ml":
        found = [w for w in re.findall(r"[\w']+", text.lower()) if re.search(
            "|".join(RULE_KEYWORDS.values()) + "|" + URGENT_RE.pattern, w)]
        return [(w, round(100 / max(1, len(found)), 1)) for w in found[:top_k]]
    pipe = model["pipes"][task]
    feats, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = feats.transform([text])
    names = feats.get_feature_names_out()
    ci = list(clf.classes_).index(label)
    coef = clf.coef_[ci] if clf.coef_.shape[0] > 1 else clf.coef_[0]
    tokens = re.findall(r"\w+", text.lower())
    contrib: dict[str, float] = {}
    for j, val in zip(x.indices, x.data):
        v = float(coef[j] * val)
        kind, feat = names[j].split("__", 1)
        if kind == "word":
            contrib[feat] = contrib.get(feat, 0.0) + v
        else:
            ng = feat.strip()
            owners = sorted({t for t in tokens if ng and ng in t}) or [ng]
            for o in owners:
                contrib[o] = contrib.get(o, 0.0) + v / len(owners)
    total = sum(abs(v) for v in contrib.values()) or 1.0
    items = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:top_k]
    return [(k, round(100 * v / total, 1)) for k, v in items]
 
 
# ---------------------------------------------------------------------------
# Fraud / escalation helpers (use the project engine rules when available)
# ---------------------------------------------------------------------------
_FRAUD_FALLBACK = re.compile(
    r"((share|send|bhejo|de do|batao|tell|give|asking|maang)\W.{0,40}(otp|password|upi pin|\bpin\b|cvv))|"
    r"((otp|password|upi pin|cvv).{0,40}(share|send|bhejo|de do|batao|tell|give))|any\s?desk|lottery",
    re.IGNORECASE)
 
 
def fraud_check(text: str) -> dict:
    try:
        from src.intelligence import detect_fraud
        return detect_fraud(text)
    except Exception:  # noqa: BLE001
        hit = bool(_FRAUD_FALLBACK.search(text or ""))
        return {"is_fraud": hit, "reasons": ["Asking for OTP / password / PIN"] if hit else [],
                "label": "FRAUD / SCAM - BLOCK" if hit else "SAFE"}
 
 
NEXT_ACTION_EN = {
    "Refund": "Forward to the Refund team: check refund status / RRN and update the customer within 24 hours.",
    "Delivery": "Forward to the Logistics team: get live courier status and apply the delay coupon.",
    "Product": "Forward to the Product / Tech team: collect order details, photos or screenshots.",
    "Payment": "Forward to the Payments team: verify bank reversal using the transaction ID / UTR.",
    "Account": "Forward to the Account team: verify identity and resolve the account issue.",
}
FRAUD_ACTION_EN = "FRAUD - BLOCK: forward to the Security team now, block the number, share the 1930 cyber-crime helpline."
 
 
def english_next_action(category: str, is_fraud: bool, escalate: bool) -> str:
    action = FRAUD_ACTION_EN if is_fraud else NEXT_ACTION_EN.get(category, "Assign to the support team.")
    return ("ESCALATE TO MANAGER + " + action) if escalate and not is_fraud else action
 
 
def english_summary(text: str, p: dict, escalate: bool) -> str:
    short = re.sub(r"\s+", " ", text).strip()
    short = short if len(short) < 90 else short[:87] + "..."
    urgency = {"High": "needs immediate attention", "Medium": "should be handled today",
               "Low": "is routine"}.get(p["priority"]["label"], "")
    return (f"Customer reports a {p['category']['label']} issue ({p['sentiment']['label'].lower()} tone): \"{short}\"\n"
            f"Priority {p['priority']['label']} - {urgency}" + (" - ESCALATE to manager." if escalate else "."))
 
 
FALLBACK_REPLY = {
    "Refund": "Hi, sorry for the trouble. Refunds reach your account within 5-7 business days after they are initiated. "
              "If it has been longer, please share your order ID and we will send the bank reference number within 24 hours.",
    "Delivery": "Hi, sorry for the delay. We are checking with our delivery partner and will update you within 24 hours.",
    "Product": "Hi, thanks for reporting this. Please share your order ID and a photo or screenshot so our team can fix it quickly.",
    "Payment": "Hi, don't worry, your money is safe. Failed payments are auto-reversed by the bank (UPI within 48 hours, "
               "cards within 5-7 business days). Share the transaction ID if it does not arrive.",
    "Account": "Hi, we can help with your account. Please use 'Forgot Password' / 'Resend OTP'; our account team will "
               "verify your identity and help within 24 hours.",
}
FRAUD_REPLY = ("IMPORTANT: we will never ask for your OTP, password, UPI PIN or CVV. This is a scam - please do not share "
               "anything, block the number and report it at 1930 / cybercrime.gov.in.")
 
 
# ===========================================================================
# Backend client (direct engine OR FastAPI) - never crashes the app
# ===========================================================================
@st.cache_resource(show_spinner="🚀 Booting ResolveAI (first run trains the models, ~1-2 min)...")
def get_engine():
    try:
        from src.pipeline import ResolveAIEngine
        eng = ResolveAIEngine()
        _ = eng.responder        # warm up MiniLM + FAISS
        return eng
    except Exception as exc:  # noqa: BLE001
        print(f"[streamlit] engine unavailable -> fallback mode: {exc}")
        return None
 
 
@st.cache_resource
def get_simulator():
    try:
        from src.pipeline import TicketSimulator
        return TicketSimulator()
    except Exception:  # noqa: BLE001
        return None
 
 
class Backend:
    def __init__(self):
        self.api = API_URL
        self.eng = None if self.api else get_engine()
 
    @property
    def ok(self) -> bool:
        return bool(self.api) or self.eng is not None
 
    def _post(self, path, payload):
        import httpx
        r = httpx.post(f"{self.api}{path}", json=payload, timeout=90)
        r.raise_for_status()
        return r.json()
 
    def analyze(self, text, customer_id=None, use_llm=True):
        try:
            if self.api:
                return self._post("/predict_ticket", {"ticket_text": text, "customer_id": customer_id,
                                                      "use_llm": use_llm})
            if self.eng is not None:
                return self.eng.analyze(text, customer_id or None, use_llm=use_llm)
        except Exception as exc:  # noqa: BLE001
            print(f"[streamlit] analyze failed -> fallback: {exc}")
        return None
 
    def analyze_fast(self, text, customer_id=None, source="simulation"):
        try:
            if self.api:
                import httpx
                return httpx.get(f"{self.api}/simulate", timeout=60).json()
            if self.eng is not None:
                r = self.eng.analyze(text, customer_id, use_llm=False, explain=False, similar=False, source=source)
                return {k: r[k] for k in ("ticket_text", "customer_id", "category", "priority", "sentiment",
                                          "language")} | {"fraud": r["fraud"]["label"],
                                                          "escalation": r["escalation"]["label"]}
        except Exception as exc:  # noqa: BLE001
            print(f"[streamlit] fast analyze failed -> fallback: {exc}")
        f = fraud_check(text)
        return {"ticket_text": text, "customer_id": customer_id, "category": "", "priority": "", "sentiment": "",
                "language": "", "fraud": f["label"], "escalation": "NORMAL"}
 
    def ask(self, q):
        try:
            if self.api:
                return self._post("/ask_rag", {"question": q})
            if self.eng is not None:
                return self.eng.ask(q)
        except Exception as exc:  # noqa: BLE001
            print(f"[streamlit] ask failed: {exc}")
        return {"answer": "Policy search is unavailable right now. Please check faq.txt.", "engine": "unavailable",
                "sources": []}
 
    def stats(self):
        try:
            if self.api:
                import httpx
                return httpx.get(f"{self.api}/get_stats", timeout=60).json()
            if self.eng is not None:
                return self.eng.stats()
        except Exception as exc:  # noqa: BLE001
            print(f"[streamlit] stats failed: {exc}")
        return {}
 
    def metrics(self):
        if self.api or self.eng is None:
            return None
        return self.eng.bundle["metrics"], {t: i for t, i in self.eng.bundle["tasks"].items()}
 
    @property
    def llm_on(self):
        if self.api:
            return True
        try:
            return self.eng is not None and self.eng.responder.gemini.available
        except Exception:  # noqa: BLE001
            return False
 
 
backend = Backend()
ticket_model = get_ticket_model()
 
PLOT_LAYOUT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   margin=dict(l=10, r=10, t=40, b=10), font=dict(family="Inter"))
CAT_COLORS = {"Refund": "#a78bfa", "Payment Failed": "#22d3ee", "Order Late": "#f59e0b",
              "Account": "#60a5fa", "Bug": "#34d399", "Fraud": "#ef4444",
              "Payment": "#22d3ee", "Delivery": "#f59e0b", "Product": "#34d399"}
PRIO_CSS = {"High": "HIGH", "Medium": "MEDIUM", "Low": "LOW", "HIGH": "HIGH", "MEDIUM": "MEDIUM", "LOW": "LOW"}
PRIO_ICON = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}
SENT_CSS = {"Angry": "Negative", "Happy": "Positive", "Neutral": "Neutral",
            "Negative": "Negative", "Positive": "Positive"}
SENT_ICON = {"Angry": "😠", "Happy": "😊", "Neutral": "😐"}
 
SAMPLES = {
    "🇮🇳 Hinglish - Refund (urgent)": "Bhaiya refund kab aayega, 5 din ho gaye, urgent hai",
    "🇮🇳 Hinglish - Payment debited, order not confirmed": "Mera payment kat gaya par order confirm nahi hua, Rs 1299 debit ho gaye!!",
    "🇮🇳 Hinglish - App crash": "App baar baar crash ho raha hai, cart khulte hi band ho jata hai",
    "🚨 Hinglish - OTP scam": "Mera OTP share kar do refund ke liye chahiye, customer care wala bol raha hai",
    "🇮🇳 Hinglish - Order late (angry)": "Mera order abhi tak nahi aaya, 7 din ho gaye. Bakwas service!",
    "🇬🇧 English - Angry + legal": "This is the third time I am complaining! Pathetic service, my phone order is 10 days late. I will go to consumer court.",
    "🇬🇧 English - Account": "Hi team, I am not receiving the OTP to login to my account. Please help, thanks!",
    "🇬🇧 English - Happy feedback": "Thanks a lot for the quick delivery, great service! How can I leave a review?",
    "🇮🇳 Hindi - Refund": "मेरा रिफंड अभी तक नहीं आया, 7 दिन हो गए, तुरंत समाधान करें!",
}
 
 
def badge(text, cls):
    return f'<span class="badge {cls}">{text}</span>'
 
 
def kpi(col, label, value):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>',
                 unsafe_allow_html=True)
 
 
def category_bar(counts: dict, height=330, title="Tickets by category"):
    cc = pd.Series(counts or {}, dtype="float").sort_values(ascending=True)
    fig = go.Figure(go.Bar(x=cc.values, y=cc.index, orientation="h", text=cc.values.astype(int),
                           textposition="outside", marker_color=[CAT_COLORS.get(c, "#94a3b8") for c in cc.index]))
    fig.update_layout(**PLOT_LAYOUT, height=height, title=title)
    return fig
 
 
OLD_TO_NEW_CATEGORY = {"Order Late": "Delivery", "Payment Failed": "Payment", "Bug": "Product"}
 
 
def unify_counts(counts: dict) -> dict:
    """Engine history uses the v1 category names; show them with the v2 names."""
    out: dict = {}
    for k, v in (counts or {}).items():
        k2 = OLD_TO_NEW_CATEGORY.get(k, k)
        out[k2] = out.get(k2, 0) + v
    return out
 
 
def english_root_cause(stats: dict, live: list[dict]) -> str | None:
    share = unify_counts((stats.get("this_week") or {}).get("category_share_pct") or {})
    if share:
        cat, pct = max(share.items(), key=lambda kv: kv[1])
        return f"This week, {pct:.0f}% of tickets are about {cat}"
    if live:
        s = pd.Series([t["category"] for t in live]).value_counts(normalize=True) * 100
        return f"This week, {s.iloc[0]:.0f}% of tickets are about {s.index[0]}"
    return None
 
 
# ===========================================================================
# FEATURE 2 - Live tickets store (session_state + JSON file, survives refresh)
# ===========================================================================
_FILE_LOCK = threading.Lock()
 
 
def _load_live_tickets() -> list[dict]:
    try:
        if LIVE_TICKETS_PATH.exists():
            data = json.loads(LIVE_TICKETS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
    except Exception:  # noqa: BLE001
        pass
    return []
 
 
def _save_live_tickets() -> None:
    try:
        with _FILE_LOCK:
            LIVE_TICKETS_PATH.parent.mkdir(parents=True, exist_ok=True)
            LIVE_TICKETS_PATH.write_text(json.dumps(st.session_state["live_tickets"][:500], ensure_ascii=False,
                                                    indent=1), encoding="utf-8")
    except Exception:  # noqa: BLE001  (read-only disk -> session_state still keeps it)
        pass
 
 
if "live_tickets" not in st.session_state:
    st.session_state["live_tickets"] = _load_live_tickets()
 
 
def _next_ticket_id() -> str:
    nums = [int(t["id"].split("-")[1]) for t in st.session_state["live_tickets"]
            if str(t.get("id", "")).startswith("TKT-") and t["id"].split("-")[1].isdigit()]
    return f"TKT-{(max(nums) + 1) if nums else 1:04d}"
 
 
def add_live_ticket(name: str, issue: str, source: str = "Customer form") -> dict:
    p = predict_ticket(issue)
    f = fraud_check(issue)
    same_name = sum(1 for t in st.session_state["live_tickets"]
                    if t.get("name", "").strip().lower() == name.strip().lower()) + 1
    sent_conf = p["sentiment"].get("confidence") or 0
    escalate = (same_name >= 3 or f["is_fraud"] or
                (p["sentiment"]["label"] == "Angry" and p["priority"]["label"] == "High" and sent_conf >= 0.85))
    ticket = {
        "id": _next_ticket_id(), "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "name": name.strip(), "issue": issue.strip(),
        "category": p["category"]["label"], "priority": "High" if f["is_fraud"] else p["priority"]["label"],
        "sentiment": p["sentiment"]["label"],
        "confidence": round(float(p["category"].get("confidence") or 0), 2),
        "fraud": "FRAUD / SCAM - BLOCK" if f["is_fraud"] else "SAFE",
        "escalation": "ESCALATE TO MANAGER" if escalate else "NORMAL",
        "agent": "Unassigned", "status": "Open", "source": source, "model": p["mode"],
    }
    st.session_state["live_tickets"].insert(0, ticket)
    st.session_state["live_tickets"] = st.session_state["live_tickets"][:500]
    _save_live_tickets()
    return ticket
 
 
def assign_ticket(ticket_id: str, agent: str, status: str) -> None:
    for t in st.session_state["live_tickets"]:
        if t["id"] == ticket_id:
            t["agent"], t["status"] = agent, status
            t["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _save_live_tickets()
 
 
# ---------------------------------------------------------------------------
# HERO + KPIs
# ---------------------------------------------------------------------------
st.markdown("""<div class="hero"><h1>🎯 ResolveAI - by Shivam Singh Chauhan</h1>
<p>Smart Customer Support Intelligence · Category + Priority + Sentiment (ML on real tickets) · Explainability ·
RAG + Gemini auto-replies · Fraud blocking · Auto-escalation · Agent assignment · English / Hinglish / Hindi tickets</p></div>""",
            unsafe_allow_html=True)
 
stats = backend.stats()
live_all = st.session_state["live_tickets"]
k1, k2, k3, k4, k5 = st.columns(5)
kpi(k1, "Total Tickets", f"{stats.get('total_tickets', 0) + len(live_all):,}")
kpi(k2, "🔴 HIGH Priority", f"{stats.get('high_priority', 0) + sum(t['priority'] == 'High' for t in live_all):,}")
kpi(k3, "🚨 Fraud Detected", f"{stats.get('fraud_detected', 0) + sum(t['fraud'] != 'SAFE' for t in live_all):,}")
kpi(k4, "⏱ Avg Resolution", f"{stats.get('avg_resolution_hours', '-')} h")
kpi(k5, "⬆ Escalated", f"{stats.get('escalated', 0) + sum(t['escalation'] != 'NORMAL' for t in live_all):,}")
 
root = english_root_cause(stats, live_all)
if root:
    st.markdown(f'<div class="root">📌 Root cause: {root}</div>', unsafe_allow_html=True)
 
if ticket_model.get("mode") == "ml":
    m = ticket_model["metrics"]
    st.markdown(
        f'<div class="acc">🤖 ML model (TF-IDF + Logistic Regression) · trained on {ticket_model["n_rows"]:,} tickets '
        f'({ticket_model["n_real"]:,} real from GitHub) · Test accuracy: Category {m["category"]["accuracy"]:.1%} · '
        f'Priority {m["priority"]["accuracy"]:.1%} · Sentiment {m["sentiment"]["accuracy"]:.1%}</div>',
        unsafe_allow_html=True)
else:
    st.warning("ML model unavailable - using rule-based fallback. " + ticket_model.get("error", ""))
 
tab1, tab5, tab2, tab3, tab4 = st.tabs(["🎫 Analyze Ticket", "🎟 Live Tickets & Agents", "📡 Live Simulation",
                                        "📚 Ask Policy (RAG)", "📊 Analytics & Models"])
 
# ---------------------------------------------------------------------------
# TAB 1 - Analyze
# ---------------------------------------------------------------------------
with tab1:
    left, right = st.columns([5, 7], gap="large")
    with left:
        st.markdown('<div class="sec">Customer ticket</div>', unsafe_allow_html=True)
        sample = st.selectbox("Try a sample ticket", list(SAMPLES.keys()))
        text = st.text_area("Ticket text", value=SAMPLES[sample], height=140,
                            placeholder="e.g. Where is my refund? It has been 5 days.")
        c1, c2 = st.columns(2)
        customer_id = c1.text_input("Customer ID (3+ tickets ⇒ escalation)", value="CUST1001")
        use_llm = c2.toggle("Use Gemini LLM", value=True, help="Off / no API key ⇒ FAQ-grounded template reply")
        go_btn = st.button("⚡ Analyze Ticket", type="primary", use_container_width=True)
 
        st.markdown('<div class="sec">Or upload</div>', unsafe_allow_html=True)
        up = st.file_uploader("Upload .txt (one ticket) or .csv (column: ticket_text)", type=["txt", "csv"])
        if up is not None and up.name.endswith(".txt"):
            text = up.read().decode("utf-8", errors="ignore").strip()
            go_btn = True
        elif up is not None and up.name.endswith(".csv"):
            bdf = pd.read_csv(up)
            col = "ticket_text" if "ticket_text" in bdf.columns else bdf.columns[0]
            rows = []
            prog = st.progress(0.0, text="Analysing tickets...")
            items = bdf[col].dropna().astype(str).tolist()[:300]
            for i, t in enumerate(items):
                p = predict_ticket(t)
                f = fraud_check(t)
                rows.append({"ticket_text": t, "category": p["category"]["label"],
                             "priority": "High" if f["is_fraud"] else p["priority"]["label"],
                             "sentiment": p["sentiment"]["label"], "fraud": f["label"]})
                prog.progress((i + 1) / len(items))
            out = pd.DataFrame(rows)
            st.dataframe(out, use_container_width=True, height=280)
            st.download_button("⬇ Download results CSV", out.to_csv(index=False).encode("utf-8"),
                               "resolveai_predictions.csv", "text/csv")
 
        if not backend.llm_on:
            st.info("💡 Gemini key not set - replies come from the FAQ-grounded template engine. "
                    "Add GEMINI_API_KEY in .env or Streamlit secrets for LLM replies.")
 
    with right:
        if go_btn and text.strip():
            with st.spinner("Running ML + explainability + RAG + Gemini..."):
                ml_pred = predict_ticket(text.strip())
                eng_res = backend.analyze(text.strip(), customer_id.strip() or None, use_llm)
                st.session_state["last"] = {"text": text.strip(), "pred": ml_pred, "eng": eng_res}
            if up is None:
                st.rerun()           # refresh KPIs / chart with the new ticket
        last = st.session_state.get("last")
        if not last or "pred" not in last:
            st.markdown('<div class="card"><h4>👈 Type a ticket and click Analyze</h4>'
                        '<p style="color:#94a3b8">The result card appears here: Category, Priority (🔴/🟡/🟢), '
                        'Sentiment, 2-line Summary, Auto-Reply (in the customer\'s language), Next Action, '
                        'Fraud & Escalation badges and the explanation.</p></div>', unsafe_allow_html=True)
        else:
            p, res, ttext = last["pred"], last.get("eng"), last["text"]
            fraud = (res or {}).get("fraud") or fraud_check(ttext)
            esc = (res or {}).get("escalation") or {"escalate": False, "reasons": []}
            sent_conf = p["sentiment"].get("confidence") or 0
            if p["sentiment"]["label"] == "Angry" and p["priority"]["label"] == "High" and sent_conf >= 0.85 \
                    and not esc.get("escalate"):
                esc = {"escalate": True, "reasons": esc.get("reasons", []) + [f"Very angry customer ({sent_conf:.0%})"]}
            pr = "High" if fraud.get("is_fraud") else p["priority"]["label"]
            lang = (res or {}).get("language", "")
            badges = (badge(f"📂 {p['category']['label']}", "cat") +
                      badge(f"{PRIO_ICON.get(pr, '')} {pr.upper()} PRIORITY", PRIO_CSS.get(pr, "neu")) +
                      badge(f"{SENT_ICON.get(p['sentiment']['label'], '💬')} {p['sentiment']['label']}",
                            SENT_CSS.get(p["sentiment"]["label"], "Neutral")) +
                      (badge(f"🌐 {lang}", "neu") if lang else ""))
            if fraud.get("is_fraud"):
                badges += badge("🚨 FRAUD / SCAM - BLOCK", "fraud")
            if esc.get("escalate"):
                badges += badge("⬆ ESCALATE TO MANAGER", "esc")
            if p["mode"] == "ml":
                conf = (f"category {p['category']['confidence']:.0%} · priority {p['priority']['confidence']:.0%} · "
                        f"sentiment {p['sentiment']['confidence']:.0%} · model: TF-IDF + Logistic Regression "
                        f"(real data)" + (f" · {res['latency_ms']} ms" if res else ""))
            else:
                conf = "rule-based fallback (ML model unavailable)"
            st.markdown(f'<div class="card">{badges}<div style="color:#64748b;font-size:.78rem;margin-top:8px">'
                        f'confidence: {conf}</div></div>', unsafe_allow_html=True)
 
            if fraud.get("is_fraud") or esc.get("escalate"):
                reasons = list(fraud.get("reasons", [])) + list(esc.get("reasons", []))
                st.error("**Alert:** " + " · ".join(dict.fromkeys(reasons)))
 
            ai = (res or {}).get("ai") or {}
            engine_name = ai.get("engine", "template (built-in fallback)")
            if engine_name.startswith("Gemini") and ai.get("summary"):
                summary = ai["summary"]
            else:
                summary = english_summary(ttext, {**p, "priority": {"label": pr}}, esc.get("escalate", False))
            next_action = english_next_action(p["category"]["label"], fraud.get("is_fraud", False),
                                              esc.get("escalate", False))
            reply = ai.get("reply") or (FRAUD_REPLY if fraud.get("is_fraud")
                                        else FALLBACK_REPLY.get(p["category"]["label"], ""))
            summary_html = summary.replace("\n", "<br>")
            st.markdown(f'<div class="card"><div class="sec">📝 2-line summary</div>'
                        f'<div style="color:#e2e8f0">{summary_html}</div>'
                        f'<div class="sec">➡ Next action</div><div style="color:#fde68a;font-weight:600">'
                        f'{next_action}</div>'
                        f'<div style="color:#64748b;font-size:.75rem;margin-top:8px">engine: {engine_name}</div>'
                        f'</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec">✉ Auto-reply draft (editable, in the customer\'s language)</div>',
                        unsafe_allow_html=True)
            st.text_area("reply", reply, height=130, label_visibility="collapsed")
            if ai.get("llm_error"):
                st.caption(f"Gemini error, used fallback: {ai['llm_error']}")
 
            e1, e2 = st.columns([3, 2])
            with e1:
                contrib = explain_ticket(ttext, "priority", p["priority"]["label"])
                if contrib:
                    df = pd.DataFrame(contrib, columns=["feature", "points"]).iloc[::-1]
                    fig = go.Figure(go.Bar(x=df["points"], y=df["feature"], orientation="h",
                                           marker_color=["#ef4444" if v > 0 else "#22c55e" for v in df["points"]],
                                           text=[f"{v:+.0f}" for v in df["points"]], textposition="outside"))
                    fig.update_layout(**{**PLOT_LAYOUT, "margin": dict(l=10, r=60, t=40, b=10)}, height=300,
                                      title=f"Why {p['priority']['label']} priority? (word contribution, points)")
                    st.plotly_chart(fig, use_container_width=True)
                    top = [f"'{w}' ({v:+.0f} pts)" for w, v in contrib if v > 0][:3]
                    method = "linear SHAP on Logistic Regression" if p["mode"] == "ml" else "matched keywords"
                    st.caption(f"🧠 {p['priority']['label']} priority mainly because of "
                               f"{', '.join(top) if top else 'no single dominant word'} · method: {method}")
            with e2:
                if ai.get("sources"):
                    st.markdown('<div class="sec">📚 RAG sources (faq.txt)</div>', unsafe_allow_html=True)
                    for s in ai.get("sources", []):
                        st.markdown(f"- **{s['title']}** · sim {s['score']}")
                if res and res.get("similar_tickets"):
                    st.markdown('<div class="sec">🔎 Similar past tickets (FAISS)</div>', unsafe_allow_html=True)
                    for s in res["similar_tickets"]:
                        st.markdown(f"- _{s['ticket_text'][:70]}_ → `{s['category']}` / `{s['priority']}`")
                if res and res.get("urgent_words"):
                    st.markdown('<div class="sec">⚠ Urgent words</div>', unsafe_allow_html=True)
                    st.markdown(" ".join(badge(w, "HIGH") for w in res["urgent_words"]), unsafe_allow_html=True)
 
    counts = unify_counts(stats.get("category_counts", {}))
    for t in live_all:
        counts[t["category"]] = counts.get(t["category"], 0) + 1
    st.plotly_chart(category_bar(counts), use_container_width=True)
 
# ---------------------------------------------------------------------------
# TAB 5 - Live tickets: submit real ticket + assign agent + filters
# ---------------------------------------------------------------------------
with tab5:
    st.markdown("#### 🎟 Live Tickets")
    f_left, f_right = st.columns(2, gap="large")
    with f_left:
        st.markdown('<div class="sec">📝 Submit Real Ticket</div>', unsafe_allow_html=True)
        with st.form("submit_ticket", clear_on_submit=True):
            name = st.text_input("Customer name", placeholder="e.g. Rohit Sharma")
            issue = st.text_area("Issue", height=110, placeholder="Describe the problem...")
            submitted = st.form_submit_button("📨 Submit Ticket", type="primary", use_container_width=True)
        if submitted:
            if not name.strip() or len(issue.strip()) < 3:
                st.warning("Please enter both a name and the issue.")
            else:
                tk = add_live_ticket(name, issue)
                st.session_state["just_added"] = tk["id"]
                st.rerun()
        if st.session_state.get("just_added"):
            tk = next((t for t in st.session_state["live_tickets"] if t["id"] == st.session_state["just_added"]),
                      None)
            if tk:
                extra = (badge("🚨 FRAUD / SCAM - BLOCK", "fraud") if tk["fraud"] != "SAFE" else "") + \
                        (badge("⬆ ESCALATE TO MANAGER", "esc") if tk["escalation"] != "NORMAL" else "")
                st.markdown(f'<div class="card live"><div class="sec">Ticket {tk["id"]} created · {tk["name"]}</div>'
                            f'{badge(tk["category"], "cat")}{badge(tk["priority"].upper(), PRIO_CSS[tk["priority"]])}'
                            f'{badge(tk["sentiment"], SENT_CSS[tk["sentiment"]])}{extra}</div>',
                            unsafe_allow_html=True)
 
    with f_right:
        st.markdown('<div class="sec">👤 Assign Agent</div>', unsafe_allow_html=True)
        tickets = st.session_state["live_tickets"]
        if not tickets:
            st.info("No live tickets yet. Submit a ticket or start the live simulation.")
        else:
            ids = [t["id"] for t in tickets]
            by_id = {t["id"]: t for t in tickets}
            sel = st.selectbox("Ticket", ids, format_func=lambda i: f"{i} · {by_id[i]['name']} · "
                                                                    f"{by_id[i]['issue'][:45]} "
                                                                    f"[{by_id[i]['agent']} / {by_id[i]['status']}]")
            a1, a2 = st.columns(2)
            cur = by_id[sel]
            agent = a1.selectbox("Agent", AGENTS, index=AGENTS.index(cur["agent"]) if cur["agent"] in AGENTS else 0)
            status = a2.selectbox("Status", STATUSES, index=STATUSES.index(cur["status"])
                                  if cur["status"] in STATUSES else 0)
            if st.button("✅ Assign", type="primary", use_container_width=True):
                assign_ticket(sel, agent, status)
                st.toast(f"{sel} assigned to {agent} · {status}", icon="✅")
                st.rerun()
 
    tickets = st.session_state["live_tickets"]
    s1, s2, s3, s4 = st.columns(4)
    kpi(s1, "Live Tickets", len(tickets))
    kpi(s2, "Open", sum(t["status"] == "Open" for t in tickets))
    kpi(s3, "In Progress", sum(t["status"] == "In Progress" for t in tickets))
    kpi(s4, "Resolved", sum(t["status"] == "Resolved" for t in tickets))
 
    st.markdown('<div class="sec">Filters</div>', unsafe_allow_html=True)
    g1, g2, g3 = st.columns([2, 2, 1])
    agent_f = g1.selectbox("Filter by agent", ["All"] + AGENTS + ["Unassigned"], key="flt_agent")
    status_f = g2.selectbox("Filter by status", ["All"] + STATUSES, key="flt_status")
    show_sim = g3.toggle("Show simulated", value=True, key="flt_sim")
    view = [t for t in tickets
            if (agent_f == "All" or t["agent"] == agent_f) and (status_f == "All" or t["status"] == status_f)
            and (show_sim or t.get("source") != "Simulation")]
    if view:
        vdf = pd.DataFrame(view)[["id", "name", "issue", "category", "priority", "sentiment", "agent", "status",
                                  "fraud", "escalation", "created", "source"]]
        vdf.columns = ["ID", "Name", "Issue", "Category", "Priority", "Sentiment", "Agent", "Status", "Fraud",
                       "Escalation", "Created", "Source"]
        colors = {"High": "#7f1d1d", "Medium": "#713f12", "Low": "#14532d",
                  "Open": "#1e3a8a", "In Progress": "#713f12", "Resolved": "#14532d"}
        styled = vdf.style.map(lambda v: f"background-color: {colors[v]}" if v in colors else "",
                               subset=["Priority", "Status"])
        st.dataframe(styled, use_container_width=True, height=420, hide_index=True)
        st.download_button("⬇ Download tickets CSV", vdf.to_csv(index=False).encode("utf-8"),
                           "resolveai_live_tickets.csv", "text/csv")
    else:
        st.info("No tickets match the selected filters.")
 
# ---------------------------------------------------------------------------
# TAB 2 - Live simulation (new ticket every 5 seconds)
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("#### <span class='dot'></span> Live support inbox", unsafe_allow_html=True)
    st.caption("A new ticket arrives every 5 seconds (real support queries + Hinglish + Hindi). The ML model "
               "classifies it, fraud is blocked and repeat customers are escalated. Simulated tickets also "
               "appear in Live Tickets, where they can be assigned to an agent.")
    live_on = st.toggle("▶ Start live simulation", value=False)
    if "feed" not in st.session_state:
        st.session_state["feed"] = []
 
    @st.fragment(run_every=5 if live_on else None)
    def live_feed():
        if live_on:
            sim = get_simulator()
            if sim is not None:
                t = sim.next()
            else:
                pool = SAMPLES.values()
                t = {"ticket_text": list(pool)[np.random.randint(len(SAMPLES))],
                     "customer_id": f"CUST{np.random.randint(2000, 9000)}"}
            r = backend.analyze_fast(t["ticket_text"], t["customer_id"])
            p = predict_ticket(t["ticket_text"])
            r["category"], r["priority"], r["sentiment"] = (p["category"]["label"], p["priority"]["label"],
                                                            p["sentiment"]["label"])
            if "FRAUD" in r["fraud"]:
                r["priority"] = "High"
            if not r.get("language"):
                r["language"] = "-"
            st.session_state["feed"].insert(0, r)
            st.session_state["feed"] = st.session_state["feed"][:40]
            add_live_ticket(t["customer_id"], t["ticket_text"], source="Simulation")
        feed = st.session_state["feed"]
        s = backend.stats()
        lt = st.session_state["live_tickets"]
        a, b, c, d = st.columns(4)
        kpi(a, "Total Tickets", f"{s.get('total_tickets', 0) + len(lt):,}")
        kpi(b, "🔴 HIGH Priority", f"{s.get('high_priority', 0) + sum(x['priority'] == 'High' for x in lt):,}")
        kpi(c, "🚨 Fraud Detected", f"{s.get('fraud_detected', 0) + sum(x['fraud'] != 'SAFE' for x in lt):,}")
        kpi(d, "📡 Live this session", f"{len(feed)}")
        if not feed:
            st.info("Toggle **Start live simulation** to stream tickets.")
            return
        n = feed[0]
        pr = n["priority"]
        extra = (badge("🚨 FRAUD / SCAM - BLOCK", "fraud") if "FRAUD" in n["fraud"] else "") + \
                (badge("⬆ ESCALATE TO MANAGER", "esc") if "ESCALATE" in n["escalation"] else "")
        st.markdown(f'<div class="card live"><div class="sec">New ticket · {n["customer_id"]}</div>'
                    f'<div style="color:#f8fafc;font-size:1.05rem;margin:6px 0 10px 0">“{n["ticket_text"]}”</div>'
                    f'{badge(n["category"], "cat")}{badge(pr.upper(), PRIO_CSS.get(pr, "neu"))}'
                    f'{badge(n["sentiment"], SENT_CSS.get(n["sentiment"], "Neutral"))}'
                    f'{badge(n["language"], "neu")}{extra}</div>', unsafe_allow_html=True)
        lc, rc = st.columns([3, 2])
        with lc:
            df = pd.DataFrame(feed)[["customer_id", "ticket_text", "category", "priority", "sentiment",
                                     "language", "fraud", "escalation"]]
            st.dataframe(df, use_container_width=True, height=330, hide_index=True)
        with rc:
            cnt = pd.Series([x["category"] for x in lt]).value_counts().to_dict() if lt else unify_counts(
                s.get("category_counts", {}))
            st.plotly_chart(category_bar(cnt, height=330, title="Live tickets by category"),
                            use_container_width=True, key=f"live_{len(feed)}")
 
    live_feed()
 
# ---------------------------------------------------------------------------
# TAB 3 - Ask the policy (RAG)
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("#### 📚 Ask the company policy (RAG over faq.txt)")
    q = st.text_input("Question", value="My UPI payment failed but money was debited. When will I get it back?")
    if st.button("🔍 Ask", type="primary"):
        with st.spinner("Retrieving policy chunks..."):
            st.session_state["rag"] = backend.ask(q)
    rag = st.session_state.get("rag")
    if rag:
        st.markdown(f'<div class="card"><div class="sec">Answer · {rag["engine"]}</div>'
                    f'<div class="reply">{rag["answer"]}</div></div>', unsafe_allow_html=True)
        for s in rag["sources"]:
            with st.expander(f"📄 {s['title']}  ·  similarity {s['score']}"):
                st.write(s["text"])
 
# ---------------------------------------------------------------------------
# TAB 4 - Analytics & model comparison
# ---------------------------------------------------------------------------
with tab4:
    # ---- Real-data model ---------------------------------------------------
    if ticket_model.get("mode") == "ml":
        st.markdown("#### 🤖 Real-data model - TF-IDF + Logistic Regression")
        st.caption(f"Training data: {ticket_model['source']} · {ticket_model['n_train']:,} train / "
                   f"{ticket_model['n_test']:,} test (stratified 80/20) · trained {ticket_model['trained_at']}. "
                   "Category comes from the dataset's intent labels; priority and sentiment are derived with "
                   "documented labelling rules, since the public dataset has no such columns.")
        m = ticket_model["metrics"]
        mc = st.columns(3)
        for col, task in zip(mc, ["category", "priority", "sentiment"]):
            real_acc = m[task].get("accuracy_real_only")
            kpi(col, f"{task.title()} accuracy",
                f"{m[task]['accuracy']:.1%}" + (f" <span style='font-size:.8rem;color:#94a3b8'>· F1 "
                                                  f"{m[task]['f1_macro']:.2f}</span>"))
            if real_acc is not None:
                col.caption(f"Accuracy on real GitHub tickets only: {real_acc:.1%}")
        cols = st.columns(3)
        for col, task in zip(cols, ["category", "priority", "sentiment"]):
            cls = m[task]["classes"]
            fig = px.imshow(m[task]["confusion_matrix"], x=cls, y=cls, text_auto=True,
                            color_continuous_scale="Purples", labels=dict(x="Predicted", y="Actual"),
                            title=f"{task} · Logistic Regression")
            fig.update_layout(**PLOT_LAYOUT, height=360, coloraxis_showscale=False)
            col.plotly_chart(fig, use_container_width=True)
 
    a1, a2, a3 = st.columns(3)
    for col, key, title in [(a1, "priority_counts", "Priority mix"), (a2, "sentiment_counts", "Sentiment mix"),
                            (a3, "language_counts", "Language mix")]:
        ser = pd.Series(stats.get(key, {}), dtype="float")
        if not ser.empty:
            fig = px.pie(values=ser.values, names=ser.index, hole=.55, title=title,
                         color=ser.index, color_discrete_map={"HIGH": "#ef4444", "MEDIUM": "#f59e0b",
                                                               "LOW": "#22c55e", "Negative": "#f43f5e",
                                                               "Neutral": "#64748b", "Positive": "#10b981"})
            fig.update_layout(**PLOT_LAYOUT, height=290)
            col.plotly_chart(fig, use_container_width=True)
 
    mm = backend.metrics()
    if mm:
        metrics, tasks = mm
        st.markdown("#### 🤖 Model comparison (test set) - Logistic Regression vs Random Forest vs XGBoost")
        rows = []
        for task, models in metrics.items():
            for name, r in models.items():
                rows.append({"Task": task, "Model": name, "Precision": r["precision_macro"],
                             "Recall": r["recall_macro"], "F1 (macro)": r["f1_macro"],
                             "ROC-AUC": r["roc_auc_ovr"], "Accuracy": r["accuracy"],
                             "Selected": "✅" if tasks[task]["model_name"] == name else ""})
        comp = pd.DataFrame(rows)
        st.dataframe(comp.style.format({c: "{:.3f}" for c in ["Precision", "Recall", "F1 (macro)", "ROC-AUC",
                                                                "Accuracy"]}),
                     use_container_width=True, hide_index=True)
        fig = px.bar(comp, x="Task", y="F1 (macro)", color="Model", barmode="group", text_auto=".2f",
                     color_discrete_sequence=["#7c5cff", "#22c55e", "#f59e0b"])
        fig.update_layout(**PLOT_LAYOUT, height=340, yaxis_range=[0, 1.05])
        st.plotly_chart(fig, use_container_width=True)
 
        st.markdown("#### 🧩 Confusion matrices (best model per task)")
        cols = st.columns(3)
        for col, task in zip(cols, ["category", "priority", "sentiment"]):
            best = tasks[task]["model_name"]
            cm = metrics[task][best]["confusion_matrix"]
            cls = tasks[task]["classes"]
            fig = px.imshow(cm, x=cls, y=cls, text_auto=True, color_continuous_scale="Purples",
                            labels=dict(x="Predicted", y="Actual"), title=f"{task} · {best}")
            fig.update_layout(**PLOT_LAYOUT, height=360, coloraxis_showscale=False)
            col.plotly_chart(fig, use_container_width=True)
 
        shap_png = ROOT / "reports" / "shap_priority_high.png"
        if shap_png.exists():
            st.markdown("#### 🧠 Global SHAP - words that push tickets to HIGH priority")
            st.image(str(shap_png), width=620)
 
st.markdown("<hr style='border-color:#1e293b'><center style='color:#64748b'>ResolveAI · Built by "
            "<b>Shivam Singh Chauhan</b> · <a href='https://github.com/Shibbm' style='color:#a78bfa'>"
            "github.com/Shibbm</a></center>", unsafe_allow_html=True)
 
