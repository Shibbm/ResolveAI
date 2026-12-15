"""
ResolveAI - Advanced business rules
===================================
1. Fraud / Scam detection  -> "FRAUD / SCAM - BLOCK"
   Rule engine (English + Hinglish + Hindi patterns: OTP / password / UPI PIN /
   CVV / AnyDesk / lottery / KYC link) combined with the ML "Fraud" class probability.
2. Auto-Escalation          -> "ESCALATE TO MANAGER"
   * same customer opened 3+ tickets, OR
   * very negative sentiment (P(Negative) >= 0.85) with anger words, OR
   * legal threat (consumer court, police, legal notice), OR
   * fraud suspected
3. TicketStore (SQLite)      -> every analysed ticket is logged; powers /get_stats,
   the dashboard KPIs, root-cause ("Is hafte 40% tickets Refund ke hai") and the
   live-simulation feed.

Author: Shivam Singh Chauhan
"""
from __future__ import annotations

import os
import random
import re
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("RESOLVEAI_DB", ROOT / "data" / "tickets.db"))

# ---------------------------------------------------------------------------
# 1. Fraud detection
# ---------------------------------------------------------------------------
SENSITIVE = r"(otp|o\.t\.p|one time password|password|passcode|pass word|upi pin|\bpin\b|mpin|cvv|card number|card details|bank details|ओटीपी|पासवर्ड|पिन)"
ASK_VERBS = r"(share|send|ask|asking|asked|demand|bhejo|bhej|de do|dedo|do na|batao|bata do|bolo|tell|give|maang|mang|provide|enter|type|मांग|माँग|भेज|बता|दो)"
FRAUD_PATTERNS = [
    (rf"{ASK_VERBS}.{{0,40}}{SENSITIVE}|{SENSITIVE}.{{0,40}}{ASK_VERBS}", "Asking for OTP / password / PIN / CVV"),
    (r"any\s?desk|team\s?viewer|quick\s?support|screen\s?shar", "Remote screen-sharing app request"),
    (r"lottery|lucky draw|jackpot|you have won|jeet(a|e) hai|लॉटरी", "Lottery / prize bait"),
    (r"kyc.{0,30}(link|click|expire|update)|(click|open).{0,20}link.{0,30}(kyc|block)", "KYC-update phishing link"),
    (r"cashback.{0,40}(otp|pin|cvv)|refund.{0,40}(upi pin|pin batao|otp de)", "Refund / cashback scam pattern"),
]
BENIGN_GUARD = r"reset|forgot|bhool|change my|update my|not receiv|nahi aa|nhi aa|never came|resend|login"

THIRD_PARTY = r"bol raha|bol rahe|keh raha|asking|caller|call aaya|called|someone|koi|wala|wale|कोई|किसी"


def detect_fraud(text: str, ml_fraud_prob: float = 0.0) -> dict:
    t = (text or "").lower()
    reasons = [label for pat, label in FRAUD_PATTERNS if re.search(pat, t)]
    # genuine account requests ("send password reset link", "OTP nahi aa raha") are not scams
    if reasons == [FRAUD_PATTERNS[0][1]] and re.search(BENIGN_GUARD, t) and not re.search(THIRD_PARTY, t):
        reasons = []
    rule_score = min(1.0, 0.55 * len(reasons))
    risk = max(rule_score, ml_fraud_prob)
    is_fraud = bool(reasons) or ml_fraud_prob >= 0.6
    if ml_fraud_prob >= 0.6 and not reasons:
        reasons.append(f"ML model: Fraud class probability {ml_fraud_prob:.0%}")
    return {"is_fraud": is_fraud, "risk_score": round(float(risk), 2), "reasons": reasons,
            "label": "FRAUD / SCAM - BLOCK" if is_fraud else "SAFE"}


# ---------------------------------------------------------------------------
# 2. Escalation
# ---------------------------------------------------------------------------
LEGAL_WORDS = r"consumer court|legal notice|lawyer|police|fir\b|court|sue\b|consumer forum|वकील|कोर्ट"
ANGER_WORDS = r"worst|pathetic|useless|cheat|chor|bakwas|ghatiya|pagal|fraud|third time|teesri baar|never again|बेकार|खराब"


def check_escalation(text: str, sentiment: str, neg_prob: float, customer_ticket_count: int,
                     is_fraud: bool, priority: str) -> dict:
    t = (text or "").lower()
    reasons = []
    if customer_ticket_count >= 3:
        reasons.append(f"Repeat customer: {customer_ticket_count} tickets opened")
    if re.search(LEGAL_WORDS, t):
        reasons.append("Legal threat mentioned")
    if sentiment == "Negative" and neg_prob >= 0.85 and (re.search(ANGER_WORDS, t) or priority == "HIGH"):
        reasons.append(f"Very negative sentiment ({neg_prob:.0%})")
    if is_fraud:
        reasons.append("Fraud / scam suspected")
    return {"escalate": bool(reasons), "reasons": reasons,
            "label": "ESCALATE TO MANAGER" if reasons else "NORMAL"}


# ---------------------------------------------------------------------------
# 3. Ticket store (SQLite)
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT, customer_id TEXT, ticket_text TEXT, category TEXT, priority TEXT,
    sentiment TEXT, language TEXT, is_fraud INTEGER, escalated INTEGER,
    resolution_hours REAL, source TEXT
)"""

BASE_RESOLUTION = {"Refund": 30, "Bug": 40, "Order Late": 18, "Payment Failed": 22,
                   "Account": 12, "Fraud": 4}


def estimate_resolution_hours(category: str, priority: str) -> float:
    base = BASE_RESOLUTION.get(category, 24)
    mult = {"HIGH": 0.5, "MEDIUM": 1.0, "LOW": 1.6}.get(priority, 1.0)
    return round(max(0.5, random.gammavariate(2.0, base * mult / 2.0)), 1)


class TicketStore:
    _lock = threading.Lock()

    def __init__(self, path: Path = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(SCHEMA)
        if self.count() == 0:
            self.seed_history()

    def _conn(self):
        return sqlite3.connect(self.path, check_same_thread=False)

    def count(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]

    def seed_history(self, n: int = 600) -> None:
        """Seed the dashboard with historical tickets from the dataset (last 30 days)."""
        csv = ROOT / "data" / "support_tickets.csv"
        if not csv.exists():
            return
        rng = random.Random(7)
        full = pd.read_csv(csv)
        df = full.sample(n=min(n, len(full)), random_state=7)
        customers = [f"CUST{1000 + i}" for i in range(220)]
        now = datetime.now()
        rows = []
        for r in df.itertuples():
            created = now - timedelta(days=rng.uniform(0, 30), minutes=rng.randint(0, 1440))
            rows.append((created.strftime("%Y-%m-%d %H:%M:%S"), rng.choice(customers), r.ticket_text,
                         r.category, r.priority, r.sentiment, r.language, int(r.is_fraud), 0,
                         estimate_resolution_hours(r.category, r.priority), "history"))
        with self._lock, self._conn() as c:
            c.executemany("INSERT INTO tickets (created_at, customer_id, ticket_text, category, priority,"
                          " sentiment, language, is_fraud, escalated, resolution_hours, source)"
                          " VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)

    def customer_ticket_count(self, customer_id: str | None) -> int:
        if not customer_id:
            return 0
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM tickets WHERE customer_id=?", (customer_id,)).fetchone()[0]

    def add(self, result: dict, customer_id: str | None, source: str = "live") -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO tickets (created_at, customer_id, ticket_text, category, priority, sentiment,"
                " language, is_fraud, escalated, resolution_hours, source) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), customer_id or "ANON",
                 result["ticket_text"], result["category"], result["priority"], result["sentiment"],
                 result["language"], int(result["fraud"]["is_fraud"]), int(result["escalation"]["escalate"]),
                 estimate_resolution_hours(result["category"], result["priority"]), source))

    def frame(self) -> pd.DataFrame:
        with self._conn() as c:
            df = pd.read_sql_query("SELECT * FROM tickets", c)
        df["created_at"] = pd.to_datetime(df["created_at"])
        return df

    def recent(self, n: int = 10, source: str | None = None) -> list[dict]:
        q = "SELECT * FROM tickets" + (" WHERE source=?" if source else "") + " ORDER BY id DESC LIMIT ?"
        args = (source, n) if source else (n,)
        with self._conn() as c:
            cur = c.execute(q, args)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def stats(self) -> dict:
        df = self.frame()
        if df.empty:
            return {"total_tickets": 0}
        week = df[df["created_at"] >= datetime.now() - timedelta(days=7)]
        week = week if not week.empty else df
        wk_share = (week["category"].value_counts(normalize=True) * 100).round(1)
        top_cat, top_pct = wk_share.index[0], float(wk_share.iloc[0])
        return {
            "total_tickets": int(len(df)),
            "high_priority": int((df["priority"] == "HIGH").sum()),
            "fraud_detected": int(df["is_fraud"].sum()),
            "escalated": int(df["escalated"].sum()),
            "avg_resolution_hours": round(float(df["resolution_hours"].mean()), 1),
            "category_counts": df["category"].value_counts().to_dict(),
            "priority_counts": df["priority"].value_counts().to_dict(),
            "sentiment_counts": df["sentiment"].value_counts().to_dict(),
            "language_counts": df["language"].value_counts().to_dict(),
            "this_week": {"tickets": int(len(week)), "category_share_pct": wk_share.to_dict()},
            "root_cause": f"Is hafte {top_pct:.0f}% tickets {top_cat} ke hai",
            "live_tickets": int((df["source"] == "live").sum() + (df["source"] == "simulation").sum()),
        }
