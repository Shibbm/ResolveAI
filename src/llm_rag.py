"""
ResolveAI - RAG + Gemini (LLM layer)
====================================
1. faq.txt is split into "### Section" chunks, embedded with MiniLM, stored in FAISS.
2. For every ticket the top-k relevant policy chunks are retrieved.
3. Gemini gets ONLY those chunks as context and must return JSON:
       { "summary": "...2 lines...", "reply": "...same language as customer...",
         "next_action": "Refund team ko forward karo ..." }
   -> grounded answer, no hallucinated policies.
4. No API key / quota error / network error?  A deterministic, FAQ-grounded
   template engine produces the same three fields, so the demo always works.

Env:
    GEMINI_API_KEY   (or GOOGLE_API_KEY)
    GEMINI_MODEL     optional, default tries gemini-3.8-flash -> gemini-flash-latest -> gemini-3.5-flash-lite

Author: Shivam Singh Chauhan
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from src.embeddings import VectorStore

ROOT = Path(__file__).resolve().parents[1]
FAQ_PATH = ROOT / "faq.txt"
load_dotenv(ROOT / ".env")

DEFAULT_MODELS = ["gemini-3.8-flash", "gemini-flash-latest", "gemini-3.5-flash-lite", "gemini-2.5-flash"]

NEXT_ACTIONS = {
    "Refund": "Refund team ko forward karo - refund status / RRN number check karke 24 hrs me update do.",
    "Payment Failed": "Payments team ko forward karo - transaction ID / UTR se bank reversal verify karo.",
    "Order Late": "Logistics team ko forward karo - courier se live status lo aur delay coupon apply karo.",
    "Bug": "Tech team ko bug report bhejo - device model + screenshot attach karo.",
    "Account": "Account team ko forward karo - identity verify karke account issue resolve karo.",
    "Fraud": "FRAUD - BLOCK: Security team ko turant forward karo, number block karo, customer ko 1930 helpline batao.",
}


# ---------------------------------------------------------------------------
# FAQ knowledge base
# ---------------------------------------------------------------------------
def load_faq_chunks(path: Path = FAQ_PATH) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    chunks = []
    for block in re.split(r"\n(?=### )", text):
        block = block.strip()
        if not block.startswith("### "):
            continue
        title, _, body = block.partition("\n")
        chunks.append({"title": title.replace("###", "").strip(), "text": body.strip()})
    return chunks


class FAQRetriever:
    def __init__(self):
        self.chunks = load_faq_chunks()
        self.store = VectorStore("faq")
        stamp = str(FAQ_PATH.stat().st_mtime)
        if not self.store.load() or not self.store.meta or self.store.meta[0].get("_stamp") != stamp:
            metas = [{**c, "_stamp": stamp} for c in self.chunks]
            self.store.build([f"{c['title']}. {c['text']}" for c in self.chunks], metas)
            self.store.save()

    CATEGORY_HINT = {"Refund": "refund", "Payment Failed": "payment", "Order Late": "order",
                     "Bug": "bug", "Account": "account", "Fraud": "fraud"}

    def retrieve(self, query: str, k: int = 3, category: str | None = None) -> list[dict]:
        """Dense retrieval (MiniLM + FAISS) + light re-ranking with the ML category."""
        q = f"{category}: {query}" if category else query
        hits = self.store.search(q, k=len(self.chunks))
        hint = self.CATEGORY_HINT.get(category or "", "#")
        for h in hits:
            h["score"] = round(h["score"] + keyword_overlap(query, h["title"] + " " + h["text"]), 3)
            if hint in h["title"].lower():
                h["score"] = round(h["score"] + 0.2, 3)
        hits.sort(key=lambda h: -h["score"])
        return [{"title": h["title"], "text": h["text"], "score": h["score"]} for h in hits[:k]]


# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------
def get_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return key.strip() if key and key.strip() and "your_" not in key else None


class GeminiClient:
    def __init__(self):
        self.api_key = get_api_key()
        self.client = None
        self.last_error = None
        if self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"google-genai init failed: {exc}"
        env_model = os.getenv("GEMINI_MODEL")
        self.models = ([env_model] if env_model else []) + [m for m in DEFAULT_MODELS if m != env_model]
        self.working_model = None

    @property
    def available(self) -> bool:
        return self.client is not None

    def generate_json(self, system: str, prompt: str) -> dict | None:
        if not self.available:
            return None
        from google.genai import types
        cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.3,
                                          response_mime_type="application/json")
        candidates = [self.working_model] if self.working_model else self.models
        for model in candidates:
            try:
                resp = self.client.models.generate_content(model=model, contents=prompt, config=cfg)
                raw = (resp.text or "").strip()
                raw = re.sub(r"^```(?:json)?|```$", "", raw).strip()
                data = json.loads(raw)
                self.working_model = model
                return data
            except Exception as exc:  # noqa: BLE001  try next model
                self.last_error = f"{model}: {type(exc).__name__}: {str(exc)[:160]}"
        return None


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are ResolveAI, a senior customer-support agent for an Indian e-commerce / food / telecom company.
RULES:
- Use ONLY the facts in the POLICY CONTEXT. Never invent timelines, amounts or policies. If the context does not cover it, say the team will check and update within 24 hours.
- Reply in EXACTLY the same language and script as the customer: English -> English, Hinglish (Hindi in Roman script) -> Hinglish, Hindi (Devanagari) -> Hindi.
- Be empathetic, short (3-5 sentences), and give a concrete timeline from the policy.
- Never ask for OTP, password, UPI PIN or CVV. If the ticket is a scam/fraud attempt, warn the customer clearly.
Return ONLY valid JSON with keys: summary, reply, next_action."""


def build_prompt(ticket: str, ml: dict, context: list[dict]) -> str:
    ctx = "\n\n".join(f"[{i + 1}] {c['title']}\n{c['text']}" for i, c in enumerate(context))
    return f"""POLICY CONTEXT:
{ctx}

TICKET (language: {ml.get('language')}):
\"\"\"{ticket}\"\"\"

ML SIGNALS: category={ml.get('category')}, priority={ml.get('priority')}, sentiment={ml.get('sentiment')}, fraud={ml.get('is_fraud')}, escalate={ml.get('escalate')}

Write JSON:
- "summary": exactly 2 short lines (in English) describing the issue and its urgency.
- "reply": the auto-reply draft to the customer in {ml.get('language')}, grounded in the policy context.
- "next_action": one line internal instruction for the agent, e.g. "Refund team ko forward karo".
"""


# ---------------------------------------------------------------------------
# Template fallback (no API key) - still grounded in retrieved FAQ text
# ---------------------------------------------------------------------------
REPLY_TEMPLATES = {
    "English": {
        "open": "Hi, we're really sorry for the trouble.",
        "Refund": "As per our policy: {fact} Please share your order ID if it has crossed 7 business days and we'll send the bank reference number within 24 hours.",
        "Payment Failed": "Don't worry, your money is safe. {fact} If it is not reversed in time, share the transaction ID/UTR and we'll raise a dispute with the bank.",
        "Order Late": "We've checked the delay. {fact} We are following up with the delivery partner and will update you within 24 hours.",
        "Bug": "Thanks for reporting this. {fact} Our tech team has been informed.",
        "Account": "We can help with your account. {fact}",
        "Fraud": "IMPORTANT: {fact} Please do not share any OTP, PIN or password with anyone. Report the caller at 1930 / cybercrime.gov.in.",
        "close": "Thank you for your patience.",
    },
    "Hinglish": {
        "open": "Namaste, aapko hui pareshani ke liye sorry.",
        "Refund": "Hamari policy ke hisaab se refund initiate hone ke baad 5-7 business days me aapke account me aa jata hai (UPI/wallet me 2-3 din). Agar 7 din se zyada ho gaye hai to apna order ID share karein, hum 24 ghante me bank reference number bhej denge.",
        "Payment Failed": "Chinta mat kijiye, aapka paisa safe hai. Failed payment ka amount bank automatically wapas kar deta hai - UPI me 48 ghante aur card/net banking me 5-7 business days. Agar tab tak na aaye to transaction ID/UTR share karein, hum bank ke saath dispute raise karenge.",
        "Order Late": "Delay ke liye sorry. Standard delivery 3-5 business days me hoti hai; delay hone par Rs 100 ka coupon automatically milta hai. Hum courier partner se baat kar rahe hai aur 24 ghante me update denge.",
        "Bug": "Report karne ke liye thanks. Please app ko latest version pe update karein, cache clear karke phone restart karein. Hamari tech team ko inform kar diya gaya hai.",
        "Account": "Aapke account issue me hum help karenge. OTP na aaye to 2 minute wait karke 'Resend OTP' try karein; password ke liye 'Forgot Password' use karein. Baaki issue ke liye account team identity verify karke 24 ghante me help karegi.",
        "Fraud": "ZAROORI: Hum kabhi bhi OTP, password, UPI PIN ya CVV nahi maangte. Ye ek scam hai - kisi ko kuch share mat karein, number block karein aur 1930 / cybercrime.gov.in pe report karein.",
        "close": "Aapke sabr ke liye dhanyawad.",
    },
    "Hindi": {
        "open": "नमस्ते, आपको हुई परेशानी के लिए हमें खेद है।",
        "Refund": "हमारी नीति के अनुसार रिफंड शुरू होने के बाद 5-7 कार्य दिवसों में आपके खाते में आ जाता है (UPI/वॉलेट में 2-3 दिन)। 7 दिन से ज़्यादा होने पर अपना ऑर्डर आईडी साझा करें, हम 24 घंटे में बैंक रेफरेंस नंबर भेज देंगे।",
        "Payment Failed": "चिंता न करें, आपका पैसा सुरक्षित है। असफल भुगतान की राशि बैंक अपने आप वापस करता है - UPI में 48 घंटे और कार्ड/नेट बैंकिंग में 5-7 कार्य दिवस।",
        "Order Late": "देरी के लिए क्षमा करें। सामान्य डिलीवरी 3-5 कार्य दिवस में होती है, देरी होने पर Rs 100 का कूपन मिलता है। हम 24 घंटे में अपडेट देंगे।",
        "Bug": "रिपोर्ट करने के लिए धन्यवाद। कृपया ऐप को अपडेट करें और कैश साफ़ करें। हमारी टेक टीम को सूचित कर दिया गया है।",
        "Account": "हम आपके खाते की समस्या में मदद करेंगे। हमारी टीम 24 घंटे में संपर्क करेगी।",
        "Fraud": "ज़रूरी: हम कभी भी OTP, पासवर्ड, UPI PIN या CVV नहीं माँगते। यह धोखाधड़ी है - कुछ भी साझा न करें और 1930 / cybercrime.gov.in पर शिकायत करें।",
        "close": "आपके धैर्य के लिए धन्यवाद।",
    },
}


_STOP = {"the", "and", "for", "you", "your", "hai", "kya", "kab", "mera", "meri", "mere", "how", "what",
         "when", "does", "did", "with", "ke", "ki", "ka", "me", "se", "ho", "gaya", "gaye", "nahi", "abhi"}
_SYN = {"din": "days", "dino": "days", "paisa": "amount", "paise": "amount", "wapas": "refund",
        "kitne": "days", "kat": "debited", "cut": "debited", "fail": "failed", "aayega": "refund"}


def _kw(text: str) -> set:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {_SYN.get(t, t) for t in toks if len(t) > 2 and t not in _STOP} | \
           {_SYN[t] for t in toks if t in _SYN}


def keyword_overlap(query: str, doc: str, w: float = 0.04, cap: float = 0.3) -> float:
    """Lexical boost (hybrid retrieval) - helps Hinglish queries where MiniLM is weaker."""
    return min(cap, w * len(_kw(query) & _kw(doc)))


def _best_fact(context: list[dict], ticket: str) -> str:
    """Pick the most relevant 1-2 sentences from retrieved FAQ chunks (extractive)."""
    if not context:
        return "Our team will check and update you within 24 hours."
    from src.embeddings import Embedder
    sents = [s.strip() for c in context[:1] for s in re.split(r"(?<=[.!])\s+|\n", c["text"]) if len(s.strip()) > 20]
    if not sents:
        return context[0]["text"][:250]
    emb = Embedder()
    sims = emb.encode(sents) @ emb.encode([ticket])[0]
    sims = sims + np.array([keyword_overlap(ticket, x, w=0.06) for x in sents])
    order = sims.argsort()[::-1][:2]
    return " ".join(sents[i] for i in sorted(order))


def template_response(ticket: str, ml: dict, context: list[dict]) -> dict:
    lang = ml.get("language", "English")
    lang = lang if lang in REPLY_TEMPLATES else "English"
    cat = "Fraud" if ml.get("is_fraud") else ml.get("category", "Account")
    t = REPLY_TEMPLATES[lang]
    fact = _best_fact(context, ticket)
    body = t.get(cat, "{fact}").format(fact=fact)
    reply = f"{t['open']} {body} {t['close']}"
    urgency = "needs immediate attention" if ml.get("priority") == "HIGH" else (
        "should be handled today" if ml.get("priority") == "MEDIUM" else "is routine")
    short = re.sub(r"\s+", " ", ticket).strip()
    short = short if len(short) < 90 else short[:87] + "..."
    summary = (f"Customer reports a {cat} issue ({ml.get('sentiment', 'Neutral').lower()} tone, {lang}): \"{short}\"\n"
               f"Priority {ml.get('priority')} - {urgency}" + (" - ESCALATE to manager." if ml.get("escalate") else "."))
    action = NEXT_ACTIONS.get(cat, "Support team ko assign karo.")
    if ml.get("escalate") and cat != "Fraud":
        action = "ESCALATE TO MANAGER + " + action
    return {"summary": summary, "reply": reply, "next_action": action}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
class AIResponder:
    def __init__(self):
        self.retriever = FAQRetriever()
        self.gemini = GeminiClient()

    def respond(self, ticket: str, ml: dict, use_llm: bool = True) -> dict:
        context = self.retriever.retrieve(ticket, k=3, category=ml.get("category"))
        out, engine = None, "template (FAQ-grounded)"
        if use_llm and self.gemini.available:
            out = self.gemini.generate_json(SYSTEM_PROMPT, build_prompt(ticket, ml, context))
            if out and all(k in out for k in ("summary", "reply", "next_action")):
                engine = f"Gemini ({self.gemini.working_model}) + RAG"
            else:
                out = None
        if out is None:
            out = template_response(ticket, ml, context)
        out = {k: (" ".join(v) if isinstance(v, list) else str(v)) for k, v in out.items()
               if k in ("summary", "reply", "next_action")}
        out["sources"] = [{"title": c["title"], "score": c["score"]} for c in context]
        out["engine"] = engine
        if self.gemini.last_error and engine.startswith("template") and use_llm and self.gemini.available:
            out["llm_error"] = self.gemini.last_error
        return out

    def ask(self, question: str, k: int = 3) -> dict:
        """Free-form question over the FAQ (the /ask_rag endpoint)."""
        context = self.retriever.retrieve(question, k=k)
        answer, engine = None, "extractive (FAQ)"
        if self.gemini.available:
            sys = ("Answer the question using ONLY the policy context. If it is not covered, say so. "
                   "Answer in the same language as the question. Return JSON {\"answer\": \"...\"}.")
            ctx = "\n\n".join(f"[{i + 1}] {c['title']}\n{c['text']}" for i, c in enumerate(context))
            data = self.gemini.generate_json(sys, f"POLICY CONTEXT:\n{ctx}\n\nQUESTION: {question}")
            if data and data.get("answer"):
                answer, engine = data["answer"], f"Gemini ({self.gemini.working_model}) + RAG"
        if answer is None:
            answer = _best_fact(context, question)
        return {"question": question, "answer": answer, "engine": engine,
                "sources": [{"title": c["title"], "text": c["text"], "score": c["score"]} for c in context]}


if __name__ == "__main__":
    r = AIResponder()
    print("Gemini available:", r.gemini.available)
    ml = {"category": "Refund", "priority": "HIGH", "sentiment": "Negative", "language": "Hinglish",
          "is_fraud": False, "escalate": False}
    print(json.dumps(r.respond("Bhaiya refund kab aayega, 5 din ho gaye", ml), indent=2, ensure_ascii=False))
    print(json.dumps(r.ask("How many days does a UPI refund take?"), indent=2, ensure_ascii=False))
