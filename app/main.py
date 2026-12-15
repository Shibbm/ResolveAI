"""
ResolveAI - FastAPI backend
===========================
Endpoints
    GET  /                 -> service info
    GET  /health           -> health check
    POST /predict_ticket   -> category, priority, sentiment, fraud, escalation, SHAP, summary, reply, next action
    POST /predict_batch    -> same for many tickets (no LLM, fast)
    POST /ask_rag          -> question answering over faq.txt (RAG)
    GET  /get_stats        -> dashboard KPIs + root cause
    GET  /simulate         -> generate + analyse one live ticket (used by the live feed)

Run:
    uvicorn app.main:app --reload --port 8000
    open http://localhost:8000/docs

Author: Shivam Singh Chauhan
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.pipeline import ResolveAIEngine, TicketSimulator  # noqa: E402

app = FastAPI(
    title="ResolveAI API",
    description="Smart Customer Support Intelligence - by Shivam Singh Chauhan",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_engine: Optional[ResolveAIEngine] = None
_sim = TicketSimulator()


def engine() -> ResolveAIEngine:
    global _engine
    if _engine is None:
        _engine = ResolveAIEngine()
    return _engine


class TicketIn(BaseModel):
    ticket_text: str = Field(..., min_length=3, examples=["Bhaiya refund kab aayega, 5 din ho gaye"])
    customer_id: Optional[str] = Field(None, examples=["CUST1001"])
    use_llm: bool = True


class BatchIn(BaseModel):
    tickets: List[TicketIn]


class QuestionIn(BaseModel):
    question: str = Field(..., min_length=3, examples=["UPI refund kitne din me aata hai?"])


@app.on_event("startup")
def _warmup():
    engine()


@app.get("/")
def root():
    return {"service": "ResolveAI", "author": "Shivam Singh Chauhan", "docs": "/docs",
            "endpoints": ["/predict_ticket", "/ask_rag", "/get_stats", "/predict_batch", "/simulate"]}


@app.get("/health")
def health():
    e = engine()
    return {"status": "ok", "models": {t: i["model_name"] for t, i in e.bundle["tasks"].items()},
            "llm": "gemini" if e.responder.gemini.available else "template-fallback"}


@app.post("/predict_ticket")
def predict_ticket(body: TicketIn):
    try:
        return engine().analyze(body.ticket_text, body.customer_id, use_llm=body.use_llm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict_batch")
def predict_batch(body: BatchIn):
    e = engine()
    out = []
    for t in body.tickets[:500]:
        r = e.analyze(t.ticket_text, t.customer_id, use_llm=False, explain=False, similar=False)
        out.append({k: r[k] for k in ("ticket_text", "customer_id", "category", "priority", "sentiment",
                                      "language")} | {"fraud": r["fraud"]["label"],
                                                      "escalation": r["escalation"]["label"]})
    return {"count": len(out), "results": out}


@app.post("/ask_rag")
def ask_rag(body: QuestionIn):
    return engine().ask(body.question)


@app.get("/get_stats")
def get_stats():
    return engine().stats()


@app.get("/simulate")
def simulate():
    t = _sim.next()
    r = engine().analyze(t["ticket_text"], t["customer_id"], use_llm=False, similar=False,
                         explain=False, source="simulation")
    return {k: r[k] for k in ("ticket_text", "customer_id", "category", "priority", "sentiment", "language")} | {
        "fraud": r["fraud"]["label"], "escalation": r["escalation"]["label"]}
