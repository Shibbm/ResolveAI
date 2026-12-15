"""
ResolveAI - Streamlit Frontend (Premium Dark UI)
================================================
Run locally:
    streamlit run app/streamlit_app.py

Modes
    * Direct mode (default, used on Streamlit Cloud): imports the engine in-process.
    * API mode: set RESOLVEAI_API_URL=http://localhost:8000 to talk to the FastAPI backend.

Author: Shivam Singh Chauhan
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
.live { border-left: 4px solid #22d3ee; animation: slidein .6s ease-out; }
@keyframes slidein { from { opacity:0; transform: translateY(-8px);} to {opacity:1; transform:none;} }
.dot { height:10px; width:10px; background:#22c55e; border-radius:50%; display:inline-block; margin-right:6px; animation: pulse 1.2s infinite; }
footer, #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Backend client (direct engine OR FastAPI)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="🚀 Booting ResolveAI (first run trains the models, ~1-2 min)...")
def get_engine():
    from src.pipeline import ResolveAIEngine
    eng = ResolveAIEngine()
    _ = eng.responder        # warm up MiniLM + FAISS
    return eng


@st.cache_resource
def get_simulator():
    from src.pipeline import TicketSimulator
    return TicketSimulator()


class Backend:
    def __init__(self):
        self.api = API_URL
        if not self.api:
            self.eng = get_engine()

    def _post(self, path, payload):
        import httpx
        r = httpx.post(f"{self.api}{path}", json=payload, timeout=90)
        r.raise_for_status()
        return r.json()

    def analyze(self, text, customer_id=None, use_llm=True):
        if self.api:
            return self._post("/predict_ticket", {"ticket_text": text, "customer_id": customer_id,
                                                  "use_llm": use_llm})
        return self.eng.analyze(text, customer_id or None, use_llm=use_llm)

    def analyze_fast(self, text, customer_id=None, source="simulation"):
        if self.api:
            import httpx
            return httpx.get(f"{self.api}/simulate", timeout=60).json()
        r = self.eng.analyze(text, customer_id, use_llm=False, explain=False, similar=False, source=source)
        return {k: r[k] for k in ("ticket_text", "customer_id", "category", "priority", "sentiment",
                                  "language")} | {"fraud": r["fraud"]["label"], "escalation": r["escalation"]["label"]}

    def ask(self, q):
        return self._post("/ask_rag", {"question": q}) if self.api else self.eng.ask(q)

    def stats(self):
        if self.api:
            import httpx
            return httpx.get(f"{self.api}/get_stats", timeout=60).json()
        return self.eng.stats()

    def metrics(self):
        if self.api:
            return None
        return self.eng.bundle["metrics"], {t: i for t, i in self.eng.bundle["tasks"].items()}

    @property
    def llm_on(self):
        if self.api:
            return True
        return self.eng.responder.gemini.available


backend = Backend()

PLOT_LAYOUT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   margin=dict(l=10, r=10, t=40, b=10), font=dict(family="Inter"))
CAT_COLORS = {"Refund": "#a78bfa", "Payment Failed": "#22d3ee", "Order Late": "#f59e0b",
              "Account": "#60a5fa", "Bug": "#34d399", "Fraud": "#ef4444"}

SAMPLES = {
    "🇮🇳 Hinglish - Refund (urgent)": "Bhaiya refund kab aayega, 5 din ho gaye, urgent hai",
    "🇮🇳 Hinglish - Payment kat gaya": "Mera payment kat gaya par order confirm nahi hua, Rs 1299 debit ho gaye!!",
    "🇮🇳 Hinglish - App crash": "App baar baar crash ho raha hai, cart khulte hi band ho jata hai",
    "🚨 Hinglish - OTP scam": "Mera OTP share kar do refund ke liye chahiye, customer care wala bol raha hai",
    "🇮🇳 Hinglish - Order late": "Mera order abhi tak nahi aaya, 7 din ho gaye. Bakwas service!",
    "🇬🇧 English - Angry + legal": "This is the third time I am complaining! Pathetic service, my phone order is 10 days late. I will go to consumer court.",
    "🇬🇧 English - Account": "Hi team, I am not receiving the OTP to login to my account. Please help, thanks!",
    "🇮🇳 Hindi - Refund": "मेरा रिफंड अभी तक नहीं आया, 7 दिन हो गए, तुरंत समाधान करें!",
}


def badge(text, cls):
    return f'<span class="badge {cls}">{text}</span>'


def kpi(col, label, value):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>',
                 unsafe_allow_html=True)


def category_bar(stats, height=330):
    cc = pd.Series(stats.get("category_counts", {})).sort_values(ascending=True)
    fig = go.Figure(go.Bar(x=cc.values, y=cc.index, orientation="h", text=cc.values, textposition="outside",
                           marker_color=[CAT_COLORS.get(c, "#94a3b8") for c in cc.index]))
    fig.update_layout(**PLOT_LAYOUT, height=height, title="Kaunsi category ke sabse zyada tickets hai")
    return fig


# ---------------------------------------------------------------------------
# HERO + KPIs
# ---------------------------------------------------------------------------
st.markdown("""<div class="hero"><h1>🎯 ResolveAI - by Shivam Singh Chauhan</h1>
<p>Smart Customer Support Intelligence · Category + Priority + Sentiment (ML) · SHAP · RAG + Gemini auto-replies ·
Fraud blocking · Auto-escalation · English / Hinglish / Hindi</p></div>""", unsafe_allow_html=True)

stats = backend.stats()
k1, k2, k3, k4, k5 = st.columns(5)
kpi(k1, "Total Tickets", f"{stats.get('total_tickets', 0):,}")
kpi(k2, "🔴 HIGH Priority", f"{stats.get('high_priority', 0):,}")
kpi(k3, "🚨 Fraud Detected", f"{stats.get('fraud_detected', 0):,}")
kpi(k4, "⏱ Avg Resolution", f"{stats.get('avg_resolution_hours', 0)} h")
kpi(k5, "⬆ Escalated", f"{stats.get('escalated', 0):,}")
if stats.get("root_cause"):
    st.markdown(f'<div class="root">📌 Root cause: {stats["root_cause"]}</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🎫 Analyze Ticket", "📡 Live Simulation", "📚 Ask Policy (RAG)",
                                  "📊 Analytics & Models"])

# ---------------------------------------------------------------------------
# TAB 1 - Analyze
# ---------------------------------------------------------------------------
with tab1:
    left, right = st.columns([5, 7], gap="large")
    with left:
        st.markdown('<div class="sec">Customer ticket</div>', unsafe_allow_html=True)
        sample = st.selectbox("Try a sample (Hinglish bhi try karo)", list(SAMPLES.keys()))
        text = st.text_area("Ticket text", value=SAMPLES[sample], height=140,
                            placeholder="e.g. Bhaiya refund kab aayega, 5 din ho gaye")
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
                rows.append(backend.analyze_fast(t, None, source="upload"))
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
            with st.spinner("Running ML + SHAP + RAG + Gemini..."):
                st.session_state["last"] = backend.analyze(text.strip(), customer_id.strip() or None, use_llm)
            if up is None:
                st.rerun()           # refresh KPIs / chart with the new ticket
        res = st.session_state.get("last")
        if not res:
            st.markdown('<div class="card"><h4>👈 Ticket likho aur Analyze dabao</h4>'
                        '<p style="color:#94a3b8">Result card yahan aayega: Category, Priority (🔴/🟡/🟢), '
                        'Sentiment, 2-line Summary, Auto-Reply (same language), Next Action, '
                        'Fraud & Escalation badges, SHAP explanation.</p></div>', unsafe_allow_html=True)
        else:
            pr = res["priority"]
            icon = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}[pr]
            badges = (badge(f"📂 {res['category']}", "cat") + badge(f"{icon} {pr} PRIORITY", pr) +
                      badge(f"💬 {res['sentiment']}", res["sentiment"]) + badge(f"🌐 {res['language']}", "neu"))
            if res["fraud"]["is_fraud"]:
                badges += badge("🚨 FRAUD / SCAM - BLOCK", "fraud")
            if res["escalation"]["escalate"]:
                badges += badge("⬆ ESCALATE TO MANAGER", "esc")
            ml = res["ml"]
            conf = (f"category {ml['category']['confidence']:.0%} ({ml['category']['model']}) · "
                    f"priority {ml['priority']['confidence']:.0%} ({ml['priority']['model']}) · "
                    f"sentiment {ml['sentiment']['confidence']:.0%} ({ml['sentiment']['model']}) · "
                    f"{res['latency_ms']} ms")
            st.markdown(f'<div class="card">{badges}<div style="color:#64748b;font-size:.78rem;margin-top:8px">'
                        f'confidence: {conf}</div></div>', unsafe_allow_html=True)

            if res["fraud"]["is_fraud"] or res["escalation"]["escalate"]:
                reasons = res["fraud"]["reasons"] + res["escalation"]["reasons"]
                st.error("**Alert:** " + " · ".join(dict.fromkeys(reasons)))

            ai = res["ai"]
            summary_html = ai["summary"].replace("\n", "<br>")
            st.markdown(f'<div class="card"><div class="sec">📝 2-line summary</div>'
                        f'<div style="color:#e2e8f0">{summary_html}</div>'
                        f'<div class="sec">➡ Next action</div><div style="color:#fde68a;font-weight:600">'
                        f'{ai["next_action"]}</div>'
                        f'<div style="color:#64748b;font-size:.75rem;margin-top:8px">engine: {ai["engine"]}</div>'
                        f'</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec">✉ Auto-reply draft (editable)</div>', unsafe_allow_html=True)
            st.text_area("reply", ai["reply"], height=130, label_visibility="collapsed")
            if ai.get("llm_error"):
                st.caption(f"Gemini error, used fallback: {ai['llm_error']}")

            e1, e2 = st.columns([3, 2])
            with e1:
                exp = res.get("explanation")
                if exp:
                    df = pd.DataFrame(exp["contributions"])
                    df = df.iloc[::-1]
                    fig = go.Figure(go.Bar(x=df["points"], y=df["feature"], orientation="h",
                                           marker_color=["#ef4444" if v > 0 else "#22c55e" for v in df["points"]],
                                           text=[f"{v:+.0f}" for v in df["points"]], textposition="outside"))
                    fig.update_layout(**{**PLOT_LAYOUT, "margin": dict(l=10, r=45, t=40, b=10)}, height=300,
                                      title=f"SHAP: why {exp['explained_class']} priority? (points)")
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(f"🧠 {exp['sentence']} · method: {exp['method']}")
            with e2:
                st.markdown('<div class="sec">📚 RAG sources (faq.txt)</div>', unsafe_allow_html=True)
                for s in ai.get("sources", []):
                    st.markdown(f"- **{s['title']}** · sim {s['score']}")
                if res.get("similar_tickets"):
                    st.markdown('<div class="sec">🔎 Similar past tickets (FAISS)</div>', unsafe_allow_html=True)
                    for s in res["similar_tickets"]:
                        st.markdown(f"- _{s['ticket_text'][:70]}_ → `{s['category']}` / `{s['priority']}`")
                if res.get("urgent_words"):
                    st.markdown('<div class="sec">⚠ Urgent words</div>', unsafe_allow_html=True)
                    st.markdown(" ".join(badge(w, "HIGH") for w in res["urgent_words"]), unsafe_allow_html=True)

    st.plotly_chart(category_bar(stats), use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2 - Live simulation (new ticket every 5 seconds)
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("#### <span class='dot'></span> Live support inbox", unsafe_allow_html=True)
    st.caption("Har 5 second me ek naya ticket aata hai (real clinc_oos queries + Hinglish + Hindi), "
               "ML model classify karta hai, fraud block hota hai aur repeat customers escalate hote hai.")
    live_on = st.toggle("▶ Start live simulation", value=False)
    if "feed" not in st.session_state:
        st.session_state["feed"] = []

    @st.fragment(run_every=5 if live_on else None)
    def live_feed():
        if live_on:
            t = get_simulator().next()
            r = backend.analyze_fast(t["ticket_text"], t["customer_id"])
            st.session_state["feed"].insert(0, r)
            st.session_state["feed"] = st.session_state["feed"][:40]
        feed = st.session_state["feed"]
        s = backend.stats()
        a, b, c, d = st.columns(4)
        kpi(a, "Total Tickets", f"{s.get('total_tickets', 0):,}")
        kpi(b, "🔴 HIGH Priority", f"{s.get('high_priority', 0):,}")
        kpi(c, "🚨 Fraud Detected", f"{s.get('fraud_detected', 0):,}")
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
                    f'{badge(n["category"], "cat")}{badge(pr, pr)}{badge(n["sentiment"], n["sentiment"])}'
                    f'{badge(n["language"], "neu")}{extra}</div>', unsafe_allow_html=True)
        lc, rc = st.columns([3, 2])
        with lc:
            df = pd.DataFrame(feed)[["customer_id", "ticket_text", "category", "priority", "sentiment",
                                     "language", "fraud", "escalation"]]
            st.dataframe(df, use_container_width=True, height=330, hide_index=True)
        with rc:
            st.plotly_chart(category_bar(s, height=330), use_container_width=True, key=f"live_{len(feed)}")

    live_feed()

# ---------------------------------------------------------------------------
# TAB 3 - Ask the policy (RAG)
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("#### 📚 Ask the company policy (RAG over faq.txt)")
    q = st.text_input("Question", value="UPI payment fail hua aur paisa kat gaya, kitne din me wapas aayega?")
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
    a1, a2, a3 = st.columns(3)
    for col, key, title in [(a1, "priority_counts", "Priority mix"), (a2, "sentiment_counts", "Sentiment mix"),
                            (a3, "language_counts", "Language mix")]:
        ser = pd.Series(stats.get(key, {}))
        if not ser.empty:
            fig = px.pie(values=ser.values, names=ser.index, hole=.55, title=title,
                         color=ser.index, color_discrete_map={"HIGH": "#ef4444", "MEDIUM": "#f59e0b",
                                                               "LOW": "#22c55e", "Negative": "#f43f5e",
                                                               "Neutral": "#64748b", "Positive": "#10b981"})
            fig.update_layout(**PLOT_LAYOUT, height=290)
            col.plotly_chart(fig, use_container_width=True)

    m = backend.metrics()
    if m:
        metrics, tasks = m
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
