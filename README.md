<div align="center">

# 🎯 ResolveAI - Smart Customer Support Intelligence

**Ticket aate hi → Category + Priority + Sentiment + Fraud check + Escalation + Auto-Reply (same language) — in under a second.**

Classical ML + NLP · SHAP explainability · RAG (MiniLM + FAISS) · Gemini LLM · FastAPI · Streamlit
English 🇬🇧 · Hinglish 🇮🇳 · Hindi (देवनागरी)

**Author: Shivam Singh Chauhan** · [github.com/Shibbm](https://github.com/Shibbm)

</div>

---

## 📌 Problem

Companies like Flipkart, Zomato and Jio receive **10,000+ support tickets per day**. Agents read them one by one to decide
*what* the issue is, *how urgent* it is and *what to reply* — first response often takes **2-3 days**.
Indian customers also write in **Hinglish** ("Bhaiya refund kab aayega, 5 din ho gaye") which most off-the-shelf models don't handle.

## 💡 Solution

ResolveAI reads every ticket the moment it arrives and returns:

| Output | How |
|---|---|
| **Category** - Refund / Bug / Order Late / Payment Failed / Account / Fraud | TF-IDF (word + char) + hand-crafted features → best of LR / RF / XGBoost |
| **Priority** - 🔴 HIGH / 🟡 MEDIUM / 🟢 LOW | same pipeline, separate model |
| **Sentiment** - Positive / Negative / Neutral | trained on tickets **+ real tweets (tweet_eval)** |
| **Why HIGH?** - "`urgent` +36 pts, `refund` +19 pts, `5 din` +15 pts" | **SHAP** (Linear / Tree explainer) |
| **2-line summary, auto-reply in the customer's language, next action** | **RAG** over `faq.txt` + **Gemini** |
| **🚨 FRAUD / SCAM - BLOCK** | rule engine (OTP / PIN / CVV / AnyDesk / lottery / KYC link, EN + Hinglish + Hindi) + ML Fraud class |
| **⬆ ESCALATE TO MANAGER** | 3+ tickets from same customer, very negative sentiment, legal threat, or fraud |
| **Root cause** - "Is hafte 20% tickets Refund ke hai" | SQLite ticket store analytics |
| **📡 Live simulation** | a new ticket streams in every 5 seconds and is classified live |

---

## 🖼 Screenshots

| Analyze ticket (Hinglish) | Fraud detection |
|---|---|
| ![analyze](assets/analyze_ticket.png) | ![fraud](assets/fraud_detection.png) |
| **Live simulation (every 5 s)** | **RAG policy Q&A** |
| ![live](assets/live_simulation.png) | ![rag](assets/rag_policy.png) |

![analytics](assets/analytics_models.png)

---

## 🏗 Architecture

```mermaid
flowchart LR
    T[Incoming ticket<br/>EN / Hinglish / Hindi] --> P[Preprocessing<br/>clean · Hinglish normalise · lang detect]
    P --> F[Features<br/>word TF-IDF + char TF-IDF<br/>+ length, urgent words, '!' count]
    F --> M1[Category model]
    F --> M2[Priority model]
    F --> M3[Sentiment model]
    M2 --> S[SHAP explanation]
    M1 & M2 & M3 --> R[Fraud rules + Escalation rules]
    T --> E[MiniLM embedding] --> FA[(FAISS)]
    FA --> RAG[Top-k policy chunks<br/>from faq.txt]
    RAG --> G[Gemini<br/>summary · reply · next action]
    R --> G
    G --> UI[Streamlit dashboard / FastAPI]
    R --> DB[(SQLite ticket store<br/>stats · root cause)]
```

---

## 📊 Dataset

Final CSV: [`data/support_tickets.csv`](data/support_tickets.csv) — **2,517 tickets**

`ticket_text, category, priority, sentiment, language, is_fraud, source`

| Source | Rows | What |
|---|---|---|
| **Hugging Face `clinc/clinc_oos`** (real user queries) | 900 | intents mapped → `card_declined`→Payment Failed, `account_blocked / freeze_account / pin_change…`→Account, `report_fraud`→Fraud, `order_status / lost_luggage…`→Order Late |
| **Hugging Face `cardiffnlp/tweet_eval`** (real tweets) | 60k (5k used) | sentiment labels; used to weak-label clinc sentiment **and** as extra sentiment training data |
| **Hinglish** (generated + brief examples) | 521 | e.g. *"Bhaiya refund kab aayega, 5 din ho gaye, urgent hai"* |
| **Hindi** (generated) | 182 | e.g. *"मेरा रिफंड अभी तक नहीं आया, 7 दिन हो गए"* |
| **English** (generated) | 914 | Refund + Bug (clinc has no such intents) and scam / OTP tickets |

* `priority` is produced with **labelling functions (weak supervision, Snorkel-style)**: category risk + urgent words +
  critical terms (*crash, kat gaya, debited*) + negativity + days waited + 5 % annotator noise. Fraud is always HIGH.
* If Hugging Face is unreachable, `src/build_dataset.py` falls back to a fully synthetic dataset — the pipeline never breaks.
* Rebuild: `python -m src.build_dataset` (or `--offline`).

---

## 🤖 Results (20 % stratified hold-out test set)

| Task | Model | Precision | Recall | **F1 (macro)** | ROC-AUC | Accuracy |
|---|---|---|---|---|---|---|
| Category | **Logistic Regression ✅** | 0.983 | 0.983 | **0.983** | 1.000 | 0.982 |
| Category | Random Forest | 0.973 | 0.970 | 0.971 | 0.999 | 0.970 |
| Category | XGBoost | 0.975 | 0.973 | 0.973 | 0.999 | 0.972 |
| Priority | Logistic Regression | 0.800 | 0.800 | 0.800 | 0.927 | 0.837 |
| Priority | Random Forest | 0.803 | 0.774 | 0.780 | 0.935 | 0.835 |
| Priority | **XGBoost ✅** | 0.825 | 0.810 | **0.815** | 0.939 | 0.857 |
| Sentiment | Logistic Regression | 0.928 | 0.916 | 0.922 | 0.986 | 0.905 |
| Sentiment | Random Forest | 0.938 | 0.921 | 0.929 | 0.985 | 0.917 |
| Sentiment | **XGBoost ✅** | 0.942 | 0.933 | **0.937** | 0.986 | 0.923 |

* Class imbalance → `class_weight='balanced'` (LR), `'balanced_subsample'` (RF), balanced `sample_weight` (XGBoost).
* Best model per task is chosen by **macro-F1** (not accuracy) and saved to `models/model.pkl`.
* Confusion matrices: [`reports/confusion_category.png`](reports/confusion_category.png), [`priority`](reports/confusion_priority.png), [`sentiment`](reports/confusion_sentiment.png) · comparison chart: [`reports/model_comparison.png`](reports/model_comparison.png) · global SHAP: [`reports/shap_priority_high.png`](reports/shap_priority_high.png)

> **Honest note for interviews:** category F1 is high because intents are lexically distinct; priority (~0.81 F1) is the hard,
> realistic task — its labels are weak-supervised and include 5 % noise, so a perfect score would actually indicate leakage.

### 🧠 SHAP example

```
"Bhaiya refund kab aayega, 5 din ho gaye, urgent hai"  →  HIGH
   'urgent' +36 pts · 'refund' +19 pts · '5 din' +15 pts · critical words (0) -7 pts
```
Points = share of the total SHAP evidence for the predicted class, scaled to 100. Char n-gram SHAP values are folded back
onto the words that contain them so Hinglish spelling variants (*refnd*, *nhi*) stay readable.

---

## ✨ Features checklist

- [x] English + **Hinglish** + **Hindi** preprocessing (spelling normalisation, Devanagari kept, PII masking)
- [x] Feature engineering: text length, urgent-word count (*urgent, refund, fraud, 5 din…*), `!` count, CAPS ratio, days waited…
- [x] Logistic Regression vs Random Forest vs XGBoost × 3 tasks
- [x] Precision, Recall, F1, Confusion Matrix, ROC-AUC (not just accuracy)
- [x] `class_weight='balanced'`
- [x] SHAP explanations per ticket + global
- [x] Sentence-Transformers `all-MiniLM-L6-v2` + **FAISS** (FAQ RAG + similar past tickets)
- [x] Gemini: 2-line summary, auto-reply **in the same language**, next action — grounded only in `faq.txt`
- [x] Works **without** an API key (FAQ-grounded template fallback)
- [x] Fraud / scam blocking, auto-escalation, root-cause analytics
- [x] Live ticket simulation (new ticket every 5 s)
- [x] FastAPI: `/predict_ticket`, `/ask_rag`, `/get_stats` (+ `/predict_batch`, `/simulate`, `/health`)
- [x] Streamlit premium dark UI, CSV bulk upload + download
- [x] Unit / end-to-end tests (`pytest`)

---

## 🛠 Tech stack

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `SHAP` · `sentence-transformers` · `FAISS` · `Hugging Face datasets` ·
`google-genai (Gemini)` · `FastAPI` · `Uvicorn` · `Streamlit` · `Plotly` · `SQLite` · `pytest`

---

## 📁 Project structure

```
ResolveAI/
├── app/
│   ├── main.py               # FastAPI backend
│   └── streamlit_app.py      # Streamlit dashboard (dark UI)
├── data/
│   ├── support_tickets.csv   # final dataset (2,517 tickets)
│   └── tweet_eval_sentiment.csv  # real tweets for sentiment
├── notebooks/
│   └── ResolveAI_EDA_and_Models.ipynb
├── src/
│   ├── preprocessing.py      # cleaning, Hinglish handling, TF-IDF, features
│   ├── build_dataset.py      # HF download + Hinglish + weak labelling
│   ├── synthetic_data.py     # Hinglish / Hindi / English ticket generator
│   ├── train.py              # LR vs RF vs XGBoost, metrics, model.pkl
│   ├── explain.py            # SHAP
│   ├── embeddings.py         # MiniLM + FAISS
│   ├── llm_rag.py            # RAG + Gemini (+ fallback)
│   ├── intelligence.py       # fraud, escalation, ticket store / stats
│   └── pipeline.py           # end-to-end engine + live simulator
├── reports/                  # metrics.json, comparison + confusion + SHAP charts
├── assets/                   # screenshots
├── tests/test_resolveai.py
├── faq.txt                   # company policy knowledge base (RAG source)
├── DEPLOY_GUIDE.md           # GitHub upload + Streamlit deploy + Gemini key (Hinglish)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 How to run

```bash
git clone https://github.com/Shibbm/ResolveAI.git
cd ResolveAI
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                # paste your GEMINI_API_KEY (optional)

python -m src.train                 # trains 9 models, writes models/model.pkl + reports/ (~3 min)
streamlit run app/streamlit_app.py  # http://localhost:8501
```

FastAPI backend (optional, separate terminal):

```bash
uvicorn app.main:app --reload --port 8000     # docs at http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/predict_ticket -H "Content-Type: application/json" \
     -d '{"ticket_text": "Bhaiya refund kab aayega, 5 din ho gaye", "customer_id": "CUST1001"}'
curl -X POST localhost:8000/ask_rag -H "Content-Type: application/json" \
     -d '{"question": "UPI refund kitne din me aata hai?"}'
curl localhost:8000/get_stats
```

To make the Streamlit UI call the API instead of the in-process engine: `RESOLVEAI_API_URL=http://localhost:8000 streamlit run app/streamlit_app.py`

Tests: `pytest -q`

> `models/model.pkl` is git-ignored. If it is missing (fresh clone / Streamlit Cloud), the app trains it automatically on first start in fast mode (~1-2 min).

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (public).
2. Go to **https://share.streamlit.io** → *Create app* → *Deploy a public app from GitHub*.
3. Repository `Shibbm/ResolveAI`, branch `main`, main file **`app/streamlit_app.py`**.
4. *Advanced settings* → Python **3.12** → *Secrets*:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```
5. Deploy. First boot installs packages and trains the models (~3-5 min); later loads are instant.

## 🔑 Gemini API key

Get a free key at **https://aistudio.google.com/apikey** → put it in `.env` (local) or Streamlit *Secrets* (cloud).
Never commit `.env` — it is in `.gitignore`.

---

## 🔮 Future work

Fine-tune a multilingual transformer (MuRIL / IndicBERT) for Hinglish, active learning from agent corrections,
WhatsApp / email ingestion, per-agent routing and SLA breach prediction.

---

<div align="center">

**Built with ❤️ by Shivam Singh Chauhan** · [GitHub @Shibbm](https://github.com/Shibbm)

</div>
