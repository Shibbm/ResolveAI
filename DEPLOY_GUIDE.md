# 🚀 ResolveAI - GitHub Upload + Streamlit Deploy + Gemini Key (step-by-step)

## 0. Local pe chala ke dekho (5 min)

```bash
cd ResolveAI
python -m venv venv
venv\Scripts\activate              # Windows
# source venv/bin/activate         # Mac / Linux
pip install -r requirements.txt
copy .env.example .env             # Windows  (Mac/Linux: cp .env.example .env)
#  -> .env kholo, GEMINI_API_KEY= ke aage apni key paste karo
python -m src.train                # 9 models train honge, models/model.pkl + reports/ banenge (~3 min)
streamlit run app/streamlit_app.py # browser me http://localhost:8501 khulega
```

FastAPI chahiye to dusre terminal me: `uvicorn app.main:app --reload --port 8000` → http://localhost:8000/docs

---

## 1. GitHub pe upload kaise karo

1. https://github.com/new kholo (login as **Shibbm**).
2. Repository name: `ResolveAI` · **Public** · README / .gitignore *mat* tick karo (humare paas already hai) → **Create repository**.
3. Project folder me terminal kholo aur ye chalao:

```bash
git init
git add .
git commit -m "ResolveAI - Smart Customer Support Intelligence"
git branch -M main
git remote add origin https://github.com/Shibbm/ResolveAI.git
git push -u origin main
```

4. Password maange to GitHub password nahi chalega → **Personal Access Token** do:
   GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate new token → `repo` tick → copy karke password ki jagah paste.
5. Check: `.env` aur `models/model.pkl` GitHub pe **nahi** dikhne chahiye (`.gitignore` unhe rokta hai). ✅

> Git install nahi hai? https://git-scm.com/downloads · Ya GitHub Desktop use karo (Add local repository → Publish).

---

## 2. Streamlit Cloud pe deploy kaise karo (free)

1. https://share.streamlit.io kholo → **Continue with GitHub** se login.
2. **Create app** → *Deploy a public app from GitHub*.
3. Fill karo:
   - Repository: `Shibbm/ResolveAI`
   - Branch: `main`
   - Main file path: **`app/streamlit_app.py`**
   - App URL: jaise `resolveai-shivam` (optional)
4. **Advanced settings**:
   - Python version: **3.12**
   - Secrets box me paste karo:
     ```toml
     GEMINI_API_KEY = "yaha_apni_key"
     ```
5. **Deploy** dabao. Pehli baar 3-5 min lagenge (packages install + model auto-train, kyunki model.pkl GitHub pe nahi hai). Uske baad app turant khulega.
6. Link copy karke README ke top pe aur resume / LinkedIn pe daal do.

**Common errors**
| Error | Fix |
|---|---|
| `ModuleNotFoundError: src` | Main file path exactly `app/streamlit_app.py` hona chahiye |
| App bahut der se "booting" | Pehli baar model train ho raha hai, 2-3 min ruk jao |
| Reply "template (FAQ-grounded)" dikha raha hai | Secrets me `GEMINI_API_KEY` sahi daalo → app ⋮ menu → Reboot |
| Memory limit | ⋮ → Reboot app; `EMBEDDING_MODEL` same rehne do (MiniLM chhota model hai) |

---

## 3. Gemini API key kahan se lo aur kahan daalo

1. https://aistudio.google.com/apikey kholo → Google account se login.
2. **Create API key** → koi bhi project choose karo → key copy karo (`AIza...` se start hoti hai). Free tier kaafi hai demo ke liye.
3. Kahan daalni hai:
   - **Local**: project root me `.env` file → `GEMINI_API_KEY=AIza...`
   - **Streamlit Cloud**: App → ⋮ → Settings → **Secrets** → `GEMINI_API_KEY = "AIza..."`
4. Key kabhi GitHub pe commit mat karna. Leak ho jaye to AI Studio me delete karke nayi bana lo.
5. Optional: specific model chahiye to `.env` me `GEMINI_MODEL=gemini-3.8-flash` (default automatically try karta hai: gemini-3.8-flash → gemini-flash-latest → gemini-3.5-flash-lite).

Key na ho tab bhi app chalega — reply FAQ se template engine banayega (badge pe "engine: template (FAQ-grounded)" dikhega).
