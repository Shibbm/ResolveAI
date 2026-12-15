"""
ResolveAI - Embeddings + FAISS vector store
===========================================
* Encoder  : sentence-transformers/all-MiniLM-L6-v2 (384-d, multilingual-friendly enough
             for English + Hinglish; Hindi works reasonably via sub-words)
* Fallback : if the model cannot be downloaded (offline / no torch), a HashingVectorizer
             (word + char n-grams) embedding is used, so the app never crashes.
* Index    : FAISS IndexFlatIP on L2-normalised vectors  ==  cosine similarity

Used for:
    1. RAG  - retrieve the most relevant FAQ / policy chunks for a ticket
    2. Similar-ticket search - "these 3 past tickets looked like this one"

Author: Shivam Singh Chauhan
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "models" / "faiss"
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


class Embedder:
    """Singleton-style text encoder with graceful fallback."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init()
        return cls._instance

    def _init(self):
        self.backend = "hashing"
        self.model = None
        if os.getenv("RESOLVEAI_DISABLE_ST") != "1":
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(MODEL_NAME, device="cpu")
                self.backend = "sentence-transformers"
            except Exception as exc:  # noqa: BLE001
                print(f"[embeddings] MiniLM unavailable ({type(exc).__name__}) -> hashing fallback")
        if self.model is None:
            from sklearn.feature_extraction.text import HashingVectorizer
            self._hv = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                         n_features=2 ** 12, alternate_sign=False, norm="l2")
        self.dim = 384 if self.model is not None else 2 ** 12

    def encode(self, texts: list[str]) -> np.ndarray:
        texts = [t if isinstance(t, str) else "" for t in texts]
        if self.model is not None:
            vecs = self.model.encode(texts, batch_size=64, show_progress_bar=False,
                                     normalize_embeddings=True, convert_to_numpy=True)
        else:
            vecs = self._hv.transform([t.lower() for t in texts]).toarray()
        vecs = np.asarray(vecs, dtype="float32")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.clip(norms, 1e-12, None)


class VectorStore:
    """Tiny FAISS wrapper that keeps metadata next to the vectors."""

    def __init__(self, name: str):
        self.name = name
        self.index = None
        self.meta: list[dict] = []
        self._matrix = None  # numpy fallback when faiss is missing

    # ---- build / persist ---------------------------------------------------
    def build(self, texts: list[str], metas: list[dict]) -> "VectorStore":
        emb = Embedder().encode(texts)
        self.meta = metas
        if faiss is not None:
            self.index = faiss.IndexFlatIP(emb.shape[1])
            self.index.add(emb)
        else:
            self._matrix = emb
        return self

    def _paths(self):
        return INDEX_DIR / f"{self.name}.faiss", INDEX_DIR / f"{self.name}.pkl"

    def save(self) -> None:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        idx_path, meta_path = self._paths()
        if faiss is not None and self.index is not None:
            faiss.write_index(self.index, str(idx_path))
        with open(meta_path, "wb") as f:
            pickle.dump({"meta": self.meta, "matrix": self._matrix,
                         "backend": Embedder().backend}, f)

    def load(self) -> bool:
        idx_path, meta_path = self._paths()
        if not meta_path.exists():
            return False
        with open(meta_path, "rb") as f:
            blob = pickle.load(f)
        if blob.get("backend") != Embedder().backend:
            return False                       # encoder changed -> rebuild
        self.meta, self._matrix = blob["meta"], blob["matrix"]
        if faiss is not None and idx_path.exists():
            self.index = faiss.read_index(str(idx_path))
        return self.index is not None or self._matrix is not None

    # ---- query ---------------------------------------------------------------
    def search(self, query: str, k: int = 3) -> list[dict]:
        q = Embedder().encode([query])
        k = min(k, len(self.meta))
        if k == 0:
            return []
        if self.index is not None:
            scores, ids = self.index.search(q, k)
            pairs = zip(ids[0], scores[0])
        else:
            sims = self._matrix @ q[0]
            top = np.argsort(-sims)[:k]
            pairs = zip(top, sims[top])
        return [{**self.meta[int(i)], "score": round(float(s), 3)} for i, s in pairs if i >= 0]


def build_ticket_index(df=None, max_rows: int = 3000) -> VectorStore:
    """Embed historical tickets -> FAISS (for 'similar past tickets')."""
    import pandas as pd
    if df is None:
        df = pd.read_csv(ROOT / "data" / "support_tickets.csv")
    df = df.head(max_rows)
    metas = df[["ticket_text", "category", "priority", "language"]].to_dict("records")
    store = VectorStore("tickets").build(df["ticket_text"].tolist(), metas)
    store.save()
    return store


def get_ticket_index() -> VectorStore:
    store = VectorStore("tickets")
    return store if store.load() else build_ticket_index()


if __name__ == "__main__":
    s = get_ticket_index()
    print("backend:", Embedder().backend)
    for r in s.search("Bhaiya refund kab aayega, 5 din ho gaye", k=3):
        print(r)
