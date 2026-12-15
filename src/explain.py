"""
ResolveAI - Explainability with SHAP
====================================
Answers: "Kis word ki wajah se HIGH priority mila?"

explain_prediction() returns per-word contributions in *points*
(share of the total SHAP evidence, scaled to 100), e.g.

    [{"feature": "urgent", "points": +31.2}, {"feature": "refund", "points": +18.5}, ...]

* Logistic Regression -> shap.LinearExplainer (exact, fast)
* RandomForest / XGBoost -> shap.TreeExplainer
* Char n-gram SHAP values are folded back onto the words that contain them,
  so the output is human-readable even for Hinglish spelling variants.

Author: Shivam Singh Chauhan
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from src.preprocessing import CRITICAL_WORDS, NEGATIVE_WORDS, clean_text, extract_handcrafted, find_urgent_words

NUM_LABELS = {
    "text_length": "ticket length",
    "word_count": "word count",
    "urgent_word_count": "urgent words count",
    "exclamation_count": "'!' count",
    "question_count": "'?' count",
    "caps_ratio": "CAPS usage",
    "critical_word_count": "critical words",
    "negative_word_count": "negative words",
    "positive_word_count": "positive words",
    "max_days_mentioned": "days waited",
    "has_amount": "amount mentioned",
    "devanagari_ratio": "Hindi script",
}

_EXPLAINER_CACHE: dict = {}


def _class_slice(values, cls_idx: int, n_features: int) -> np.ndarray:
    """Normalise the many shapes SHAP can return to a 1-D vector for one class."""
    if isinstance(values, list):                       # old API: list[class] of (n, F)
        v = np.asarray(values[cls_idx])
    else:
        v = np.asarray(values)
        if v.ndim == 3:                                # (n, F, C)
            v = v[:, :, cls_idx]
        elif v.ndim == 2 and v.shape[1] != n_features and v.shape[0] == n_features:
            v = v[:, cls_idx]
    v = np.asarray(v)
    return v.reshape(-1)[:n_features] if v.ndim > 1 else v


def _shap_vector(bundle: dict, task: str, X, cls_idx: int, prefer: str = "best") -> tuple[np.ndarray, str]:
    info = bundle["tasks"][task]
    model = info["model"] if prefer == "best" else info["linear_model"]
    name = info["model_name"] if prefer == "best" else "Logistic Regression"
    n_features = X.shape[1]
    try:
        import shap

        key = (task, id(model))
        if name == "Logistic Regression":
            if key not in _EXPLAINER_CACHE:
                _EXPLAINER_CACHE[key] = shap.LinearExplainer(model, bundle["background"])
            vals = _EXPLAINER_CACHE[key].shap_values(X)
        else:
            if key not in _EXPLAINER_CACHE:
                _EXPLAINER_CACHE[key] = shap.TreeExplainer(model)
            Xd = X.toarray() if name == "Random Forest" else X
            vals = _EXPLAINER_CACHE[key].shap_values(Xd, check_additivity=False) \
                if name == "Random Forest" else _EXPLAINER_CACHE[key].shap_values(Xd)
        return _class_slice(vals, cls_idx, n_features), f"SHAP ({name})"
    except Exception:  # noqa: BLE001  -> exact linear fallback (coef * (x - mean))
        lin = info["linear_model"]
        mean = np.asarray(bundle["background"].mean(axis=0)).reshape(-1)
        x = X.toarray().reshape(-1)
        return lin.coef_[cls_idx] * (x - mean), "linear attribution (Logistic Regression)"


def _fold_to_words(feature_names, contrib: np.ndarray, X, text: str) -> dict:
    """Aggregate word / char / numeric feature contributions into readable tokens."""
    cleaned = clean_text(text)
    tokens = cleaned.split()
    present = set(X.nonzero()[1])
    hand = extract_handcrafted(text)
    out: dict = defaultdict(float)
    for j in np.argsort(-np.abs(contrib)):
        v = float(contrib[j])
        if abs(v) < 1e-9:
            break
        name = feature_names[j]
        kind, feat = name.split("::", 1)
        if kind == "num":
            lex = None
            if feat == "urgent_word_count":
                lex = find_urgent_words(text)
            elif feat == "critical_word_count":
                lex = [w for w in CRITICAL_WORDS if w in (cleaned + " " + text.lower())]
            elif feat == "negative_word_count":
                lex = [w for w in NEGATIVE_WORDS if re.search(rf"\b{re.escape(w)}\b", cleaned)]
            if lex:                                   # "urgent" -> +30 points (per word)
                for w in lex:
                    out[w] += v / len(lex)
                continue
            label = f"{NUM_LABELS.get(feat, feat)} ({round(hand[feat], 2) if isinstance(hand[feat], float) else hand[feat]})"
            out[label] += v
        elif j not in present:
            continue                                  # absent word -> not shown to user
        elif kind == "word":
            out[feat] += v
        else:                                         # char n-gram -> words containing it
            ng = feat.strip()
            owners = [t for t in tokens if ng and ng in t]
            owners = owners or [ng]
            for t in set(owners):
                out[t] += v / len(set(owners))
    return out


def explain_prediction(bundle: dict, text: str, task: str = "priority",
                       target_class: str | None = None, top_k: int = 8,
                       prefer: str = "best") -> dict:
    info = bundle["tasks"][task]
    fz = bundle["featurizer"]
    X = fz.transform([text])
    classes = info["classes"]
    if target_class is None:
        model = info["model"] if prefer == "best" else info["linear_model"]
        cls_idx = int(np.argmax(model.predict_proba(X)[0]))
    else:
        cls_idx = classes.index(target_class)
    contrib, method = _shap_vector(bundle, task, X, cls_idx, prefer)
    words = _fold_to_words(fz.get_feature_names_out(), contrib, X, text)
    total = sum(abs(v) for v in words.values()) or 1.0
    items = sorted(words.items(), key=lambda kv: -abs(kv[1]))[:top_k]
    return {
        "task": task,
        "explained_class": classes[cls_idx],
        "method": method,
        "contributions": [{"feature": k, "points": round(100 * v / total, 1)} for k, v in items],
    }


def explanation_sentence(exp: dict) -> str:
    """'"urgent" ki wajah se +30 points HIGH ki taraf' style one-liner."""
    pos = [c for c in exp["contributions"] if c["points"] > 0][:3]
    if not pos:
        return "No single word dominated this prediction."
    parts = [f"'{c['feature']}' (+{c['points']:.0f} pts)" for c in pos]
    return f"{exp['explained_class']} {exp['task']} mainly because of " + ", ".join(parts)


def global_top_words(bundle: dict, texts: list[str], task: str = "priority",
                     target_class: str = "HIGH", top_k: int = 15) -> list:
    """Average contribution (points) of each word towards `target_class` across texts."""
    agg: dict = defaultdict(list)
    for t in texts:
        try:
            exp = explain_prediction(bundle, t, task, target_class, top_k=50, prefer="linear")
        except Exception:  # noqa: BLE001
            continue
        for c in exp["contributions"]:
            if re.search(r"\(.*\)$", c["feature"]):
                continue                    # global chart = words only
            agg[c["feature"]].append(c["points"])
    scored = [(k, float(np.sum(v) / len(texts))) for k, v in agg.items() if len(v) >= 3]
    scored.sort(key=lambda kv: -kv[1])
    return [(k, round(v, 2)) for k, v in scored[:top_k]]
