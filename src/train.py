"""
ResolveAI - Model Training
==========================
Trains THREE classifiers for THREE tasks and compares them:

    Tasks  : category (6 classes) | priority (HIGH/MEDIUM/LOW) | sentiment (Pos/Neg/Neu)
    Models : Logistic Regression  | Random Forest              | XGBoost

* Features: word TF-IDF (1-2 grams) + char TF-IDF (2-5 grams, Hinglish-robust)
            + hand-crafted features (length, urgent word count, '!' count, ...)
* Imbalance: class_weight='balanced' (LR / RF) and balanced sample weights (XGBoost)
* Metrics : Accuracy, macro Precision / Recall / F1, ROC-AUC (OvR), Confusion Matrix
* Best model per task (by macro-F1) is saved to models/model.pkl
* Sentiment training is augmented with real tweets from tweet_eval (if available)

Run:
    python -m src.train            # full training + reports
    python -m src.train --fast     # quicker (used for auto-train on Streamlit Cloud)

Author: Shivam Singh Chauhan
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.preprocessing import TicketFeaturizer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "support_tickets.csv"
TWEET_CSV = ROOT / "data" / "tweet_eval_sentiment.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_PATH = MODEL_DIR / "model.pkl"

TASKS = ["category", "priority", "sentiment"]
SEED = 42


# ---------------------------------------------------------------------------
def get_models(n_classes: int, fast: bool = False) -> dict:
    n_trees = 150 if fast else 300
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000, C=5.0, class_weight="balanced", solver="lbfgs"),
        "Random Forest": RandomForestClassifier(
            n_estimators=n_trees, class_weight="balanced_subsample", min_samples_leaf=1,
            n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=n_trees, max_depth=6, learning_rate=0.15, subsample=0.9,
            colsample_bytree=0.5, tree_method="hist", n_jobs=-1, random_state=SEED,
            objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss"),
    }


def evaluate(model, X, y_true, classes) -> dict:
    y_pred = model.predict(X)
    proba = model.predict_proba(X)
    try:
        auc = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "roc_auc_ovr": auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(classes))).tolist(),
        "report": classification_report(y_true, y_pred, labels=range(len(classes)),
                                        target_names=classes, zero_division=0, output_dict=True),
    }


def load_data() -> pd.DataFrame:
    if not DATA_CSV.exists():
        print("[train] dataset not found -> building it (HF + synthetic)...")
        from src.build_dataset import build
        build(use_hf=True)
    df = pd.read_csv(DATA_CSV)
    return df.dropna(subset=["ticket_text"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
def plot_reports(results: dict, bundle: dict) -> None:
    """Confusion matrices + model comparison chart (PNG) for the README."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        return
    plt.style.use("dark_background")
    REPORT_DIR.mkdir(exist_ok=True)

    # 1) Comparison bar chart (macro-F1)
    rows = [{"task": t, "model": m, "F1 (macro)": r["f1_macro"]}
            for t, models in results.items() for m, r in models.items()]
    comp = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=comp, x="task", y="F1 (macro)", hue="model", ax=ax,
                palette=["#7c5cff", "#22c55e", "#f59e0b"])
    ax.set_ylim(0, 1.05)
    ax.set_title("ResolveAI - Model comparison (macro F1, test set)")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "model_comparison.png", dpi=130)
    plt.close(fig)

    # 2) Confusion matrix of the best model per task
    for task in TASKS:
        info = bundle["tasks"][task]
        cm = np.array(results[task][info["model_name"]]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(6.5, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="mako", xticklabels=info["classes"],
                    yticklabels=info["classes"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{task.title()} - {info['model_name']}")
        fig.tight_layout()
        fig.savefig(REPORT_DIR / f"confusion_{task}.png", dpi=130)
        plt.close(fig)


def shap_global_summary(bundle: dict, texts: list[str]) -> None:
    """Top words pushing tickets to HIGH priority (global SHAP) -> PNG + JSON."""
    try:
        from src.explain import global_top_words
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    top = global_top_words(bundle, texts, task="priority", target_class="HIGH", top_k=15)
    if not top:
        return
    (REPORT_DIR / "shap_priority_high.json").write_text(json.dumps(top, indent=2, ensure_ascii=False))
    plt.style.use("dark_background")
    words = [w for w, _ in top][::-1]
    vals = [v for _, v in top][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(words, vals, color=["#ef4444" if v > 0 else "#22c55e" for v in vals])
    ax.set_title("SHAP: words that push a ticket to HIGH priority")
    ax.set_xlabel("mean SHAP contribution (points)")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "shap_priority_high.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
def train(fast: bool = False, make_reports: bool = True) -> dict:
    t0 = time.time()
    df = load_data()
    print(f"[train] {len(df)} tickets | languages: {df['language'].value_counts().to_dict()}")

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["category"])

    # Real tweets (tweet_eval) are added to SENTIMENT training only
    tweets = None
    if TWEET_CSV.exists():
        tweets = pd.read_csv(TWEET_CSV).dropna()
        tweets = tweets.sample(n=min(len(tweets), 2500 if fast else 5000), random_state=SEED)
        print(f"[train] + {len(tweets)} real tweets (tweet_eval) for sentiment")

    featurizer = TicketFeaturizer()
    fit_texts = list(train_df["ticket_text"]) + (list(tweets["text"]) if tweets is not None else [])
    featurizer.fit(fit_texts)
    X_train = featurizer.transform(train_df["ticket_text"])
    X_test = featurizer.transform(test_df["ticket_text"])
    X_tweets = featurizer.transform(tweets["text"]) if tweets is not None else None
    print(f"[train] feature matrix: {X_train.shape[1]} features")

    bundle = {"featurizer": featurizer, "tasks": {}, "metrics": {},
              "trained_at": datetime.now().isoformat(timespec="seconds"),
              "n_train": len(train_df), "n_test": len(test_df)}
    results: dict = {}
    comparison_rows = []

    for task in TASKS:
        le = LabelEncoder().fit(df[task])
        classes = list(le.classes_)
        y_tr = le.transform(train_df[task])
        y_te = le.transform(test_df[task])
        Xtr = X_train
        if task == "sentiment" and X_tweets is not None:
            from scipy import sparse
            Xtr = sparse.vstack([X_train, X_tweets]).tocsr()
            y_tr = np.concatenate([y_tr, le.transform(tweets["sentiment"])])

        results[task] = {}
        print(f"\n===== TASK: {task.upper()}  classes={classes} =====")
        for name, model in get_models(len(classes), fast).items():
            ts = time.time()
            if name == "XGBoost":
                model.fit(Xtr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
            else:
                model.fit(Xtr, y_tr)
            m = evaluate(model, X_test, y_te, classes)
            m["train_seconds"] = round(time.time() - ts, 1)
            m["_model"] = model
            results[task][name] = m
            comparison_rows.append({
                "task": task, "model": name, "accuracy": m["accuracy"],
                "precision_macro": m["precision_macro"], "recall_macro": m["recall_macro"],
                "f1_macro": m["f1_macro"], "roc_auc_ovr": m["roc_auc_ovr"],
                "train_seconds": m["train_seconds"]})
            print(f"  {name:<20} P={m['precision_macro']:.3f} R={m['recall_macro']:.3f} "
                  f"F1={m['f1_macro']:.3f} AUC={m['roc_auc_ovr']:.3f} Acc={m['accuracy']:.3f} "
                  f"({m['train_seconds']}s)")

        best = max(results[task], key=lambda k: results[task][k]["f1_macro"])
        print(f"  --> BEST for {task}: {best}")
        print(pd.DataFrame(results[task][best]["confusion_matrix"], index=classes, columns=classes))
        bundle["tasks"][task] = {"model": results[task][best]["_model"], "model_name": best,
                                 "label_encoder": le, "classes": classes}
        # keep the LR model too: fast + exact SHAP fallback
        bundle["tasks"][task]["linear_model"] = results[task]["Logistic Regression"]["_model"]

    # strip model objects from metrics before saving
    for task in results:
        for name in results[task]:
            results[task][name].pop("_model", None)
    bundle["metrics"] = results
    bundle["background"] = X_train[np.random.RandomState(SEED).choice(
        X_train.shape[0], size=min(200, X_train.shape[0]), replace=False)]

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"\n[train] saved best models -> {MODEL_PATH}")

    if make_reports:
        REPORT_DIR.mkdir(exist_ok=True)
        pd.DataFrame(comparison_rows).round(4).to_csv(REPORT_DIR / "model_comparison.csv", index=False)
        (REPORT_DIR / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
        plot_reports(results, bundle)
        shap_global_summary(bundle, list(test_df["ticket_text"].sample(
            n=min(300, len(test_df)), random_state=SEED)))
        print(f"[train] reports -> {REPORT_DIR}")
        print("\n" + pd.DataFrame(comparison_rows).round(3).to_string(index=False))

    print(f"\n[train] done in {time.time() - t0:.1f}s")
    return bundle


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-reports", action="store_true")
    a = ap.parse_args()
    train(fast=a.fast, make_reports=not a.no_reports)
