#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import re

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_fscore_support, accuracy_score
)

# === конфиг ===
RANDOM_STATE = 42
N_COMPONENTS = 512
NGRAM_RANGE = (3, 5)
TFIDF_KW = dict(analyzer="char", ngram_range=NGRAM_RANGE, min_df=2, max_df=0.995)  # чуть чистим редкости
BASE_DIR = Path(r"C:\Users\sasha\PycharmProjects\BcWork ML fun\dataset")
TRAIN_PATH = BASE_DIR / "csic2010_train_prepared.csv"
TEST_PATH  = BASE_DIR / "csic2010_test_prepared.csv"
MODEL_DIR = Path("modelFiles"); MODEL_DIR.mkdir(exist_ok=True)

TEXT_COL = "text"
NUM_COLS = [
    "url_len","url_depth","url_has_query","param_count","pct_encoded_ratio",
    "body_len","has_eq","digit_ratio","special_ratio","entropy",
    "has_traversal","has_sql","has_xss","has_cmd"
]

_pct_re = re.compile(r"%[0-9a-fA-F]{2}")

def _entropy(s: str) -> float:
    if not s:
        return 0.0
    b = s.encode("utf-8", "ignore")
    if not b:
        return 0.0
    arr = np.frombuffer(b, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    p = counts[counts > 0] / arr.size
    return float(-(p * np.log2(p)).sum())

def _ratio(s: str, pred) -> float:
    if not s: return 0.0
    n = len(s)
    return sum(1 for c in s if pred(c)) / n if n else 0.0

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    # безопасно работаем с строками
    url  = df.get("url",  "").fillna("").astype(str)
    body = df.get("body", "").fillna("").astype(str)
    txt  = df.get("text", "").fillna("").astype(str).str.lower()

    # URL
    df["url_len"] = url.str.len()
    df["url_depth"] = url.str.count("/")
    df["url_has_query"] = url.str.contains(r"\?", regex=True).astype(int)
    df["param_count"] = url.str.count("&") + body.str.count("&")
    df["pct_encoded_ratio"] = url.apply(lambda s: len(_pct_re.findall(s)) / max(len(s), 1))

    # BODY
    df["body_len"] = body.str.len()
    df["has_eq"] = body.str.contains("=").astype(int)
    df["digit_ratio"]   = body.apply(lambda s: _ratio(s, str.isdigit))
    df["special_ratio"] = body.apply(lambda s: _ratio(s, lambda c: not c.isalnum()))
    df["entropy"] = body.apply(_entropy)

    # паттерны (исправили предупреждение regex: несохраняющаяся группа и экранирование)
    df["has_traversal"] = txt.str.contains(r"\.\./").astype(int)
    df["has_sql"] = txt.str.contains(r"(?:select|union|sleep|or\s+1=1|--)", regex=True).astype(int)
    df["has_xss"] = txt.str.contains(r"(?:<script|javascript:|onerror|onload|<img)", regex=True).astype(int)
    df["has_cmd"] = txt.str.contains(r"(?:;|&&|\|)", regex=True).astype(int)

    return df

def build_features(transform_for="linear"):
    # текстовый поток
    text_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_KW)),
        ("svd",   TruncatedSVD(n_components=N_COMPONENTS, random_state=RANDOM_STATE)),
    ])
    # числовой поток:
    # линейным моделям полезен скейлер; RF не требует
    if transform_for == "linear":
        num_pipe = Pipeline([("scaler", StandardScaler(with_mean=False))])
    else:
        num_pipe = "passthrough"

    feats = ColumnTransformer([
        ("text", text_pipe, TEXT_COL),
        ("num",  num_pipe,  NUM_COLS),
    ], remainder="drop")
    return feats

def build_models():
    # калиброванный SVM (даёт predict_proba -> удобно двигать порог)
    base_svm = LinearSVC(class_weight="balanced", max_iter=2000, dual=False, random_state=RANDOM_STATE)
    svm_cal  = CalibratedClassifierCV(base_svm, method="isotonic", cv=3)

    models = {
        "svd_logreg": Pipeline([
            ("feats", build_features("linear")),
            ("clf",   LogisticRegression(class_weight="balanced", max_iter=2000,
                                         solver="liblinear", random_state=RANDOM_STATE)),
        ]),
        "svd_svm_cal": Pipeline([
            ("feats", build_features("linear")),
            ("clf",   svm_cal),
        ]),
        "svd_rf": Pipeline([
            ("feats", build_features("rf")),
            ("clf",   RandomForestClassifier(n_estimators=400, max_depth=20,
                                             class_weight="balanced", n_jobs=-1,
                                             random_state=RANDOM_STATE)),
        ]),
    }
    return models

def save_metrics_csv(rows, out_path: Path):
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8")

def main():
    t0 = time.time()
    train_df = pd.read_csv(TRAIN_PATH)
    test_df  = pd.read_csv(TEST_PATH)

    # обязательные колонки
    for col in ("text","label"):
        if col not in train_df.columns or col not in test_df.columns:
            raise ValueError(f"Отсутствует колонка '{col}' в train/test CSV")

    # дешёвое обогащение прямо в рантайме
    train_df = add_features(train_df.copy())
    test_df  = add_features(test_df.copy())

    x_train, y_train = train_df, train_df["label"].astype(int)
    x_test,  y_test  = test_df,  test_df["label"].astype(int)

    models = build_models()

    all_preds_long = []
    metrics_rows   = []

    for name, pipe in models.items():
        print(f"\n=== Training & evaluating: {name} ===")
        t1 = time.time()
        pipe.fit(x_train, y_train)
        y_pred = pipe.predict(x_test)

        # сохраняем весь pipeline
        joblib.dump(pipe, MODEL_DIR / f"{name}.joblib")

        # метрики
        acc = accuracy_score(y_test, y_pred)
        p, r, f1, support = precision_recall_fscore_support(
            y_test, y_pred, average=None, labels=[0,1]
        )
        cm = confusion_matrix(y_test, y_pred, labels=[0,1])
        print("Accuracy:", f"{acc:.4f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred, digits=4))
        print("Confusion Matrix [rows=true 0/1, cols=pred 0/1]:")
        print(cm)

        # вероятности, если доступны (логрег/калибр. SVM)
        proba_supported = hasattr(pipe.named_steps["clf"], "predict_proba")
        proba = pipe.predict_proba(x_test)[:,1] if proba_supported else None

        metrics_rows.append({
            "model": name,
            "accuracy": acc,
            "precision_0": p[0], "recall_0": r[0], "f1_0": f1[0], "support_0": support[0],
            "precision_1": p[1], "recall_1": r[1], "f1_1": f1[1], "support_1": support[1],
            "tp": int(cm[1,1]), "fp": int(cm[0,1]), "fn": int(cm[1,0]), "tn": int(cm[0,0]),
            "proba_available": proba_supported,
            "elapsed_sec": round(time.time() - t1, 2),
        })

        part = pd.DataFrame({
            "id": test_df["id"] if "id" in test_df.columns else np.arange(len(y_test)),
            "true_label": y_test,
            "predicted_label": y_pred,
            "model": name
        })
        if proba_supported:
            part["proba_1"] = proba
        all_preds_long.append(part)

    preds_path   = MODEL_DIR / "test_predictions_all_models.csv"
    metrics_path = MODEL_DIR / "metrics_summary.csv"
    pd.concat(all_preds_long, ignore_index=True).to_csv(preds_path, index=False, encoding="utf-8")
    save_metrics_csv(metrics_rows, metrics_path)

    print(f"\n✅ Saved predictions to: {preds_path}")
    print(f"✅ Saved metrics to    : {metrics_path}")
    print(f"⏱  Total elapsed: {round(time.time() - t0, 2)} sec")

if __name__ == "__main__":
    main()
