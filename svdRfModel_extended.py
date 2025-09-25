#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json, re, time, logging, traceback
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support, accuracy_score)

# === Logging Setup ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)

# === Config ===
RANDOM_STATE = 42
N_COMPONENTS = 256
NGRAM_RANGE = (3, 5) # amnt of symbols to fetch as a word
TFIDF_KW = dict(analyzer="char", ngram_range=NGRAM_RANGE, min_df=2, max_df=0.995)

TARGET_RECALL_1 = 0.90
CLASS_WEIGHT_1  = 4
N_ESTIMATORS    = 800
MAX_DEPTH       = None
MIN_SAMPLES_LEAF = 1
MAX_FEATURES    = "sqrt"

DATASET_DIR = Path("processed")
MODEL_ROOT = Path("modelFiles"); MODEL_ROOT.mkdir(exist_ok=True)

TEXT_COL = "text"
NUM_COLS = [
    "url_len","url_depth","url_has_query","param_count","pct_encoded_ratio",
    "body_len","has_eq","digit_ratio","special_ratio","entropy",
    "has_traversal","has_sql","has_xss","has_cmd"
]

_pct_re = re.compile(r"%[0-9a-fA-F]{2}")

def _entropy(s: str) -> float:
    if not s: return 0.0
    b = s.encode("utf-8", "ignore")
    if not b: return 0.0
    arr = np.frombuffer(b, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    p = counts[counts>0] / arr.size
    return float(-(p * np.log2(p)).sum())

def _ratio(s: str, pred) -> float:
    if not s: return 0.0
    n = len(s)
    return sum(1 for c in s if pred(c)) / n if n else 0.0

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    url  = df.get("url", pd.Series([""] * len(df))).fillna("").astype(str)
    body = df.get("body", pd.Series([""] * len(df))).fillna("").astype(str)
    txt  = df.get("text", pd.Series([""] * len(df))).fillna("").astype(str).str.lower()

    df["url_len"] = url.str.len()
    df["url_depth"] = url.str.count("/")
    df["url_has_query"] = url.str.contains(r"\?", regex=True).astype(int)
    df["param_count"] = url.str.count("&") + body.str.count("&")
    df["pct_encoded_ratio"] = url.apply(lambda s: len(_pct_re.findall(s)) / max(len(s), 1))

    df["body_len"] = body.str.len()
    df["has_eq"] = body.str.contains("=").astype(int)
    df["digit_ratio"]   = body.apply(lambda s: _ratio(s, str.isdigit))
    df["special_ratio"] = body.apply(lambda s: _ratio(s, lambda c: not c.isalnum()))
    df["entropy"] = body.apply(_entropy)

    df["has_traversal"] = txt.str.contains(r"\.\./").astype(int)
    df["has_sql"] = txt.str.contains(r"(?:select|union|sleep|or\s+1=1|--)", regex=True).astype(int)
    df["has_xss"] = txt.str.contains(r"(?:<script|javascript:|onerror|onload|<img)", regex=True).astype(int)
    df["has_cmd"] = txt.str.contains(r"(?:;|&&|\|)", regex=True).astype(int)
    return df



def build_pipeline():
    text_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_KW)),
        ("svd",   TruncatedSVD(n_components=N_COMPONENTS, random_state=RANDOM_STATE)),
    ])
    feats = ColumnTransformer([
        ("text", text_pipe, TEXT_COL),
        ("num",  "passthrough", NUM_COLS),
    ])
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features=MAX_FEATURES,
        class_weight={0:1, 1:CLASS_WEIGHT_1},
        n_jobs=-1,
        random_state=RANDOM_STATE
    )
    return Pipeline([("feats", feats), ("clf", rf)])

def find_threshold_for_recall(y_true, y_prob, target_recall=0.90):
    fn_total = (y_true == 1).sum()
    best_thr, best_rec = 0.5, 0.0
    for thr in np.unique(y_prob)[::-1]:
        y_pred = (y_prob >= thr).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        rec = tp / fn_total if fn_total else 0.0
        if rec >= target_recall:
            return float(thr), float(rec)
    return best_thr, best_rec

def eval_at_threshold(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, average=None, labels=[0,1])
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    return acc, p, r, f1, sup, cm, y_pred

def load_label_map(path):
    with open(path, "r", encoding="utf-8") as f:
        lm = json.load(f)
    # classes sorted by their numeric id to align with sklearn's predict_proba columns
    inv = {v: k for k, v in lm.items()}
    classes = sorted(inv.keys())
    return lm, inv, classes

def process_dataset(dataset_prefix):
    start = time.time()
    logging.info(f"🔍 Processing: {dataset_prefix}")

    train_path      = DATASET_DIR / f"{dataset_prefix}_train_prepared.csv"
    test_path       = DATASET_DIR / f"{dataset_prefix}_test_prepared.csv"
    label_map_path  = DATASET_DIR / f"{dataset_prefix}_label_map.json"
    model_dir       = MODEL_ROOT / dataset_prefix
    model_dir.mkdir(exist_ok=True)

    # ── режим определяем из label-map ───────────────────────────────────────────
    lm, inv, classes = load_label_map(label_map_path)
    n_classes = len(classes)
    is_binary = (n_classes == 2)
    logging.info(f"🎯 Detected classes: {n_classes} (binary={is_binary})")

    logging.info(f"train path: {train_path}\n test path: {test_path}\n")
    logging.info("🔧 Reading files...")
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    # Если TEXT_COL пуст/неинформативен, склей url/body в текст
    if TEXT_COL not in train_df.columns or TEXT_COL not in test_df.columns:
        train_df[TEXT_COL] = train_df.get("url", "").fillna("").astype(str) + " " + \
                             train_df.get("body","").fillna("").astype(str)
        test_df[TEXT_COL]  = test_df.get("url","").fillna("").astype(str) + " " + \
                             test_df.get("body","").fillna("").astype(str)

    train_df = add_features(train_df.copy())
    test_df  = add_features(test_df.copy())

    logging.info("🔧 Turning labels to int...")
    y_train = train_df["label"].astype(int).values
    y_test  = test_df["label"].astype(int).values

    # Проверка: все классы теста должны встречаться в трейне
    uniq_tr, uniq_te = np.unique(y_train), np.unique(y_test)
    missing = set(uniq_te) - set(uniq_tr)
    if missing:
        raise ValueError(f"Classes {sorted(missing)} appear in TEST but not in TRAIN!")

    pipe = build_pipeline()

    logging.info("🔧 Training model (svd + random forest)...")
    pipe.fit(train_df, y_train)

    logging.info("🔧 Evaluating model...")

    proba = pipe.predict_proba(test_df)  # shape: [n_samples, n_classes]

    if is_binary:
        # Бинарная задача: порог по вероятности позитивного класса (id=1)
        treshold_val = 0.5
        y_prob_pos = proba[:, 1]
        y_pred_def = (y_prob_pos >= treshold_val).astype(int)
        logging.info(f"--- Metrics @ threshold={treshold_val} ---\n" +
                     classification_report(y_test, y_pred_def, digits=4))

        thr, rec = find_threshold_for_recall(y_test, y_prob_pos, TARGET_RECALL_1)
        logging.info(f"📐 Selected threshold for recall₁={TARGET_RECALL_1}: {thr:.4f} (actual={rec:.4f})")

        acc, p, r, f1, sup, cm, y_pred_tuned = eval_at_threshold(y_test, y_prob_pos, thr)
        logging.info("--- Tuned Threshold Metrics ---\n" +
                     classification_report(y_test, y_pred_tuned, digits=4))

        # Сохранение метрик для анал.
        joblib.dump(pipe, model_dir / "model.joblib")
        out_df = pd.DataFrame({
            "id": test_df.get("id", pd.Series(range(len(y_test)))),
            "true_label": y_test,
            "proba_pos": y_prob_pos,
            "pred_default": y_pred_def,
            "pred_tuned": y_pred_tuned
        })
        out_df.to_csv(model_dir / "predictions.csv", index=False)

        with open(model_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "classes": {int(k): inv[k] for k in classes},
                "threshold": float(thr),
                "recall@thr": float(rec),
                "mode": "binary"
            }, f, indent=2)
    else:
        # Мультикласс: выбираем класс с max вероятностью (без порогов)
        y_pred = proba.argmax(axis=1)
        logging.info("--- Multiclass Metrics (argmax) ---\n" +
                     classification_report(y_test, y_pred, digits=4))

        joblib.dump(pipe, model_dir / "model.joblib")

        # Опционально: сохраним top-1 и top-2
        top1 = y_pred

        top2_idx = np.argsort(-proba, axis=1)[:, :2]
        top2_prob = np.take_along_axis(proba, top2_idx, axis=1) # вероятность

        out_df = pd.DataFrame({
            "id": test_df.get("id", pd.Series(range(len(y_test)))),
            "true_label": y_test,
            "pred_top1": top1,
            "pred_top1_name": [inv[int(c)] for c in top1],
            "top1_prob": proba[np.arange(len(y_test)), top1],
            "top2_class": top2_idx[:, 1],
            "top2_name": [inv[int(c)] for c in top2_idx[:, 1]],
            "top2_prob": top2_prob[:, 1],
        })
        out_df.to_csv(model_dir / "predictions.csv", index=False)

        with open(model_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "classes": {int(k): inv[k] for k in classes},
                "mode": "multiclass"
            }, f, indent=2)

    elapsed = time.time() - start
    logging.info(f"✅ Saved model and results for '{dataset_prefix}' (⏱️ {elapsed:.2f}s)")


def main():
    '''

    '''
    prefixes = [
        "dohbrw-2020"
    ]
    '''
    prefixes = [
        "csic-2010", "app53-2023", "cw100-2024",
        "dapt-2020", "dohbrw-2020", "iscx-botnet",
        "iscx-tor-2016", "iscx-vpn-2016", "ustc-tfc-2016"
    ]
    '''

    total_start = time.time()
    for prefix in prefixes:
        try:
            process_dataset(prefix)
        except Exception as e:
            logging.error(f"❌ Failed: {prefix} — {e}")
            logging.debug(traceback.format_exc())
    total_time = time.time() - total_start
    logging.info(f"🎯 All datasets processed in {total_time:.2f} seconds.")

if __name__ == "__main__":
    main()
