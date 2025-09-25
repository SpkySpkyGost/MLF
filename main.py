#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json, re, time, logging, traceback, argparse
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
from sklearn.model_selection import train_test_split

# === Logging Setup ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)

# === Config ===
RANDOM_STATE = 42
N_COMPONENTS = 256
NGRAM_RANGE = (3, 5)
TFIDF_KW = dict(analyzer="char", ngram_range=NGRAM_RANGE, min_df=2, max_df=0.995)

TARGET_RECALL_1 = 0.90
CLASS_WEIGHT_1  = 4
N_ESTIMATORS    = 50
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

def train_with_internal_split(
    dataset_prefix: str,
    data_dir: Path,
    label_map_path: Path,
    test_size: float = 0.2,
    random_state: int = 42
):
    start = time.time()
    logging.info(f"🔧 Dataset: {dataset_prefix} | split: {int((1-test_size)*100)}/{int(test_size*100)}")

    train_csv = data_dir / f"{dataset_prefix}_train_prepared.csv"
    model_dir = Path("modelFiles") / dataset_prefix
    model_dir.mkdir(parents=True, exist_ok=True)

    # режим по label-map
    _, inv, classes = load_label_map(label_map_path)
    n_classes = len(classes)
    is_binary = (n_classes == 2)
    logging.info(f"🎯 Detected classes: {n_classes} (binary={is_binary})")

    logging.info(f"📥 Reading: {train_csv}")
    full_df = pd.read_csv(train_csv)

    # если нет TEXT_COL — склеим url/body
    if TEXT_COL not in full_df.columns:
        full_df[TEXT_COL] = full_df.get("url","").fillna("").astype(str) + " " + \
                            full_df.get("body","").fillna("").astype(str)

    full_df = add_features(full_df.copy())

    if "label" not in full_df.columns:
        raise ValueError("Column 'label' not found in the dataset.")

    y_full = full_df["label"].astype(int).values

    # стратифицированный сплит
    tr_df, val_df, y_tr, y_val = train_test_split(
        full_df, y_full,
        test_size=test_size,
        random_state=random_state,
        stratify=y_full
    )

    logging.info(f"Split sizes -> train: {len(tr_df)} | val: {len(val_df)}")

    pipe = build_pipeline()

    logging.info("🚀 Fitting pipeline...")
    pipe.fit(tr_df, y_tr)

    logging.info("🧪 Evaluating on VAL...")
    proba = pipe.predict_proba(val_df)

    if is_binary:
        y_prob_pos = proba[:, 1]
        y_pred_def = (y_prob_pos >= 0.5).astype(int)

        logging.info("--- Metrics @ threshold=0.50 ---\n" +
                     classification_report(y_val, y_pred_def, digits=4))

        thr, rec = find_threshold_for_recall(y_val, y_prob_pos, TARGET_RECALL_1)
        logging.info(f"📐 Selected threshold for recall₁={TARGET_RECALL_1}: {thr:.4f} (actual={rec:.4f})")

        acc, p, r, f1, sup, cm, y_pred_tuned = eval_at_threshold(y_val, y_prob_pos, thr)
        logging.info("--- Tuned Threshold Metrics ---\n" +
                     classification_report(y_val, y_pred_tuned, digits=4))
        logging.info(f"Confusion matrix @ tuned thr:\n{cm}")

        # сохранение
        joblib.dump(pipe, model_dir / "model.joblib")
        pd.DataFrame({
            "id": val_df.get("id", pd.Series(range(len(y_val)))),
            "true_label": y_val,
            "proba_pos": y_prob_pos,
            "pred_default": y_pred_def,
            "pred_tuned": y_pred_tuned
        }).to_csv(model_dir / "val_predictions.csv", index=False)

        with open(model_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "classes": {int(k): inv[k] for k in classes},
                "threshold": float(thr),
                "recall@thr": float(rec),
                "mode": "binary",
                "split": {"train": len(tr_df), "val": len(val_df)}
            }, f, indent=2)

    else:
        y_pred = proba.argmax(axis=1)
        logging.info("--- Multiclass Metrics (argmax) ---\n" +
                     classification_report(y_val, y_pred, digits=4))

        joblib.dump(pipe, model_dir / "model.joblib")

        top1 = y_pred
        top2_idx = np.argsort(-proba, axis=1)[:, :2]
        top2_prob = np.take_along_axis(proba, top2_idx, axis=1)

        pd.DataFrame({
            "id": val_df.get("id", pd.Series(range(len(y_val)))),
            "true_label": y_val,
            "pred_top1": top1,
            "pred_top1_name": [inv[int(c)] for c in top1],
            "top1_prob": proba[np.arange(len(y_val)), top1],
            "top2_class": top2_idx[:, 1],
            "top2_name": [inv[int(c)] for c in top2_idx[:, 1]],
            "top2_prob": top2_prob[:, 1],
        }).to_csv(model_dir / "val_predictions.csv", index=False)

        with open(model_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "classes": {int(k): inv[k] for k in classes},
                "mode": "multiclass",
                "split": {"train": len(tr_df), "val": len(val_df)}
            }, f, indent=2)

    elapsed = time.time() - start
    logging.info(f"✅ Trained with internal 80/20 split for '{dataset_prefix}' (⏱️ {elapsed:.2f}s)")

def parse_args():
    p = argparse.ArgumentParser(description="Train using ONLY train CSV with internal 80/20 split.")
    p.add_argument("--dataset", type=str, default="dohbrw-2020",
                   help="Dataset prefix (expects <prefix>_train_prepared.csv in --data-dir).")
    p.add_argument("--data-dir", type=Path, default=Path("processed"),
                   help="Directory containing <dataset>_train_prepared.csv")
    p.add_argument("--label-map", type=Path, default=None,
                   help="Path to <dataset>_label_map.json (default derives from --data-dir)")
    p.add_argument("--test-size", type=float, default=0.2,
                   help="Validation size fraction (default 0.2)")
    p.add_argument("--random-state", type=int, default=RANDOM_STATE,
                   help="Random state for the split and model")
    return p.parse_args()

def main():
    args = parse_args()
    label_map_path = args.label_map or (args.data_dir / f"{args.dataset}_label_map.json")
    try:
        train_with_internal_split(
            dataset_prefix=args.dataset,
            data_dir=args.data_dir,
            label_map_path=label_map_path,
            test_size=args.test_size,
            random_state=args.random_state
        )
    except Exception as e:
        logging.error(f"❌ Failed: {args.dataset} — {e}")
        logging.debug(traceback.format_exc())

if __name__ == "__main__":
    main()