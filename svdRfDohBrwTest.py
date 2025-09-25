#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate a saved scikit-learn Pipeline (.joblib) on a CSV test file, line by line,
and log per-row prediction vs. label.

Usage (Also got default values here):
  python eval_joblib_model.py \
      --model path/to/model.joblib \
      --test  path/to/test.csv \
      --label-map path/to/label_map.json \
      --out   path/to/predictions.csv \
      [--no-log-every]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ---- Logging ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)

# --- Default (hard-coded) paths ---
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL      = BASE_DIR / "modelFiles" / "dohbrw-2020" / "model.joblib"
DEFAULT_TEST_CSV   = BASE_DIR / "processed"  / "dohbrw-2020_test_prepared.csv"
DEFAULT_LABEL_MAP  = BASE_DIR / "processed"  / "dohbrw-2020_label_map.json"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_OUT_CSV    = DEFAULT_OUTPUT_DIR / "predictions.csv"

TEXT_COL = "text"

import re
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
    if not s:
        return 0.0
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

def ensure_text(df: pd.DataFrame) -> pd.DataFrame:
    txt = df.get(TEXT_COL)
    need_compose = (txt is None)
    if not need_compose:
        empty_ratio = (txt.astype(str).str.len() == 0).mean()
        need_compose = empty_ratio > 0.5
    if need_compose:
        df[TEXT_COL] = df.get("url", "").fillna("").astype(str) + " " + \
                       df.get("body","").fillna("").astype(str)
    return df

def load_label_map(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        lm = json.load(f)  # name -> id
    inv = {v: k for k, v in lm.items()}  # id -> name
    classes = sorted(inv.keys())
    return lm, inv, classes

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=".joblib pipeline path")
    ap.add_argument("--test", type=Path, default=DEFAULT_TEST_CSV, help="test CSV path")
    ap.add_argument("--label-map", type=Path, default=DEFAULT_LABEL_MAP, help="label_map.json path (name->id)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_CSV, help="output predictions CSV")
    ap.add_argument("--no-log-every", action="store_true", help="disable per-row console logging")
    args = ap.parse_args()

    # Prepare output paths
    out_dir = args.out.parent if args.out.suffix else Path(args.out)
    if not args.out.suffix:
        # If --out is a directory, place predictions there
        out_dir = out_dir
        args.out = out_dir / "predictions.csv"
    detailed_csv = out_dir / "detailed_predictions.csv"
    summary_txt  = out_dir / "summary.txt"
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"Loading model: {args.model}")
    pipe = joblib.load(args.model)

    logging.info(f"Loading label map: {args.label_map}")
    lm, inv, classes = load_label_map(args.label_map)
    n_classes = len(classes)
    is_binary = (n_classes == 2)
    logging.info(f"Detected classes: {n_classes} (binary={is_binary})")

    logging.info(f"Reading test CSV: {args.test}")
    test_df = pd.read_csv(args.test)

    # Keep original ids if present
    row_ids = test_df.get("id")
    if row_ids is None:
        row_ids = pd.Series(range(len(test_df)), name="id")

    # Prepare features the same way as during training
    test_df = ensure_text(test_df)
    test_df = add_features(test_df.copy())
    test_df.to_csv("output/detailed_results_test_df.txt", index=False)
    print(test_df)
    # Predict
    logging.info("Predicting...")
    proba = pipe.predict_proba(test_df)

    # Build output tables
    if is_binary:
        y_prob_pos = proba[:, 1]
        y_pred = (y_prob_pos >= 0.5).astype(int)
        base_out = pd.DataFrame({
            "id": row_ids.values,
            "pred_id": y_pred,
            "pred_name": [inv[int(c)] for c in y_pred],
            "proba_neg": proba[:, 0],
            "proba_pos": y_prob_pos,
            "confidence": np.maximum(proba[:, 0], proba[:, 1]),
        })
    else:
        top1 = proba.argmax(axis=1)
        top2_idx = np.argsort(-proba, axis=1)[:, :2]
        top2_prob = np.take_along_axis(proba, top2_idx, axis=1)
        base_out = pd.DataFrame({
            "id": row_ids.values,
            "pred_top1_id": top1,
            "pred_top1_name": [inv[int(c)] for c in top1],
            "pred_top1_prob": proba[np.arange(len(proba)), top1],
            "pred_top2_id": top2_idx[:, 1],
            "pred_top2_name": [inv[int(c)] for c in top2_idx[:, 1]],
            "pred_top2_prob": top2_prob[:, 1],
            "confidence": top2_prob[:, 0],
        })

    # If ground truth labels exist -> enrich and print row logs
    had_labels = "label" in test_df.columns
    if had_labels:
        y_true = test_df["label"].astype(int).values
        if is_binary:
            true_name = [inv[int(c)] for c in y_true]
            correct = (y_true == base_out["pred_id"].values)
            detailed = base_out.assign(true_id=y_true,
                                       true_name=true_name,
                                       correct=correct,
                                       error_type=np.where(correct, "",
                                                          np.where(base_out["pred_id"].values == 1, "FP", "FN")))
        else:
            true_name = [inv[int(c)] for c in y_true]
            correct = (y_true == base_out["pred_top1_id"].values)
            detailed = base_out.assign(true_id=y_true,
                                       true_name=true_name,
                                       correct=correct,
                                       error_type=np.where(correct, "", "MISCLS"))
    else:
        detailed = base_out.copy()

    # Console per-row logs (optional)
    if not args.no_log_every:
        if is_binary:
            for i, row in detailed.iterrows():
                if had_labels:
                    logging.info(f"[id={row['id']}] pred={row['pred_name']} "
                                 f"(pos={row['proba_pos']:.4f}, neg={row['proba_neg']:.4f}) | "
                                 f"true={row['true_name']} | correct={row['correct']}")
                else:
                    logging.info(f"[id={row['id']}] pred={row['pred_name']} "
                                 f"(pos={row['proba_pos']:.4f}, neg={row['proba_neg']:.4f})")
        else:
            for i, row in detailed.iterrows():
                if had_labels:
                    logging.info(f"[id={row['id']}] pred={row['pred_top1_name']} "
                                 f"(p1={row['pred_top1_prob']:.4f}, p2={row['pred_top2_prob']:.4f}) | "
                                 f"true={row['true_name']} | correct={row['correct']}")
                else:
                    logging.info(f"[id={row['id']}] pred={row['pred_top1_name']} "
                                 f"(p1={row['pred_top1_prob']:.4f}, p2={row['pred_top2_prob']:.4f})")

    # Save predictions.csv (compact) and detailed_predictions.csv (per-row with labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if is_binary:
        base_out.to_csv(args.out, index=False)
    else:
        # rename columns to a compact schema for main predictions
        base_preds = base_out.rename(columns={
            "pred_top1_id": "pred_id",
            "pred_top1_name": "pred_name",
            "pred_top1_prob": "pred_prob"
        })[["id", "pred_id", "pred_name", "pred_prob", "confidence"]]
        base_preds.to_csv(args.out, index=False)

    detailed.to_csv(detailed_csv, index=False)
    logging.info(f"Saved predictions to: {args.out}")
    logging.info(f"Saved detailed per-row log to: {detailed_csv}")

    # Summary (if labels)
    if had_labels:
        if is_binary:
            y_pred_labels = detailed["pred_id"].values
        else:
            y_pred_labels = detailed["pred_top1_id"].values
        acc = accuracy_score(detailed["true_id"].values, y_pred_labels)
        cm = confusion_matrix(detailed["true_id"].values, y_pred_labels, labels=sorted(set(inv.keys())))
        report = classification_report(detailed["true_id"].values, y_pred_labels, digits=4)
        # write summary
        with open(summary_txt, "w", encoding="utf-8") as f:
            f.write(f"Accuracy: {acc:.4f}\n\n")
            f.write("Confusion matrix (rows=true, cols=pred):\n")
            np.savetxt(f, cm, fmt="%d")
            f.write("\n\nClassification report:\n")
            f.write(report)
        logging.info(f"Saved summary to: {summary_txt}")
        print("\n=== Summary ===")
        print(f"Accuracy: {acc:.4f}")
        print("\nConfusion matrix (rows=true, cols=pred):")
        print(cm)
        print("\nClassification report:")
        print(report)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.exception(f"Failed: {e}")
        sys.exit(1)
