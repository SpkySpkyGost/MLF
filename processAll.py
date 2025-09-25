#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import re
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# === Setup ===
DATASET_DIR = Path("dataset")
OUTPUT_DIR = Path("processed")
OUTPUT_SUFFIX = "_prepared.csv"

# === Regex patterns ===
HTTP_REGEX = re.compile(r'({.*?})', re.DOTALL)
PACKET_REGEX = re.compile(r"<packet>:\s*(.*)", re.IGNORECASE)

def clean_instruction(text):
    """Extract relevant text from instruction field."""
    if "<packet>" in text:
        match = PACKET_REGEX.search(text)
        return match.group(1).strip() if match else text
    elif text.strip().startswith("{"):
        match = HTTP_REGEX.search(text)
        return match.group(1).strip() if match else text
    return text.strip()

def process_pair(train_file: Path, test_file: Path, label_file: Path):
    dataset_prefix = train_file.name.replace("_detection_packet_train.json", "")
    print(f"\n🔍 Processing: {dataset_prefix}")

    # === Load data (line-by-line JSON format) ===
    with open(train_file, "r", encoding="utf-8") as f:
        train_data = [json.loads(line) for line in f if line.strip()]
    with open(test_file, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f if line.strip()]

    # === Extract train/test examples ===
    def extract_df(json_data):
        records = []
        for entry in json_data:
            text = clean_instruction(entry.get("instruction", ""))
            label = entry.get("output", "")
            records.append({"text": text, "label": label})
        return pd.DataFrame(records)

    df_train = extract_df(train_data)
    df_test = extract_df(test_data)

    # === Label encoding ===
    all_labels = list(df_train["label"].unique()) + list(df_test["label"].unique())
    label_encoder = LabelEncoder()
    label_encoder.fit(all_labels)

    df_train["label"] = label_encoder.transform(df_train["label"])
    df_test["label"] = label_encoder.transform(df_test["label"])

    # === Save files ===
    train_out = OUTPUT_DIR / f"{dataset_prefix}_train{OUTPUT_SUFFIX}"
    test_out  = OUTPUT_DIR / f"{dataset_prefix}_test{OUTPUT_SUFFIX}"
    label_map_path = OUTPUT_DIR / f"{dataset_prefix}_label_map.json"

    df_train.to_csv(train_out, index=False)
    df_test.to_csv(test_out, index=False)

    label_map = {cls: int(label_encoder.transform([cls])[0]) for cls in label_encoder.classes_}
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)

    print(f"✅ Saved: {train_out.name}, {test_out.name}, {label_map_path.name}")

# === Find dataset file triplets ===
train_files = sorted(DATASET_DIR.glob("*_detection_packet_train.json"))

for train_file in train_files:
    prefix = train_file.name.replace("_detection_packet_train.json", "")
    test_file = DATASET_DIR / f"{prefix}_detection_packet_test.json"
    label_file = DATASET_DIR / f"{prefix}_label.json"

    if test_file.exists() and label_file.exists():
        process_pair(train_file, test_file, label_file)
    else:
        print(f"⚠️ Missing test/label file for {prefix}, skipping...")
