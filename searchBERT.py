#!/usr/bin/env python3
# searchBERT.py
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss

# --- Paths (portable) ---
BASE_DIR    = Path(__file__).resolve().parent
INDEX_DIR   = BASE_DIR / "index" / "bert"       # <== matches build_indexBERT.py
METADATA_CSV= INDEX_DIR / "chunks.csv"
FAISS_INDEX = INDEX_DIR / "faiss.index"
CFG_JSON    = INDEX_DIR / "config.json"

TOP_K = 5

def _assert_paths():
    missing = [p for p in [FAISS_INDEX, METADATA_CSV, CFG_JSON] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Expected index artifacts not found:\n  " +
            "\n  ".join(str(p) for p in missing) +
            f"\n\nMake sure you ran build_index.py and that outputs are in: {INDEX_DIR}"
        )

def load_index():
    _assert_paths()
    cfg = json.loads(CFG_JSON.read_text(encoding="utf-8"))
    model = SentenceTransformer(cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"))
    index = faiss.read_index(str(FAISS_INDEX))
    df = pd.read_csv(METADATA_CSV)
    return model, index, df, cfg

def search(query: str, top_k=TOP_K):
    model, index, df, cfg = load_index()
    normalize = bool(cfg.get("normalize", True))
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=normalize)
    D, I = index.search(q_emb, top_k)  # inner product ~ cosine if normalized

    hits = []
    seen = set()
    for score, idx in zip(D[0], I[0]):
        idx = int(idx)
        if idx in seen:
            continue
        seen.add(idx)
        row = df.iloc[idx]
        hits.append({
            "score": float(score),
            "source": row["source"],
            "chunk_id": int(row["chunk_id"]),
            "text": row["text"],
        })

    return hits

if __name__ == "__main__":
    import sys
    print("Using paths:\n ", FAISS_INDEX, "\n ", METADATA_CSV, "\n ", CFG_JSON, "\n")
    if len(sys.argv) < 2:
        print('Usage: python searchBERT.py "your question about the docs"')
        raise SystemExit(1)
    query = " ".join(sys.argv[1:])
    results = search(query, top_k=TOP_K)
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] score={r['score']:.4f}")
        print(f"source: {r['source']} (chunk {r['chunk_id']})")
        print(r["text"])
