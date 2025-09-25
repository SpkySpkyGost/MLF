#!/usr/bin/env python3
# build_indexBERT.py

import json, re
from pathlib import Path
from typing import List, Iterable, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
from pdfminer.high_level import extract_text
from sentence_transformers import SentenceTransformer
import faiss
import nltk

# ============= Paths & Config (portable) =============
BASE_DIR     = Path(__file__).resolve().parent
PDF_DIR      = BASE_DIR / "index"/ "bert" / "pdfs"          # <- your PDFs here
INDEX_DIR    = BASE_DIR / "index" / "bert"         # <- outputs go here
INDEX_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME   = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_WORDS  = 500
CHUNK_OVERLAP= 50
NORMALIZE_EMB= True

METADATA_CSV = INDEX_DIR / "chunks.csv"
FAISS_INDEX  = INDEX_DIR / "faiss.index"
CFG_JSON     = INDEX_DIR / "config.json"

# Ensure NLTK tokenizer is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    try:
        nltk.download("punkt", quiet=True)
        # some installs need this extra table
        nltk.download("punkt_tab", quiet=True)
    except Exception:
        pass  # if offline, assume already present or user will install

# ================= Helpers =================
def read_pdf_text(path: Path) -> str:
    try:
        return extract_text(str(path)) or ""
    except Exception as e:
        print(f"[WARN] Failed to read {path}: {e}")
        return ""

def clean_text(txt: str) -> str:
    txt = txt.replace("\x00", " ")
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{2,}", "\n\n", txt)
    return txt.strip()

def sentence_split(text: str) -> List[str]:
    return nltk.sent_tokenize(text)

def words(s: str): return s.split()

def chunk_sentences(sents: List[str], chunk_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP) -> List[str]:
    chunks, buf, wcount = [], [], 0
    for sent in sents:
        sw = words(sent)
        if wcount + len(sw) <= chunk_words:
            buf.append(sent); wcount += len(sw)
        else:
            if buf:
                chunks.append(" ".join(buf).strip())
            if overlap > 0 and chunks:
                tail = words(chunks[-1])[-overlap:]
                buf = [" ".join(tail), sent]
                wcount = len(tail) + len(sw)
            else:
                buf = [sent]; wcount = len(sw)
    if buf:
        chunks.append(" ".join(buf).strip())
    return [c.replace("\n", " ").strip() for c in chunks if c.strip()]

def iter_pdf_chunks(pdf_dir: Path) -> Iterable[Tuple[str, int, str]]:
    # Unique, case-insensitive *.pdf discovery (works on any OS)
    pdfs = sorted({p.resolve() for p in pdf_dir.rglob("*") if p.suffix.lower() == ".pdf"})
    if not pdfs:
        print(f"[INFO] No PDFs found in: {pdf_dir}")
    for pdf in pdfs:
        raw = read_pdf_text(pdf)
        text = clean_text(raw)
        if not text:
            continue
        sents = sentence_split(text)
        for i, ch in enumerate(chunk_sentences(sents)):
            yield (str(pdf), i, ch)


# ================= Build index =================
def main():
    print(f"[INFO] PDFs folder    : {PDF_DIR}")
    print(f"[INFO] Index output   : {INDEX_DIR}")

    print(f"[INFO] Loading model  : {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    dim = model.get_sentence_embedding_dimension()
    print(f"[INFO] Embedding dim  : {dim}")

    rows, texts = [], []
    print(f"[INFO] Scanning PDFs…")
    for src, idx, chunk in tqdm(list(iter_pdf_chunks(PDF_DIR)), desc="Chunking"):
        rows.append({"source": src, "chunk_id": idx, "text": chunk})
        texts.append(chunk)

    if not rows:
        print("[WARN] No text chunks found. Check that your PDFs are in 'bert/pdfs/'.")
        return

    print("[INFO] Embedding chunks…")
    embs = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=NORMALIZE_EMB,
    )

    index = faiss.IndexFlatIP(dim)  # cosine if embeddings are normalized
    index.add(embs)

    print(f"[INFO] Saving FAISS   -> {FAISS_INDEX}")
    faiss.write_index(index, str(FAISS_INDEX))

    df = pd.DataFrame(rows)
    df.to_csv(METADATA_CSV, index=False)
    CFG_JSON.write_text(json.dumps({
        "model_name": MODEL_NAME,
        "normalize": NORMALIZE_EMB,
        "dim": dim,
        "chunk_words": CHUNK_WORDS,
        "chunk_overlap": CHUNK_OVERLAP
    }, indent=2), encoding="utf-8")

    print(f"[OK] Saved {len(df)} chunks from {df['source'].nunique()} PDFs.")
    print(f"[OK] Metadata -> {METADATA_CSV}")
    print(f"[OK] Config   -> {CFG_JSON}")

if __name__ == "__main__":
    main()
