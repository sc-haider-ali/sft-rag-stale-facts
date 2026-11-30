#!/usr/bin/env python3
"""
build_index.py
Embeds the same source text used for training-data synthesis
(02_dataset/extracted/pages.jsonl + reddit.jsonl) with bge-small-en-v1.5 and
builds a FAISS index for the RAG condition (C1) and hybrid condition (C3).
Run once; re-run only if the source corpus changes.

NOT executed/tested in this environment (needs sentence-transformers model
download) — standard sentence-transformers + faiss pattern, smoke-test first.
"""
import json
from pathlib import Path
import yaml
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
EXTRACT_DIR = HERE.parents[1] / "02_dataset" / "extracted"
CFG = yaml.safe_load((HERE / "config_rag.yaml").read_text())


def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def chunk(text, size, overlap):
    text = " ".join(text.split())
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        out.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return out


def main():
    records = load_jsonl(EXTRACT_DIR / "pages.jsonl") + load_jsonl(EXTRACT_DIR / "reddit.jsonl")
    if not records:
        raise SystemExit("No extracted text found — run 01_data_collection's extract/reddit modes first.")

    chunks, meta = [], []
    for rec in records:
        for c in chunk(rec["text"], CFG["chunk_size"], CFG["chunk_overlap"]):
            chunks.append(c)
            meta.append({"url": rec["url"], "text": c})

    print(f"Embedding {len(chunks)} chunks with {CFG['embedding_model']}...")
    model = SentenceTransformer(CFG["embedding_model"])
    embeddings = model.encode(chunks, show_progress_bar=True, normalize_embeddings=True)

    index = faiss.IndexFlatIP(embeddings.shape[1])  # inner product on normalized vectors = cosine sim
    index.add(np.asarray(embeddings, dtype="float32"))

    Path(CFG["index_path"]).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, CFG["index_path"])
    with open(CFG["metadata_path"], "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print(f"Wrote {CFG['index_path']} ({index.ntotal} vectors) and {CFG['metadata_path']}")


if __name__ == "__main__":
    main()
