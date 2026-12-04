#!/usr/bin/env python3
"""M4 step 3: build the search index used by the RAG conditions (C1 and C3).

Input : 02_dataset/cleaned/docs.jsonl   (clean.py; official text and Wikipedia only)
        02_dataset/tables/rows.jsonl    (read_tables.py; rows two readers agreed on)
Output: shared.paths.INDEX_FAISS, INDEX_META, INDEX_INFO

Rules (plan M4 and section 8):
  - Chunks of at most CHUNK_TOKENS bge tokens, overlap CHUNK_OVERLAP, cut at line breaks;
    a single line longer than a chunk is cut by tokens. Each chunk starts with
    "[<document title> | <year>]" so a passage carries its source.
  - Scanned documents: their OCR'd markdown tables are left out of the text, because the
    agreed table rows replace them (plan M4 step 2). Digital PDFs and web pages keep their
    text; their table rows are added as extra chunks.
  - Table rows are grouped per table, one row per line, up to CHUNK_TOKENS.
  - Never AI-rewritten text. (Scan rows are Qwen's transcription, kept only where it agrees
    with OCR cell by cell; they are not rewritten prose.)
  - bge query prefix: YES (decided 2026-12-04, see retriever.py). Passages get no prefix.

Run: .venv/bin/python 03_experiments/c1_rag_only/build_index.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared import paths as P  # noqa: E402

CHUNK_TOKENS = 500      # bge-small reads at most 512 tokens, minus [CLS]/[SEP] and a margin
CHUNK_OVERLAP = 64
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class Chunker:
    def __init__(self, tokenizer):
        self.tok = tokenizer

    def n(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def split_long(self, line: str, budget: int) -> list[str]:
        ids = self.tok.encode(line, add_special_tokens=False)
        out, step = [], max(budget - CHUNK_OVERLAP, 32)
        for s in range(0, len(ids), step):
            out.append(self.tok.decode(ids[s:s + budget]))
            if s + budget >= len(ids):
                break
        return out

    def chunks(self, head: str, text: str) -> list[str]:
        """Pack whole lines into chunks of <= CHUNK_TOKENS (head included), with line overlap."""
        budget = CHUNK_TOKENS - self.n(head) - 1
        lines = []
        for ln in text.splitlines():
            if not ln.strip():
                lines.append(("", 0))
                continue
            k = self.n(ln)
            if k > budget:
                # decoding and re-encoding can add a few tokens, so cut with a margin
                lines += [(piece, self.n(piece)) for piece in self.split_long(ln, budget - 24)]
            else:
                lines.append((ln, k))
        out, cur, cur_n, fresh = [], [], 0, False   # fresh: cur has lines not yet in a chunk
        for ln, k in lines:
            if cur and fresh and cur_n + k + 1 > budget:
                out.append(cur)
                # carry the last lines forward as overlap, unless that would overflow
                keep, kept_n = [], 0
                for prev, pk in reversed(cur):
                    if kept_n + pk + 1 > CHUNK_OVERLAP:
                        break
                    keep.insert(0, (prev, pk))
                    kept_n += pk + 1
                if kept_n + k + 1 > budget:
                    keep, kept_n = [], 0
                cur, cur_n, fresh = keep, kept_n, False
            cur.append((ln, k))
            cur_n += k + 1
            fresh = fresh or bool(ln.strip())
        if cur and fresh:
            out.append(cur)
        texts = []
        for c in out:
            body = re.sub(r"\n{3,}", "\n\n", "\n".join(ln for ln, _ in c)).strip()
            if body:
                texts.append(f"{head}\n{body}")
        return texts


def head_of(title: str, year) -> str:
    return f"[{title or 'PIEAS document'}{f' | {year}' if year else ''}]"


def main() -> None:
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    docs = read_jsonl(P.CLEANED_DOCS)
    rows = read_jsonl(P.TABLE_ROWS) if P.TABLE_ROWS.exists() else []
    model = SentenceTransformer(P.EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
    ch = Chunker(model.tokenizer)

    chunks, meta = [], []
    scan_with_rows = {r["doc_id"] for r in rows if r["source_kind"] == "scan"}
    dropped_table_lines = 0
    for d in docs:
        text = d["text"]
        if d.get("method") in ("pdf_ocr", "image_ocr"):
            kept = [ln for ln in text.splitlines() if not ln.lstrip().startswith("|")]
            dropped_table_lines += len(text.splitlines()) - len(kept)
            text = "\n".join(kept)
            if d["id"] in scan_with_rows:
                text += "\n(Tables on this page are given as separate verified table rows.)"
        for i, c in enumerate(ch.chunks(head_of(d.get("title"), d.get("doc_year")), text)):
            chunks.append(c)
            meta.append({"chunk_id": f"{d['id']}:c{i}", "doc_id": d["id"], "kind": "text",
                         "url": d.get("url"), "title": d.get("title"), "doc_year": d.get("doc_year"),
                         "method": d.get("method"), "text": c})

    by_table = defaultdict(list)
    for r in rows:
        tkey = r["row_id"].rsplit(":r", 1)[0]
        by_table[tkey].append(r)
    titles = {d["id"]: d for d in docs}
    for tkey, trs in by_table.items():
        d = titles.get(trs[0]["doc_id"], {})
        head = head_of(d.get("title"), d.get("doc_year")) + " table rows"
        body = "\n".join(r["text"] for r in trs)
        for i, c in enumerate(ch.chunks(head, body)):
            chunks.append(c)
            meta.append({"chunk_id": f"{tkey}:c{i}", "doc_id": trs[0]["doc_id"], "kind": "table",
                         "url": trs[0].get("url"), "title": d.get("title"), "doc_year": d.get("doc_year"),
                         "source_kind": trs[0]["source_kind"], "readers": trs[0]["readers"], "text": c})

    print(f"embedding {len(chunks)} chunks ({Counter(m['kind'] for m in meta)}) with {P.EMBED_MODEL}")
    emb = model.encode(chunks, batch_size=64, show_progress_bar=False, normalize_embeddings=True,
                       convert_to_numpy=True).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])   # inner product of unit vectors = cosine similarity
    index.add(emb)

    P.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(P.INDEX_FAISS))
    with P.INDEX_META.open("w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    toks = [ch.n(c) for c in chunks]
    src_hash = hashlib.sha256(P.CLEANED_DOCS.read_bytes()
                              + (P.TABLE_ROWS.read_bytes() if P.TABLE_ROWS.exists() else b"")).hexdigest()
    info = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "embed_model": P.EMBED_MODEL, "query_prefix": QUERY_PREFIX, "passage_prefix": "",
            "chunk_tokens_max": CHUNK_TOKENS, "chunk_overlap_tokens": CHUNK_OVERLAP,
            "chunks": len(chunks), "chunks_by_kind": dict(Counter(m["kind"] for m in meta)),
            "docs": len(docs), "table_rows": len(rows), "ocr_table_lines_replaced": dropped_table_lines,
            "tokens_per_chunk": {"mean": round(sum(toks) / len(toks), 1), "max": max(toks)},
            "inputs_sha256": src_hash, "seconds": round(time.time() - t0, 1)}
    P.INDEX_INFO.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
