#!/usr/bin/env python3
"""M4 step 4: the retriever used by C1 (RAG only) and C3 (SFT + RAG).

Reads the index that build_index.py wrote (paths from shared/paths.py).

Frozen choices (plan sections 8 and M4):
  - bge query prefix: YES. bge-small-en-v1.5 is trained to match a short question to a
    longer passage with this instruction in front of the question. Decided 2026-12-04,
    once, before any test question was seen; goes into PREREG.md.
  - No score threshold: always the top 5. (A threshold would make the number of passages
    differ between questions and conditions.) The `threshold` argument is accepted so old
    callers keep working, and is only used if someone passes it on purpose.

Usage:
  from retriever import Retriever
  r = Retriever()
  r.retrieve("What is the tuition fee per credit hour?")            # list of passage texts
  r.retrieve_with_metadata("...")                                   # dicts with url, score, ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared import paths as P  # noqa: E402

TOP_K = 5
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Retriever:
    def __init__(self, config_path: str | None = None, top_k: int | None = None,
                 threshold: float | None = None, embedding_model: str | None = None):
        import faiss
        import torch
        from sentence_transformers import SentenceTransformer

        info = json.loads(P.INDEX_INFO.read_text(encoding="utf-8"))
        model_name = embedding_model or info["embed_model"]
        if model_name != info["embed_model"]:
            raise ValueError(f"index was built with {info['embed_model']}, not {model_name}")
        self.top_k = top_k or TOP_K
        self.threshold = threshold          # None = no threshold (the frozen setting)
        self.query_prefix = info.get("query_prefix", QUERY_PREFIX)
        self.model = SentenceTransformer(model_name, device="cuda" if torch.cuda.is_available() else "cpu")
        self.index = faiss.read_index(str(P.INDEX_FAISS))
        with P.INDEX_META.open(encoding="utf-8") as f:
            self.meta = [json.loads(l) for l in f if l.strip()]
        assert self.index.ntotal == len(self.meta), "index and metadata are out of step; rebuild"

    def retrieve_with_metadata(self, query: str, k: int | None = None,
                               threshold: float | None = None) -> list[dict]:
        k = k or self.top_k
        thresh = threshold if threshold is not None else self.threshold
        q = self.model.encode([self.query_prefix + query], normalize_embeddings=True,
                              convert_to_numpy=True).astype("float32")
        scores, idx = self.index.search(q, k)
        hits = []
        for rank, (score, i) in enumerate(zip(scores[0], idx[0]), start=1):
            if i == -1 or (thresh is not None and score < thresh):
                continue
            hits.append({**self.meta[i], "score": float(score), "rank": rank})
        return hits

    def retrieve(self, query: str, k: int | None = None, threshold: float | None = None) -> list[str]:
        return [h["text"] for h in self.retrieve_with_metadata(query, k=k, threshold=threshold)]


def evaluate_retrieval_quality(retriever: Retriever, queries: list[dict], k_values=(1, 3, 5, 10)) -> dict:
    """Recall@k and MRR. Each query: {"question", and "evidence" (a quote that must appear in a
    passage) and/or "source_url"}. Evidence is matched after squeezing spaces and case."""
    norm = lambda s: " ".join(s.lower().split())  # noqa: E731
    res = {f"Recall@{k}": 0.0 for k in k_values}
    rr = []
    for q in queries:
        hits = retriever.retrieve_with_metadata(q["question"], k=max(k_values))
        found = None
        for h in hits:
            ok_ev = q.get("evidence") and norm(q["evidence"]) in norm(h["text"])
            ok_url = q.get("source_url") and q["source_url"].strip() == (h.get("url") or "")
            if ok_ev or (ok_url and not q.get("evidence")):
                found = h["rank"]
                break
        rr.append(1.0 / found if found else 0.0)
        for k in k_values:
            res[f"Recall@{k}"] += 1.0 if found and found <= k else 0.0
    n = max(len(queries), 1)
    for k in k_values:
        res[f"Recall@{k}"] /= n
    res["MRR"] = sum(rr) / n
    return res


if __name__ == "__main__":
    r = Retriever()
    for h in r.retrieve_with_metadata(" ".join(sys.argv[1:]) or "What is the tuition fee per credit hour?"):
        print(f"{h['rank']}. {h['score']:.3f} [{h['kind']}] {h.get('url')}\n   {h['text'][:300]!r}\n")
