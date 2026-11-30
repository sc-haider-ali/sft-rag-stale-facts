#!/usr/bin/env python3
"""
retriever.py
Wrapper around FAISS index built by build_index.py. Imported by
c1_rag_only/inference.py and c3_sft_rag/inference.py.
Includes evaluation capabilities for computing Recall@k and MRR.
"""
from pathlib import Path
import json
import yaml
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
CFG_PATH = HERE / "config_rag.yaml"
CFG = yaml.safe_load(CFG_PATH.read_text())


def _resolve_path(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (HERE / p).resolve()


class Retriever:
    def __init__(self, config_path: str = None, top_k: int = None, threshold: float = None, embedding_model: str = None):
        cfg_file = Path(config_path) if config_path else CFG_PATH
        cfg = yaml.safe_load(cfg_file.read_text())
        
        self.top_k = top_k if top_k is not None else cfg["top_k"]
        self.threshold = threshold if threshold is not None else cfg["similarity_threshold"]
        model_name = embedding_model or cfg["embedding_model"]
        
        index_path = _resolve_path(cfg["index_path"])
        meta_path = _resolve_path(cfg["metadata_path"])
        
        self.model = SentenceTransformer(model_name)
        self.index = faiss.read_index(str(index_path))
        self.meta = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def retrieve(self, query: str, k: int = None, threshold: float = None) -> list[str]:
        """Returns up to k chunk texts above the similarity threshold, best first."""
        hits = self.retrieve_with_metadata(query, k=k, threshold=threshold)
        return [h["text"] for h in hits]

    def retrieve_with_metadata(self, query: str, k: int = None, threshold: float = None) -> list[dict]:
        """Returns metadata objects + similarity scores for top matches."""
        k = k or self.top_k
        thresh = threshold if threshold is not None else self.threshold
        q_emb = self.model.encode([query], normalize_embeddings=True)
        scores, idx = self.index.search(np.asarray(q_emb, dtype="float32"), k)
        
        hits = []
        for score, i in zip(scores[0], idx[0]):
            if i == -1 or score < thresh:
                continue
            item = dict(self.meta[i])
            item["score"] = float(score)
            hits.append(item)
        return hits


def evaluate_retrieval_quality(retriever: Retriever, test_queries: list[dict], k_values=(1, 3, 5, 10)) -> dict:
    """
    Evaluates Recall@k and Mean Reciprocal Rank (MRR) over a test query suite.
    Each test query item is expected to have:
      {"question": str, "expected_source_url": str (optional), "keywords": list[str] (optional)}
    """
    results = {f"Recall@{k}": 0.0 for k in k_values}
    results["MRR"] = 0.0
    total = len(test_queries)
    if total == 0:
        return results

    reciprocal_ranks = []
    
    for item in test_queries:
        query = item["question"]
        expected_url = item.get("source_url") or item.get("expected_source_url", "")
        keywords = item.get("keywords", [])
        
        max_k = max(k_values)
        hits = retriever.retrieve_with_metadata(query, k=max_k, threshold=0.0)
        
        found_rank = None
        for rank, hit in enumerate(hits, start=1):
            is_match = False
            if expected_url and expected_url.strip() in hit.get("url", ""):
                is_match = True
            elif keywords and any(kw.lower() in hit.get("text", "").lower() for kw in keywords):
                is_match = True
                
            if is_match:
                found_rank = rank
                break
                
        if found_rank is not None:
            reciprocal_ranks.append(1.0 / found_rank)
            for k in k_values:
                if found_rank <= k:
                    results[f"Recall@{k}"] += 1.0
        else:
            reciprocal_ranks.append(0.0)

    for k in k_values:
        results[f"Recall@{k}"] /= total
    results["MRR"] = float(np.mean(reciprocal_ranks))
    return results


if __name__ == "__main__":
    try:
        r = Retriever()
        for chunk in r.retrieve("What is the hostel fee per semester?"):
            print("-", chunk[:120], "...")
    except Exception as e:
        print(f"Retriever initialization check: {e} (Index file will be present after build_index.py)")
