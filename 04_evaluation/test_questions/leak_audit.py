"""Leak check: is any test question (nearly) a copy of a training-card question?

REPORT ONLY. The three adapters were trained (Dec 5-6) on train_preaudit.jsonl before the test sets
were final, so removing training cards now would mean retraining every model. This script measures
the overlap so the paper can state it; an author decides what to do if near-copies are found.

For each test question: the most similar training question, by
  - cosine similarity of bge-small-en-v1.5 embeddings (the retriever's embedder), and
  - word overlap (Jaccard over lowercased word sets).
Flagged: cosine >= 0.92, or Jaccard >= 0.8. Every flagged pair is listed for a human to judge.
(The facts themselves are SUPPOSED to overlap: the adapters learned the website's facts. A leak is
the same question wording, not the same fact.)

Run:  .venv/bin/python 04_evaluation/test_questions/leak_audit.py
Out:  04_evaluation/test_questions/leak_audit.json  (gitignored: repeats test questions)
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "04_evaluation" / "test_questions" / "test_set.jsonl"
TRAIN = ROOT / "02_dataset" / "processed" / "train_preaudit.jsonl"
OUT = ROOT / "04_evaluation" / "test_questions" / "leak_audit.json"
COS_FLAG, JAC_FLAG = 0.92, 0.8


def read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main() -> None:
    from sentence_transformers import SentenceTransformer
    test, train = read(TEST), read(TRAIN)
    tq = [t["question"] for t in test]
    cq = [c["question"] for c in train]
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
    te = model.encode(tq, normalize_embeddings=True, batch_size=128, convert_to_numpy=True)
    ce = model.encode(cq, normalize_embeddings=True, batch_size=256, convert_to_numpy=True)
    sims = te @ ce.T
    cw = [words(q) for q in cq]
    rows = []
    for i, t in enumerate(test):
        j = int(sims[i].argmax())
        tw = words(t["question"])
        jac = [len(tw & w) / max(len(tw | w), 1) for w in cw]
        k = int(np.argmax(jac))
        rows.append({"id": t["id"], "kind": t["kind"], "question": t["question"],
                     "cos_max": round(float(sims[i, j]), 4), "cos_train_q": cq[j],
                     "cos_train_answer": train[j]["answer"],
                     "jaccard_max": round(jac[k], 4), "jaccard_train_q": cq[k],
                     "flagged": bool(sims[i, j] >= COS_FLAG or jac[k] >= JAC_FLAG)})
    cos = np.array([r["cos_max"] for r in rows])
    summary = {
        "test_sha256": hashlib.sha256(TEST.read_bytes()).hexdigest(),
        "train_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
        "n_test": len(test), "n_train_questions": len(cq),
        "cos_max_quantiles": {q: round(float(np.quantile(cos, q)), 4) for q in (0.5, 0.9, 0.99, 1.0)},
        "n_cos_ge_0.92": int((cos >= COS_FLAG).sum()),
        "n_jaccard_ge_0.8": sum(r["jaccard_max"] >= JAC_FLAG for r in rows),
        "n_exact_same_question": sum(r["question"].strip().lower() in {q.strip().lower() for q in cq} for r in rows),
        "n_flagged": sum(r["flagged"] for r in rows),
    }
    OUT.write_text(json.dumps({"summary": summary, "flagged": [r for r in rows if r["flagged"]],
                               "all": rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for r in sorted([r for r in rows if r["flagged"]], key=lambda r: -r["cos_max"]):
        print(f"\n{r['id']} [{r['kind']}] cos {r['cos_max']} jac {r['jaccard_max']}\n  TEST : {r['question'][:120]!r}"
              f"\n  TRAIN: {r['cos_train_q'][:120]!r} -> {r['cos_train_answer'][:60]!r}")


if __name__ == "__main__":
    main()
