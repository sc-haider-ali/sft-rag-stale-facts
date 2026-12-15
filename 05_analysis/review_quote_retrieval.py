"""The retrieval split of Figure 3 with the quote cut (companion to entry 36b, docs/deviations.md).

Run:  .venv/bin/python 05_analysis/review_quote_retrieval.py   -> 05_analysis/review_quote_retrieval.json
"""
import json
from pathlib import Path

import numpy as np

from multiple_comparisons import test
from paper_numbers import EVIDENCE_SEEDS, MODELS, RUNS, item_scores
from review_judged import avg, rev

found = {r["id"]: r["hit"] or r["fact_elsewhere"] for r in json.load(open(RUNS / "retrieval_misses.json"))}
out, rng = {}, np.random.default_rng(2041)
for judge in ["mean", "oss"]:
    for m in MODELS:
        rag = item_scores("main", m, "C1", judge)
        for name, s in [("evidence", avg([item_scores(t, m, "C3", judge) for t in EVIDENCE_SEEDS[m]])),
                        ("evidence, quote cut", avg([rev("strip_" + t, m, "C3", judge) for t in EVIDENCE_SEEDS[m]]))]:
            for part, want in [("fact retrieved", True), ("fact missing", False)]:
                d = test([s[i] - rag[i] for i, v in found.items() if v == want and i in s and i in rag], rng)
                out[f"{judge} | {m} | {name} - RAG | {part}"] = d
                print(judge, m, name, part, {k: d[k] for k in ["diff", "lo", "hi"]})
(Path(__file__).parent / "review_quote_retrieval.json").write_text(json.dumps(out, indent=1) + "\n")
