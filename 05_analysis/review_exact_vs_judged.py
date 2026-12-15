"""Judged gain of FT+RAG with evidence cards over RAG on the question sets of the exact match check.

Descriptive companion to entry 36a (docs/deviations.md): shows whether the two measures differ on the same questions.
Run:  .venv/bin/python 05_analysis/review_exact_vs_judged.py   -> 05_analysis/review_exact_vs_judged.json
"""
import json
import statistics as st
from pathlib import Path

import numpy as np

from paper_numbers import EVIDENCE_SEEDS, MODELS, SEEDS, item_scores
from review_exact_match import sets, test

out, rng = {}, np.random.default_rng(2036)
for name, items in sets().items():
    for m in MODELS:
        for judge in ["mean", "oss"]:
            rag = item_scores("main", m, "C1", judge)
            for cards, tags in [("evidence", EVIDENCE_SEEDS[m]), ("short", SEEDS)]:
                runs = [item_scores(t, m, "C3", judge) for t in tags]
                ids = [i for i in items if i in rag and all(i in r for r in runs)]
                out[f"{name} | {m} | {cards} - RAG | {judge}"] = {"n": len(ids), **test([st.fmean(r[i] for r in runs) - rag[i] for i in ids], rng)}
(Path(__file__).parent / "review_exact_vs_judged.json").write_text(json.dumps(out, indent=1) + "\n")
for k, v in out.items():
    print(k, v)
