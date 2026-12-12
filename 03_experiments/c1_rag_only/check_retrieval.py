#!/usr/bin/env python3
"""Quick check of the index: for 5 hand-picked practice questions, the passage with the answer
must be in the top 5.

These are DEV questions written while building the pipeline. They are not test questions
and must never be added to the test set (they were seen by the people building the system).

Run: .venv/bin/python 03_experiments/c1_rag_only/check_retrieval.py [-v]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retriever import Retriever, evaluate_retrieval_quality  # noqa: E402

DEV_QUESTIONS = [
    {"topic": "fee", "question": "How much is the tuition fee per credit hour at PIEAS?",
     "evidence": "4,000"},
    {"topic": "hostel", "question": "What is the monthly charge for a single hostel room with an attached bath?",
     "evidence": "13,500"},
    {"topic": "closing merit", "question": "What was the closing merit aggregate for BS Physics in 2025?",
     "evidence": "83.04"},
    {"topic": "application fee", "question": "What is the application processing fee for BS admissions if paid on time?",
     "evidence": "3500"},
    {"topic": "eligibility", "question": "What percentage of marks is needed in matric and intermediate to apply for BS?",
     "evidence": "60%"},
]


def main() -> None:
    verbose = "-v" in sys.argv
    r = Retriever()
    norm = lambda s: " ".join(s.lower().split())  # noqa: E731
    passed = 0
    for q in DEV_QUESTIONS:
        hits = r.retrieve_with_metadata(q["question"])
        rank = next((h["rank"] for h in hits if norm(q["evidence"]) in norm(h["text"])), None)
        passed += rank is not None
        print(f"{'PASS' if rank else 'FAIL'}  {q['topic']:<16} evidence '{q['evidence']}' at rank {rank or '-'}")
        if verbose or not rank:
            for h in hits:
                print(f"        {h['rank']}. {h['score']:.3f} [{h['kind']}] {h.get('title')!s:.60}  {(h.get('url') or '')[-50:]}")
    print(f"\n{passed}/{len(DEV_QUESTIONS)} in the top 5.",
          evaluate_retrieval_quality(r, DEV_QUESTIONS, k_values=(1, 3, 5)))


if __name__ == "__main__":
    main()
