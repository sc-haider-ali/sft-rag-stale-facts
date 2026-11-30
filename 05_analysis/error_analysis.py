#!/usr/bin/env python3
"""
error_analysis.py
Groups failures (wrong exact-match, hallucination-flagged, low BERTScore) by
category and condition, to reveal where each condition fails most — the key
qualitative contribution of a comparison paper like this one.

Reads: 04_evaluation/{tier1_auto_metrics,hallucination}/results/*.json
Writes: figures/error_breakdown.json (feed this into Section VI of the paper)

Tested in-sandbox with synthetic data (see chat) — the aggregation logic is
verified; only real result files are missing.
"""
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
EM_PATH = ROOT / "04_evaluation" / "tier1_auto_metrics" / "results" / "exact_match_scores.json"
HALLUC_PATH = ROOT / "04_evaluation" / "hallucination" / "results" / "hallucination_rates.json"
BERT_PATH = ROOT / "04_evaluation" / "tier1_auto_metrics" / "results" / "bertscore_scores.json"
OUT_PATH = Path(__file__).resolve().parent / "figures" / "error_breakdown.json"
LOW_BERTSCORE_THRESHOLD = 0.5


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    em = load(EM_PATH)
    halluc = load(HALLUC_PATH)
    bert = load(BERT_PATH)

    breakdown = {}
    for cond in ["C0", "C1", "C2", "C3"]:
        by_category = defaultdict(lambda: {"numeric_failures": 0, "numeric_total": 0,
                                            "low_bertscore": 0, "bertscore_total": 0})

        if cond in em:
            for q in em[cond]["per_question"]:
                cat = q.get("category", "unknown")
                by_category[cat]["numeric_total"] += 1
                if not q["match"]:
                    by_category[cat]["numeric_failures"] += 1

        if cond in bert:
            for q in bert[cond]["per_question"]:
                cat = q.get("category", "unknown")
                by_category[cat]["bertscore_total"] += 1
                if q["f1"] < LOW_BERTSCORE_THRESHOLD:
                    by_category[cat]["low_bertscore"] += 1

        cond_summary = {cat: dict(v) for cat, v in by_category.items()}
        if cond in halluc:
            cond_summary["_overall_hallucination_rate"] = halluc[cond]["hallucination_rate"]
        breakdown[cond] = cond_summary

    OUT_PATH.write_text(json.dumps(breakdown, indent=2), encoding="utf-8")
    print(json.dumps(breakdown, indent=2))
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
