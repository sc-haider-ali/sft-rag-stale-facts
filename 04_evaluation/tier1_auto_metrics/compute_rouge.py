#!/usr/bin/env python3
"""
compute_rouge.py
ROUGE-L across all 4 conditions. NOTE FOR THE PAPER: RAG conditions (C1/C3)
will likely show inflated ROUGE-L because they can directly copy phrasing
from retrieved context — acknowledge this limitation explicitly rather than
reading it as "RAG is more fluent."

Tested in-sandbox with synthetic data (no network needed — rouge-score is
pure Python). Verified the scoring logic is correct; the file-merging logic
around it just needs real result files to run against.
"""
import json
from pathlib import Path
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = {
    "C0": ROOT / "03_experiments" / "c0_zero_shot" / "results" / "c0_outputs.json",
    "C1": ROOT / "03_experiments" / "c1_rag_only" / "results" / "c1_outputs.json",
    "C2": ROOT / "03_experiments" / "c2_sft_only" / "results" / "c2_outputs.json",
    "C3": ROOT / "03_experiments" / "c3_sft_rag" / "results" / "c3_outputs.json",
}
OUT_PATH = Path(__file__).resolve().parent / "results" / "rouge_scores.json"


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    all_scores = {}

    for cond, path in CONDITIONS.items():
        if not path.exists():
            print(f"[skip] {cond}: not found yet")
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))

        per_question = []
        total = 0.0
        for r in rows:
            result = scorer.score(r["reference_answer"], r["generated_answer"])
            f1 = result["rougeL"].fmeasure
            total += f1
            per_question.append({"id": r["id"], "category": r.get("category", "unknown"), "rouge_l": round(f1, 4)})

        mean_rouge = round(total / len(rows), 4) if rows else 0.0
        all_scores[cond] = {"mean_rouge_l": mean_rouge, "per_question": per_question}
        print(f"{cond}: mean ROUGE-L = {mean_rouge}")

    OUT_PATH.write_text(json.dumps(all_scores, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
