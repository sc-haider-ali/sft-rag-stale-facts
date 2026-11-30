#!/usr/bin/env python3
"""
compute_bertscore.py
Loads all 4 results JSON files and computes BERTScore F1 (roberta-large)
per question, saving mean + per-question scores per condition.

NOT executed/tested in this environment (bert-score downloads roberta-large
from HF, not reachable here) — standard bert_score.score() usage, smoke-test
on a handful of examples before running the full 150 x 4.
"""
import json
from pathlib import Path
from bert_score import score as bertscore

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = {
    "C0": ROOT / "03_experiments" / "c0_zero_shot" / "results" / "c0_outputs.json",
    "C1": ROOT / "03_experiments" / "c1_rag_only" / "results" / "c1_outputs.json",
    "C2": ROOT / "03_experiments" / "c2_sft_only" / "results" / "c2_outputs.json",
    "C3": ROOT / "03_experiments" / "c3_sft_rag" / "results" / "c3_outputs.json",
}
OUT_PATH = Path(__file__).resolve().parent / "results" / "bertscore_scores.json"


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_scores = {}

    for cond, path in CONDITIONS.items():
        if not path.exists():
            print(f"[skip] {cond}: not found yet")
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        cands = [r["generated_answer"] for r in rows]
        refs = [r["reference_answer"] for r in rows]

        _, _, f1 = bertscore(cands, refs, lang="en", model_type="roberta-large", verbose=True)

        per_question = [
            {"id": r["id"], "category": r.get("category", "unknown"), "f1": round(float(score), 4)}
            for r, score in zip(rows, f1)
        ]
        mean_f1 = round(float(f1.mean()), 4)
        all_scores[cond] = {"mean_f1": mean_f1, "per_question": per_question}
        print(f"{cond}: mean BERTScore F1 = {mean_f1}")

    OUT_PATH.write_text(json.dumps(all_scores, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
