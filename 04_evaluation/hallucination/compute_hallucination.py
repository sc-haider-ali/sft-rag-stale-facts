#!/usr/bin/env python3
"""
compute_hallucination.py
Computes lexical heuristic hallucination rate and integrates Tier-2 LLM-judge
Faithfulness score as the primary ground-truth hallucination metric.

Reads: ../../03_experiments/{c0,c1,c2,c3}_*/results/c*_outputs.json
       ../tier2_llm_judge/results/judge_scores.json
Writes: results/hallucination_rates.json
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = {
    "C0": ROOT / "03_experiments" / "c0_zero_shot" / "results" / "c0_outputs.json",
    "C1": ROOT / "03_experiments" / "c1_rag_only" / "results" / "c1_outputs.json",
    "C2": ROOT / "03_experiments" / "c2_sft_only" / "results" / "c2_outputs.json",
    "C3": ROOT / "03_experiments" / "c3_sft_rag" / "results" / "c3_outputs.json",
}
JUDGE_PATH = ROOT / "04_evaluation" / "tier2_llm_judge" / "results" / "judge_scores.json"
OUT_PATH = Path(__file__).resolve().parent / "results" / "hallucination_rates.json"

STOPWORDS = set("a an the of to in for is are was were and or on with at by from as it its "
                 "this that be can how what when where which who why do does did done i you "
                 "we they he she your our their me my".split())


def numeric_literals(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*\d|\d", text)}


def is_grounded(answer: str, source: str, min_overlap: float = 0.3) -> bool:
    ans_tokens = {w for w in re.findall(r"[a-z0-9]+", answer.lower()) if w not in STOPWORDS and len(w) > 2}
    if not ans_tokens:
        return False
    source_tokens = set(re.findall(r"[a-z0-9]+", source.lower()))
    overlap = len(ans_tokens & source_tokens) / len(ans_tokens)
    if overlap < min_overlap:
        return False
    ans_nums = numeric_literals(answer)
    return ans_nums.issubset(numeric_literals(source)) if ans_nums else True


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rates = {}

    judge_data = {}
    if JUDGE_PATH.exists():
        try:
            judge_data = json.loads(JUDGE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    for cond, path in CONDITIONS.items():
        if not path.exists():
            print(f"[skip] {cond}: not found at {path}")
            continue

        raw_content = json.loads(path.read_text(encoding="utf-8"))
        rows = raw_content.get("results", raw_content) if isinstance(raw_content, dict) else raw_content
        
        flagged = []
        for r in rows:
            source_text = r.get("source_text") or r.get("reference_answer", "")
            grounded = is_grounded(r.get("generated_answer", ""), source_text)
            if not grounded:
                flagged.append({"id": r.get("id"), "question": r.get("question")})

        heuristic_rate = len(flagged) / len(rows) if rows else 0.0
        
        # Primary metric: LLM-Judge unfaithfulness rate (1.0 - Faithfulness)
        judge_faithfulness = None
        if cond in judge_data and "faithfulness" in judge_data[cond]:
            judge_faithfulness = judge_data[cond]["faithfulness"]
            
        unfaithfulness_rate = round(1.0 - judge_faithfulness, 4) if judge_faithfulness is not None else None

        rates[cond] = {
            "primary_unfaithfulness_rate": unfaithfulness_rate,
            "heuristic_hallucination_rate": round(heuristic_rate, 4),
            "n_flagged": len(flagged),
            "n_total": len(rows),
            "flagged_ids": [f["id"] for f in flagged],
        }
        
        primary_str = f"LLM-Judge Faithfulness: {judge_faithfulness:.2f}" if judge_faithfulness is not None else "No LLM-Judge data"
        print(f"{cond}: Heuristic Flagged: {heuristic_rate:.1%} ({len(flagged)}/{len(rows)}) | {primary_str}")

    OUT_PATH.write_text(json.dumps(rates, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
